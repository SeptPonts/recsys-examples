# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import csv
import hashlib
import json
import os
import time
from itertools import chain, count, cycle, islice
from pathlib import Path
from typing import Any, Iterator, Optional, Union

import commons.checkpoint as checkpoint
import torch  # pylint: disable-unused-import
import torch.distributed as dist
from commons.checkpoint import get_unwrapped_module
from commons.pipeline.train_pipeline import (
    JaggedMegatronPrefetchTrainPipelineSparseDist,
    JaggedMegatronTrainNonePipeline,
    JaggedMegatronTrainPipelineSparseDist,
)
from commons.utils.gpu_timer import GPUTimer
from commons.utils.logger import print_rank_0
from commons.utils.perf import cal_hstu_flops, cal_mfu
from commons.utils.stringify import stringify_dict
from commons.utils.watchdog import watched_iter
from megatron.core import parallel_state
from model import RankingGR, RetrievalGR
from modules.metrics import RetrievalTaskMetricWithSampling
from utils import TrainerArgs


def evaluate(
    pipeline: Union[
        JaggedMegatronPrefetchTrainPipelineSparseDist,
        JaggedMegatronTrainNonePipeline,
        JaggedMegatronTrainPipelineSparseDist,
    ],
    stateful_metric_module: torch.nn.Module,
    trainer_args: TrainerArgs,
    eval_loader: torch.utils.data.DataLoader,
):
    eval_iter = 0
    torch.cuda.nvtx.range_push(f"#evaluate")
    max_eval_iters = trainer_args.max_eval_iters or len(eval_loader)
    max_eval_iters = min(max_eval_iters, len(eval_loader))
    # Limit the iterator to exactly max_eval_iters elements so that it
    # exhausts before (or together with) the loop.  This lets the
    # prefetch pipeline drain its internal batch queue naturally via
    # its _execute_all_batches / StopIteration mechanism — avoiding
    # stale eval batches leaking into the next training slice.
    iterated_eval_loader = islice(eval_loader, max_eval_iters)
    with torch.no_grad():
        while True:
            try:
                reporting_loss, _, (_, logits, labels, _) = pipeline.progress(
                    iterated_eval_loader
                )
            except StopIteration:
                break
            eval_iter += 1
            stateful_metric_module(logits, labels)
        # compute will reset the states
        if isinstance(stateful_metric_module, RetrievalTaskMetricWithSampling):
            retrieval_gr = get_unwrapped_module(pipeline._model)
            export_table_name = retrieval_gr.get_item_feature_table_name()
            eval_metric_dict, _, _ = stateful_metric_module.compute(
                *retrieval_gr._embedding_collection.export_local_embedding(
                    export_table_name
                ),
            )
        else:
            eval_metric_dict = stateful_metric_module.compute()
        dp_size = parallel_state.get_data_parallel_world_size()
    # TODO, fix the samples when there is incomplete batch
    print_rank_0(
        f"[eval] [eval {eval_iter * dp_size * trainer_args.eval_batch_size} users]:\n    "
        + stringify_dict(eval_metric_dict, prefix="Metrics", sep="\n    ")
    )
    torch.cuda.nvtx.range_pop()


def maybe_load_ckpts(
    ckpt_load_dir: str,
    model: Union[RankingGR, RetrievalGR],
    dense_optimizer: Optional[torch.optim.Optimizer] = None,
):
    if ckpt_load_dir == "":
        return

    assert os.path.exists(
        ckpt_load_dir
    ), f"ckpt_load_dir {ckpt_load_dir} does not exist"

    print_rank_0(f"Loading checkpoints from {ckpt_load_dir}")
    checkpoint.load(ckpt_load_dir, model, dense_optimizer=dense_optimizer)
    print_rank_0(f"Checkpoints loaded!!")


def save_ckpts(
    ckpt_save_dir: str,
    model: Union[RankingGR, RetrievalGR],
    dense_optimizer: Optional[torch.optim.Optimizer] = None,
):
    print_rank_0(f"Saving checkpoints to {ckpt_save_dir}")
    import shutil

    if dist.get_rank() == 0:
        if os.path.exists(ckpt_save_dir):
            shutil.rmtree(ckpt_save_dir)
        try:
            os.makedirs(ckpt_save_dir, exist_ok=True)
        except Exception as e:
            raise Exception("can't build path:", ckpt_save_dir) from e
    dist.barrier(device_ids=[torch.cuda.current_device()])
    checkpoint.save(ckpt_save_dir, model, dense_optimizer=dense_optimizer)
    print_rank_0(f"Checkpoints saved!!")


# TODO. Use itertools.batched if python version is 3.12+
def batched(it: Iterator, n: int):
    assert n >= 1
    for x in it:
        yield chain((x,), islice(it, n - 1))


def _warm_up_data_parallel_collective() -> None:
    if not dist.is_available() or not dist.is_initialized():
        return

    warmup = torch.zeros(1, device=torch.cuda.current_device())
    dist.all_reduce(warmup, group=parallel_state.get_data_parallel_group())
    torch.cuda.synchronize()


def _env_bool(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _pipeline_progress_step(pipeline, iterator):
    return pipeline.progress(iterator)


def _maybe_wrap_cntrainkit_step(fn):
    if not _env_bool("HSTU_CNTRAINKIT_PROFILE"):
        return fn

    try:
        from cntrainkit.analysis import (
            cntrainkit_profile_init,
            parse_megatron_parallel_groups,
        )
        from cntrainkit.analysis.profiler import ProfileConfig
    except Exception as exc:
        raise RuntimeError(
            "HSTU_CNTRAINKIT_PROFILE=1 but cntrainkit import failed"
        ) from exc

    try:
        parse_megatron_parallel_groups(parallel_state)
        print_rank_0("[cntrainkit] registered Megatron parallel groups")
    except Exception as exc:
        print_rank_0(f"[cntrainkit] WARNING: failed to register parallel groups: {exc}")

    layer_name = os.environ.get("HSTU_CNTRAINKIT_LAYER_NAME") or None
    config = ProfileConfig(
        profile_path=os.environ.get("HSTU_CNTRAINKIT_PROFILE_PATH", "./profiler_logs"),
        rename_sub_dir=_env_bool("HSTU_CNTRAINKIT_RENAME_SUB_DIR"),
        profile_memory=_env_bool("HSTU_CNTRAINKIT_PROFILE_MEMORY"),
        skip_online_analyse=_env_bool("HSTU_CNTRAINKIT_SKIP_ONLINE_ANALYSE"),
        layer_name=layer_name,
        with_detail=bool(layer_name) and _env_bool("HSTU_CNTRAINKIT_WITH_DETAIL"),
        with_statistics=bool(layer_name)
        and _env_bool("HSTU_CNTRAINKIT_WITH_STATISTICS"),
        enable_real_comm_time=_env_bool("CNTRAINKIT_ENABLE_REAL_COMM_TIME"),
    )
    print_rank_0(
        "[cntrainkit] enabled profile-analysis "
        f"profile_path={config.profile_path} layer_name={config.layer_name}"
    )
    return cntrainkit_profile_init(
        profile_path=config.profile_path,
        rename_sub_dir=config.rename_sub_dir,
        config=config,
    )(fn)


class _RerunEvidenceLogger:
    def __init__(
        self,
        trainer_args: TrainerArgs,
        train_loader: torch.utils.data.DataLoader,
    ):
        self._run_dir = os.environ.get("HSTU_RERUN_LOG_DIR")
        self._rank = dist.get_rank() if dist.is_initialized() else 0
        self._log_interval = trainer_args.log_interval
        self._dataset_len = len(train_loader)
        self._pending_rows = []
        if self._run_dir:
            data_dir = Path(self._run_dir) / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            self._step_shape_path = data_dir / f"step_shape_rank{self._rank}.csv"
        else:
            self._step_shape_path = None

    def start_step(self) -> Optional[dict[str, Any]]:
        if self._step_shape_path is None:
            return None
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        return {
            "host_start": time.perf_counter(),
            "host_end": None,
            "cuda_start_event": start_event,
            "cuda_end_event": end_event,
        }

    @staticmethod
    def finish_step(timing: Optional[dict[str, Any]]) -> None:
        if timing is None:
            return
        timing["cuda_end_event"].record()
        timing["host_end"] = time.perf_counter()

    def record_step(
        self,
        train_iter: int,
        ddp_seqlen: torch.Tensor,
        ddp_num_contextual: torch.Tensor,
        ddp_num_candidate: torch.Tensor,
        timing: Optional[dict[str, Any]],
    ) -> None:
        if self._step_shape_path is None:
            return
        host_elapsed_ms = ""
        if timing is not None and timing["host_end"] is not None:
            host_elapsed_ms = (timing["host_end"] - timing["host_start"]) * 1000
        log_window_end_iter = (
            ((train_iter // self._log_interval) + 1) * self._log_interval - 1
            if self._log_interval
            else train_iter
        )
        self._pending_rows.append(
            {
                "train_iter": train_iter,
                "rank": self._rank,
                "dataset_batch_index": train_iter % self._dataset_len,
                "log_window_end_iter": log_window_end_iter,
                "ddp_seqlen": ddp_seqlen.detach().view(-1),
                "ddp_num_contextual": ddp_num_contextual.detach().view(-1),
                "ddp_num_candidate": ddp_num_candidate.detach().view(-1),
                "host_elapsed_ms": host_elapsed_ms,
                "cuda_start_event": timing["cuda_start_event"] if timing else None,
                "cuda_end_event": timing["cuda_end_event"] if timing else None,
            }
        )

    @staticmethod
    def _tensor_to_json(tensor: torch.Tensor) -> str:
        values = [int(x) for x in tensor.cpu().tolist()]
        return json.dumps(values, separators=(",", ":"))

    def flush(self) -> None:
        if self._step_shape_path is None or not self._pending_rows:
            return
        write_header = not self._step_shape_path.exists()
        fieldnames = [
            "train_iter",
            "rank",
            "dataset_batch_index",
            "log_window_end_iter",
            "host_elapsed_ms",
            "accelerator_elapsed_ms",
            "ddp_seqlen",
            "ddp_num_contextual",
            "ddp_num_candidate",
            "shape_checksum",
        ]
        torch.cuda.synchronize()
        with self._step_shape_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            for pending in self._pending_rows:
                cuda_elapsed_ms = ""
                if (
                    pending["cuda_start_event"] is not None
                    and pending["cuda_end_event"] is not None
                ):
                    cuda_elapsed_ms = pending["cuda_start_event"].elapsed_time(
                        pending["cuda_end_event"]
                    )
                row = {
                    "train_iter": pending["train_iter"],
                    "rank": pending["rank"],
                    "dataset_batch_index": pending["dataset_batch_index"],
                    "log_window_end_iter": pending["log_window_end_iter"],
                    "host_elapsed_ms": (
                        f"{pending['host_elapsed_ms']:.6f}"
                        if pending["host_elapsed_ms"] != ""
                        else ""
                    ),
                    "accelerator_elapsed_ms": (
                        f"{cuda_elapsed_ms:.6f}" if cuda_elapsed_ms != "" else ""
                    ),
                    "ddp_seqlen": self._tensor_to_json(pending["ddp_seqlen"]),
                    "ddp_num_contextual": self._tensor_to_json(
                        pending["ddp_num_contextual"]
                    ),
                    "ddp_num_candidate": self._tensor_to_json(
                        pending["ddp_num_candidate"]
                    ),
                }
                row["shape_checksum"] = hashlib.sha256(
                    json.dumps(row, sort_keys=True).encode("utf-8")
                ).hexdigest()
                writer.writerow(row)
        self._pending_rows = []


def train_with_pipeline(
    pipeline: Union[
        JaggedMegatronPrefetchTrainPipelineSparseDist,
        JaggedMegatronTrainNonePipeline,
        JaggedMegatronTrainPipelineSparseDist,
    ],
    stateful_metric_module: torch.nn.Module,
    trainer_args: TrainerArgs,
    train_loader: torch.utils.data.DataLoader,
    eval_loader: torch.utils.data.DataLoader,
    dense_optimizer: torch.optim.Optimizer,
):
    gpu_timer = GPUTimer()
    max_train_iters = trainer_args.max_train_iters or len(train_loader)
    rerun_logger = _RerunEvidenceLogger(trainer_args, train_loader)
    progress_step = _maybe_wrap_cntrainkit_step(_pipeline_progress_step)
    gpu_timer.start()
    last_td = 0
    # used to compute achieved flops/s
    ddp_seqlens = []
    ddp_num_contextuals = []
    ddp_num_candidates = []
    # using tensors on gpu to avoid d2h copy
    tokens_logged = torch.zeros(1).cuda().float()
    loss_logged = torch.zeros(1).cuda().float()
    # limit the number of iters to max_train_iters
    # we support max_train_iters > n_batches, i.e. multiple epochs
    train_loader_iter = islice(cycle(iter(train_loader)), max_train_iters)

    # every eval iter
    n = trainer_args.eval_interval if trainer_args.eval_interval else max_train_iters
    # data loader is split into num_iters / eval_interval (iters) slices where each slice contains n batches
    iter_slices = batched(train_loader_iter, n)
    start_iter = 0
    pipeline._model.train()
    _warm_up_data_parallel_collective()
    for batched_iterator in iter_slices:
        # for one slice(every eval interval)
        for train_iter in watched_iter(count(start_iter), timeout=60, check_interval=1):
            if trainer_args.profile and train_iter == trainer_args.profile_step_start:
                dist.barrier(device_ids=[torch.cuda.current_device()])
                torch.cuda.profiler.start()
            if trainer_args.profile and train_iter == trainer_args.profile_step_end:
                torch.cuda.profiler.stop()
                dist.barrier(device_ids=[torch.cuda.current_device()])
            if (
                train_iter * trainer_args.ckpt_save_interval > 0
                and train_iter % trainer_args.ckpt_save_interval == 0
            ):
                save_path = os.path.join(
                    trainer_args.ckpt_save_dir, f"iter{train_iter}"
                )
                save_ckpts(save_path, pipeline._model, dense_optimizer)
            step_timing = rerun_logger.start_step()
            try:
                torch.cuda.nvtx.range_push(f"step {train_iter}")
                (
                    local_loss_sum,
                    global_tokens_step,
                    (
                        local_loss,
                        logits,
                        labels,
                        (ddp_seqlen, ddp_num_contextual, ddp_num_candidate),
                    ),
                ) = progress_step(pipeline, batched_iterator)
                rerun_logger.finish_step(step_timing)
                ddp_seqlens.append(ddp_seqlen.view(-1))
                ddp_num_contextuals.append(ddp_num_contextual.view(-1))
                ddp_num_candidates.append(ddp_num_candidate.view(-1))
                rerun_logger.record_step(
                    train_iter=train_iter,
                    ddp_seqlen=ddp_seqlen,
                    ddp_num_contextual=ddp_num_contextual,
                    ddp_num_candidate=ddp_num_candidate,
                    timing=step_timing,
                )
                tokens_logged += global_tokens_step
                loss_logged += local_loss_sum
                torch.cuda.nvtx.range_pop()
            except StopIteration:
                start_iter = train_iter
                torch.cuda.nvtx.range_pop()
                break
            # log
            is_log_step = (
                train_iter > 0 and (train_iter + 1) % trainer_args.log_interval == 0
            )
            if is_log_step:
                gpu_timer.stop()
                cur_td = gpu_timer.elapsed_time() - last_td
                hstu_config = get_unwrapped_module(pipeline._model)._hstu_config
                (
                    num_layers,
                    hidden_size,
                    num_heads,
                    dim_per_head,
                    is_causal,
                    residual,
                ) = (
                    hstu_config.num_layers,
                    hstu_config.hidden_size,
                    hstu_config.num_attention_heads,
                    hstu_config.kv_channels,
                    hstu_config.is_causal,
                    hstu_config.residual,
                )
                # Get DP process group to gather only from DP ranks (not TP duplicates)
                dp_pg = parallel_state.get_data_parallel_group()

                flops = cal_hstu_flops(
                    num_layers,
                    hidden_size,
                    num_heads,
                    dim_per_head,
                    seqlens=ddp_seqlens,
                    num_contextuals=ddp_num_contextuals,
                    num_candidates=ddp_num_candidates,
                    has_bwd=True,
                    is_causal=is_causal,
                    residual=residual,
                    dp_pg=dp_pg,
                )
                mfu = cal_mfu(
                    flops / cur_td / 1e9, world_size=dist.get_world_size(), dtype="bf16"
                )
                global_tokens = int(tokens_logged.item())
                torch.distributed.all_reduce(
                    loss_logged, group=parallel_state.get_data_parallel_group()
                )
                avg_loss = loss_logged.item() / global_tokens
                print_rank_0(
                    f"[train] [iter {train_iter}, tokens {global_tokens}, elapsed_time {cur_td:.2f} ms, achieved FLOPS {flops / cur_td / 1e9:.2f} TFLOPS, MFU {mfu:.2f}%]: loss {avg_loss:.6f}"
                )
                rerun_logger.flush()
                tokens_logged.zero_()
                loss_logged.zero_()
                ddp_seqlens = []
                ddp_num_contextuals = []
                ddp_num_candidates = []
                # Keep log-time collectives and metric bookkeeping out of the
                # next measured training interval.
                last_td = 0
                gpu_timer.start()
        if train_iter > 0 and train_iter % trainer_args.eval_interval == 0:
            # The training slice's batched_iterator is already exhausted
            # at this point, so the pipeline has drained naturally
            # (batch_i=None, batch_ip1=None).  evaluate() now uses an
            # islice-limited iterator + StopIteration-driven loop, so
            # the pipeline also drains after eval — no stale batches
            # leak between train and eval.
            pipeline._model.eval()
            evaluate(
                pipeline,
                stateful_metric_module,
                trainer_args=trainer_args,
                eval_loader=eval_loader,
            )
            pipeline._model.train()
    rerun_logger.flush()
