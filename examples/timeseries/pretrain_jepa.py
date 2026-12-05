# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Train the dense temporal JEPA under the normal Megatron pretrain entry point."""

import argparse
import hashlib
import json
import sys
from copy import copy
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import torch

from examples.timeseries.callbacks import MomentumCallback, PipelineReaderCallback
from examples.timeseries.checkpoint import (
    complete_iteration,
    encoder_config,
    encoder_options,
    publish_descriptor,
)
from examples.timeseries.data import json_bytes
from examples.timeseries.runner import (
    PrefetchedViews,
    RecipeData,
    SmokeConfig,
    WindowSchedule,
    hash_arrays,
)
from examples.timeseries.transport import PipelineMetadata, next_windows, share_fields
from megatron.core import parallel_state
from megatron.core.enums import ModelType
from megatron.core.models.bert.bert_layer_specs import get_bert_layer_with_transformer_engine_spec
from megatron.core.models.jepa.context import ContextJointEmbeddingModel, align_context_targets
from megatron.core.models.jepa.loss import Alignment, latent_loss_sum
from megatron.core.models.jepa.model import JointEmbeddingModel, Predictor
from megatron.core.models.jepa.packing import SegmentedTokens
from megatron.core.models.jepa.pipeline import PipelineJointEmbeddingModel
from megatron.core.models.timeseries.encoder import EncodedViewInput, TemporalEncoder
from megatron.training import pretrain
from megatron.training.argument_utils import gpt_config_from_args, pretrain_cfg_container_from_args
from megatron.training.arguments import parse_and_validate_args
from megatron.training.global_vars import get_train_state, set_run_config


def make_encoder(data, config, pg, *, pre_process=True, post_process=True):
    """Build the stage-local bidirectional encoder for this feature registry."""
    cfg = data.cfg
    return TemporalEncoder(
        config,
        get_bert_layer_with_transformer_engine_spec(),
        slot_dim=cfg.slots * (4 + 2 * len(data.ds.registry["flags"])),
        geometry_dim=2 * len(data.periods)
        + 4
        + int(bool(data.ds.registry.get("unseen_channel_scales"))),
        channels=len(data.ds.channels),
        modalities=len({c.modality_id for c in data.ds.channels.values()}),
        pg_collection=pg,
        pre_process=pre_process,
        post_process=post_process,
    )


def restore_contract(module, state_dict, prefix, *_):
    """Check the data and model contract before loading checkpoint tensors."""
    stored = state_dict.get(prefix + "input_contract")
    if stored is None or not torch.equal(stored.cpu(), module.input_contract.cpu()):
        raise ValueError("checkpoint input, model, schedule or topology contract mismatch")


class Pretraining:
    """Own the example providers and keep checkpointed sample progress in TrainState."""

    metric = "latent_mae"
    uses_masked_predictor = True
    supports_tensor_parallel = True
    transfer_fields = staticmethod(share_fields)
    _features = ((torch.float32, 3), (torch.float32, 2), (torch.int64, 1), (torch.int64, 1))
    _pipeline_wire = ((torch.int64, 1), (torch.float32, 2)) + ((torch.int64, 1),) * 3
    _wire = _features + ((torch.float32, 2),) + _features + ((torch.int64, 1),) * 3

    def __init__(self, data):
        self.data = data
        self.prefetch = None
        self.prepared_inputs = None
        self.pipeline_metadata = None

    def model_provider(
        self, pre_process=True, post_process=True, vp_stage=None, config=None, pg_collection=None
    ):
        """Build this stage of the student, predictor and momentum teacher."""
        cfg = self.data.cfg
        if vp_stage is not None:
            raise ValueError("temporal pretraining uses a non-interleaved pipeline")
        pipelined = pg_collection.pp.size() > 1
        if pipelined:
            self.pipeline_metadata = PipelineMetadata(pg_collection.pp, self._pipeline_wire)
        pc = replace(
            config,
            num_layers=cfg.predictor_layers,
            hidden_size=cfg.predictor_width,
            num_attention_heads=cfg.predictor_heads,
            num_query_groups=cfg.predictor_heads,
            kv_channels=cfg.predictor_width // cfg.predictor_heads,
            ffn_hidden_size=4 * cfg.predictor_width,
            pipeline_model_parallel_size=1,
            hidden_dropout=(
                config.hidden_dropout
                if cfg.predictor_hidden_dropout is None
                else cfg.predictor_hidden_dropout
            ),
            attention_dropout=(
                config.attention_dropout
                if cfg.predictor_attention_dropout is None
                else cfg.predictor_attention_dropout
            ),
        )
        pp_local = copy(pg_collection)
        if pipelined:
            pp_local.pp = pg_collection.tp  # a singleton in the fixed TP1/PP2 topology
        predictor = (
            Predictor(
                pc,
                get_bert_layer_with_transformer_engine_spec(),
                encoder_width=cfg.width,
                query_width=self.data.query_width,
                pg_collection=pp_local,
            )
            if post_process
            else None
        )
        factory = (
            partial(PipelineJointEmbeddingModel, capacity=cfg.max_tokens)
            if pipelined
            else JointEmbeddingModel
        )
        if pg_collection.cp.size() > 1:
            factory = ContextJointEmbeddingModel
        model = factory(
            config,
            partial(
                make_encoder,
                self.data,
                config,
                pg_collection,
                pre_process=pre_process,
                post_process=post_process,
            ),
            predictor,
            pg_collection=pg_collection,
            momentum=cfg.momentum,
        )
        desc = {
            **self.data.contract,
            "dp": pg_collection.dp.size(),
            "dtype": str(config.params_dtype),
        }
        model.register_buffer(
            "input_contract",
            torch.tensor(list(hashlib.sha256(json_bytes(desc)).digest()), dtype=torch.uint8),
        )
        model.register_load_state_dict_pre_hook(restore_contract)
        return model

    def datasets(self, _):
        """Create train, validation and test schedules for the local data replica."""
        rank, size = (
            parallel_state.get_data_parallel_rank(),
            parallel_state.get_data_parallel_world_size(),
        )
        self.schedules = {
            s: WindowSchedule(
                self.data.indices[s],
                rank=rank,
                size=size,
                global_batch=self.data.cfg.global_batch_size,
                micro_batch=self.micro_batch,
                committed=(
                    (lambda: get_train_state().consumed_train_samples) if s == "train" else None
                ),
                eval_batches=self.data.eval_batches,
                epoch_order=(
                    self.data.train_order
                    if s == "train" and "epoch_schedule" in self.data.contract
                    else None
                ),
            )
            for s in ("train", "validation", "test")
        }
        return tuple(self.schedules.values())

    def read_input(self, index):
        """Read a view directly or retrieve it from the window prefetcher."""
        if self.prefetch is not None:
            return self.prefetch.get(index, parallel_state.get_data_parallel_world_size())
        return self.data.views(index)

    def get_input(self, index):
        """Retrieve a prepared view for replay or read the scheduled window."""
        return (
            self.read_input(index) if self.prepared_inputs is None else self.prepared_inputs[index]
        )

    def forward_step(self, iterator, model):
        """Run the stage forward and return the eligible-query loss to the trainer."""
        device = torch.device("cuda", torch.cuda.current_device())
        cp = parallel_state.get_context_parallel_group()
        group = cp if cp.size() > 1 else parallel_state.get_tensor_model_parallel_group()
        windows = next_windows(iterator, self.micro_batch, group, device)
        if self.pipeline_metadata and parallel_state.get_pipeline_model_parallel_rank() == 1:
            (index,) = windows
            lengths, queries, *maps = self.pipeline_metadata.receive(index)
            align = tuple(v.to(device) for v in maps)
            pred, target = model(None, queries.to(device), None, stream_lengths=lengths.tolist())
            return pred, self.loss_function(target, align, windows, model.training, device)
        xs, qs, ts, alignments = [], [], [], []
        grouped_terms = []
        payload = None
        if group.rank() == 0:
            payload = []
            try:
                for i in windows:
                    x, q, t, plan = self.get_input(i)
                    mapping = Alignment.from_keys(
                        plan.queries,
                        plan.teacher.keys,
                        plan.prediction_rows,
                        plan.teacher_rows,
                        pool_cells=self.data.policy.mode == "future",
                    )
                    weights = self.data.cfg.pool_weights or {}
                    if weights.get("cell"):
                        starts = plan.queries[mapping.predictions, 0]
                        cells, groups = np.unique(starts, return_inverse=True)
                        grouped_terms.append(
                            (weights["cell"], torch.as_tensor(groups, device=device), len(cells))
                        )
                    if weights.get("window"):
                        groups = torch.zeros(
                            len(mapping.predictions), dtype=torch.long, device=device
                        )
                        grouped_terms.append((weights["window"], groups, 1))
                    if self.pipeline_metadata:
                        self.pipeline_metadata.send(
                            i,
                            (
                                [len(x.channel), len(t.channel)],
                                q,
                                mapping.predictions,
                                mapping.teachers,
                                mapping.inverse,
                            ),
                        )
                    fields = (
                        x.slots,
                        x.geometry,
                        x.channel,
                        x.modality,
                        q,
                        t.slots,
                        t.geometry,
                        t.channel,
                        t.modality,
                        mapping.predictions,
                        mapping.teachers,
                        mapping.inverse,
                    )
                    if self.audit_dir and parallel_state.get_pipeline_model_parallel_rank() == 0:
                        self.record_view(i, plan, fields, model.training)
                    payload.extend(fields)
            except Exception as exc:
                payload = exc
        batch_fields = self.transfer_fields(payload, self._wire * len(windows), group, device)
        for start in range(0, len(batch_fields), len(self._wire)):
            fields = batch_fields[start : start + len(self._wire)]
            xs.append(EncodedViewInput(*fields[:4]))
            qs.append(fields[4])
            ts.append(EncodedViewInput(*fields[5:9]))
            alignments.append(fields[9:])
        if self.layout == "dense":
            context, queries, teacher = xs[0], qs[0], ts[0]
        else:
            context = EncodedViewInput.concatenate(xs, self.layout)
            queries = SegmentedTokens(torch.cat(qs), tuple(map(len, qs)), self.layout)
            teacher = EncodedViewInput.concatenate(ts, self.layout)
        # Individual window identities were validated before translating local rows to batch rows.
        selections = ([], [], [])
        p_offset = t_offset = eligible_offset = 0
        for (predictions, teachers, inverse), q, t in zip(alignments, qs, ts):
            selections[0].append(predictions + p_offset)
            selections[1].append(teachers + t_offset)
            selections[2].append(inverse + eligible_offset)
            p_offset += len(q)
            t_offset += len(t.channel)
            eligible_offset += len(predictions)
        align = tuple(torch.cat(s) for s in selections)
        pred, target = model(context, queries, teacher)
        if cp.size() > 1:
            target, align = align_context_targets(
                target, align, len(context.channel), len(queries), len(teacher.channel), cp
            )

        return pred, self.loss_function(
            target, align, windows, model.training, device, grouped_terms
        )

    @staticmethod
    def loss_function(target, align, windows, training, device, grouped_terms=()):
        """Bind sparse target alignment to the Megatron loss callback."""

        def loss(output):
            total, count, reports = latent_loss_sum(
                output, target, align, grouped_terms=grouped_terms
            )
            if training:
                reports["_samples_seen"] = torch.tensor(
                    sum(i is not None for i in windows), device=device, dtype=torch.int64
                )
            return total, count, reports

        return loss

    def record_view(self, i, plan, fields, training):
        """Record stable view identities and the exact input and alignment bytes for replay."""
        phase = "train" if training else "eval"
        rank = parallel_state.get_data_parallel_rank()
        view_hash = hashlib.sha256()
        for keys in (
            plan.context.keys,
            plan.teacher.keys,
            plan.queries,
            plan.prediction_rows,
            plan.teacher_rows,
        ):
            view_hash.update(json_bytes(list(keys.shape)))
            view_hash.update(keys.tobytes())
        with (self.audit_dir / f"{phase}-rank-{rank}.jsonl").open("a", encoding="utf8") as stream:
            stream.write(
                json.dumps(
                    {
                        "window": (
                            self.data.ds.windows[i % len(self.data.ds)].window_id
                            if i is not None
                            else None
                        ),
                        "view": view_hash.hexdigest(),
                        "epoch": None if i is None else i // len(self.data.ds),
                        "selection_attempts": plan.attempts,
                        "empty_reason": plan.reason,
                        "target_groups": plan.target_group_count,
                        "omitted_teacher_rows": plan.omitted_teacher_rows,
                        "omitted_per_query": plan.omitted_per_query,
                        "input_sha256": hash_arrays(fields),
                        "support": len(plan.prediction_rows),
                        "cursor": get_train_state().consumed_train_samples,
                    }
                )
                + "\n"
            )


def launch(recipe, data, options, rest, *, callbacks):
    """Translate the versioned recipe to the normal Megatron configuration and trainer."""
    cfg = data.cfg
    recipe.audit_dir = getattr(options, "audit_dir", None)
    if recipe.audit_dir:
        recipe.audit_dir.mkdir(parents=True, exist_ok=True)
    # Ordinary Megatron arguments can override the stop iteration and checkpoint paths.
    sys.argv = [
        sys.argv[0],
        "--num-layers",
        str(cfg.layers),
        "--hidden-size",
        str(cfg.width),
        "--num-attention-heads",
        str(cfg.heads),
        "--seq-length",
        str(getattr(recipe, "transport_length", cfg.max_tokens * 2)),
        "--max-position-embeddings",
        str(max(cfg.max_tokens * 2, getattr(recipe, "transport_length", 0))),
        "--micro-batch-size",
        "1",
        "--global-batch-size",
        str(cfg.global_batch_size),
        "--train-iters",
        str(cfg.train_iters),
        "--lr",
        "0.0003",
        "--min-lr",
        "0.0003",
        "--lr-decay-style",
        "constant",
        "--weight-decay",
        "0.01",
        "--seed",
        str(cfg.seed),
        "--attention-dropout",
        "0",
        "--hidden-dropout",
        "0",
        "--clip-grad",
        "0",
        "--dataloader-type",
        "external",
        "--log-interval",
        "1",
        "--eval-interval",
        str(cfg.train_iters),
        "--eval-iters",
        str(data.eval_batches),
        "--save-interval",
        str(cfg.train_iters),
        "--ckpt-format",
        "torch_dist",
        *rest,
    ]
    args = parse_and_validate_args(
        args_defaults={"tokenizer_type": "NullTokenizer", "vocab_size": 1}
    )
    recipe.layout = getattr(options, "layout", "dense")
    recipe.micro_batch = args.micro_batch_size
    if recipe.uses_masked_predictor and cfg.pool_weights and any(cfg.pool_weights.values()):
        if (
            recipe.layout != "dense"
            or args.tensor_model_parallel_size != 1
            or args.pipeline_model_parallel_size != 1
            or args.context_parallel_size != 1
        ):
            raise ValueError("pooled temporal loss requires a complete dense window on one owner")
    if (
        args.hidden_dropout
        or args.attention_dropout
        or (
            recipe.uses_masked_predictor
            and (
                cfg.predictor_hidden_dropout is not None
                or cfg.predictor_attention_dropout is not None
            )
        )
    ):
        data.contract["dropout"] = {
            "encoder_hidden": args.hidden_dropout,
            "encoder_attention": args.attention_dropout,
        }
        if recipe.uses_masked_predictor:
            data.contract["dropout"].update(
                predictor_hidden=cfg.predictor_hidden_dropout,
                predictor_attention=cfg.predictor_attention_dropout,
            )
    if recipe.layout == "dense" and recipe.micro_batch != 1:
        raise ValueError("dense single-window mode requires micro batch size one")
    if recipe.layout != "dense":
        data.contract["layout"] = {
            "attention": recipe.layout,
            "micro_batch_size": recipe.micro_batch,
        }
    if args.global_batch_size != cfg.global_batch_size:
        raise ValueError("temporal training requires the configured global batch")
    if args.context_parallel_size > 1:
        if (
            args.context_parallel_size != 2
            or args.pipeline_model_parallel_size != 1
            or args.tensor_model_parallel_size != 1
            or recipe.layout != "dense"
            or not args.bf16
            or getattr(args.attention_backend, "name", args.attention_backend) != "fused"
        ):
            raise ValueError(
                "fixed CP2 requires TP1/PP1, BF16 fused attention and one window per microbatch"
            )
        data.contract["context_parallel"] = 2
    if args.pipeline_model_parallel_size != 1:
        if (
            args.pipeline_model_parallel_size != 2
            or args.tensor_model_parallel_size != 1
            or args.virtual_pipeline_model_parallel_size is not None
            or args.seq_length != getattr(recipe, "transport_length", 2 * cfg.max_tokens)
            or recipe.layout != "dense"
            or cfg.layers % 2
        ):
            raise ValueError(
                "fixed PP requires two stages, TP1, one dense window, the declared "
                "transport length and evenly split layers"
            )
        data.contract["pipeline_parallel"] = 2
    if args.tensor_model_parallel_size > 1:
        if not recipe.supports_tensor_parallel:
            raise ValueError("standalone supervised encoder imports require TP1")
        data.contract["tensor_parallel"] = args.tensor_model_parallel_size
        data.contract["sequence_parallel"] = args.sequence_parallel
    if args.data_parallel_size * recipe.micro_batch > cfg.global_batch_size:
        raise ValueError("global batch must accommodate all data lanes")
    restricted = (
        "overlap_param_gather",
        "fp8",
        "fp4",
        "dynamic_context_parallel",
        "use_torch_fsdp2",
        "use_megatron_fsdp",
        "override_opt_param_scheduler",
        "no_load_optim",
        "no_load_rng",
        "finetune",
    )
    incompatible = [name for name in restricted if getattr(args, name, False)]
    if args.cuda_graph_impl != "none":
        incompatible.append("cuda_graph_impl")
    if incompatible:
        raise ValueError(
            "requested combination is unsupported for strict temporal pretraining: "
            f"{', '.join(incompatible)}"
        )
    args.calculate_per_token_loss = True
    args.ddp_average_in_collective = False
    # The shared accounting code reads a concrete vocab size even for continuous models.
    model_cfg = gpt_config_from_args(args, vocab_size_from_tokenizer=False)
    full = pretrain_cfg_container_from_args(args, model_cfg)
    full.checkpoint.save_tokenizer_assets = False
    full.train.supervision_metric = recipe.metric
    feat = {k: data.contract[k] for k in ("registry", "normalizer", "geometry")}
    tc = full.model.transformer
    descriptor = {
        "version": 1,
        "features": feat,
        "input": data.contract,
        "dtype": str(tc.params_dtype),
        "dp": args.data_parallel_size,
        "layernorm_epsilon": tc.layernorm_epsilon,
        "add_bias_linear": tc.add_bias_linear,
        "normalization": tc.normalization,
        "gated_linear_unit": tc.gated_linear_unit,
        "ffn_hidden_size": tc.ffn_hidden_size,
        "non_homogeneous_layers": tc.hetereogenous_dist_checkpoint,
    }
    if encoder_options(tc) != encoder_options(encoder_config(feat, descriptor)):
        descriptor["encoder_options"] = encoder_options(tc)
    if args.load:
        saved = json.loads((Path(args.load) / "temporal.json").read_bytes())
        if "epoch_schedule" not in saved.get("input", {}) and "epoch_schedule" in data.contract:
            # Original descriptors use the same first epoch and have a finite training cursor.
            data.contract.pop("epoch_schedule")
        generation = complete_iteration(
            args.load,
            require_teacher=recipe.uses_masked_predictor,
            step=full.checkpoint.ckpt_step,
            require_cursor=True,
        )
        # The trainer must open the generation whose teacher, cursor and shards we checked.
        full.checkpoint.ckpt_step = int(generation.name.removeprefix("iter_"))
        expected = json_bytes(descriptor)
        if (Path(args.load) / "temporal.json").read_bytes() != expected:
            raise ValueError("incompatible data, schedule or topology for strict resume")
    if args.save:
        publish_descriptor(args.save, descriptor)
    set_run_config(full)
    provider = recipe.datasets

    # Trainer checks this attribute on the provider function before rank-local construction.
    def datasets(counts):
        return provider(counts)

    datasets.is_distributed = True

    # Full forecast fitting ties the last-stage lookup to the first-stage frontend.
    def input_stage(ranks):
        return ranks[:1]

    if args.pipeline_model_parallel_size > 1 and isinstance(data, RecipeData):
        callbacks = [*callbacks, PipelineReaderCallback(recipe)]
    pretrain(
        full,
        datasets,
        ModelType.encoder_or_decoder,
        recipe.forward_step,
        model_provider=recipe.model_provider,
        get_embedding_ranks=(
            None if getattr(recipe, "tie_pipeline_channels", False) else input_stage
        ),
        get_position_embedding_ranks=input_stage,
        callbacks=callbacks,
        build_tokenizer=False,
    )
    if recipe.pipeline_metadata is not None:
        recipe.pipeline_metadata.close()


def main():
    """Train the temporal JEPA with the external window iterator."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--view-workers", type=int, default=0)
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--layout", choices=("dense", "padded", "thd", "auto"), default="dense")
    parser.add_argument("--run-config", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    options, rest = parser.parse_known_args()
    data = RecipeData(
        options.data_manifest, SmokeConfig.read(options.run_config), distributed_launch=True
    )
    recipe = Pretraining(data)
    if options.view_workers < 0:
        parser.error("--view-workers must be nonnegative")
    if options.view_workers:
        recipe.prefetch = PrefetchedViews(data, options.view_workers)
    try:
        launch(recipe, data, options, rest, callbacks=[MomentumCallback()])
    finally:
        if recipe.prefetch is not None:
            recipe.prefetch.close()


if __name__ == "__main__":
    main()
