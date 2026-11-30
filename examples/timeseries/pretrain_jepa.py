# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Train the dense temporal JEPA under the normal Megatron pretrain entry point."""

import argparse
import hashlib
import json
import os
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import torch

from examples.timeseries.callbacks import MomentumCallback
from examples.timeseries.checkpoint import complete_iteration, publish_descriptor
from examples.timeseries.data import json_bytes
from examples.timeseries.runner import RecipeData, SmokeConfig, WindowSchedule
from megatron.core import parallel_state
from megatron.core.enums import ModelType
from megatron.core.models.bert.bert_layer_specs import get_bert_layer_with_transformer_engine_spec
from megatron.core.models.jepa.loss import Alignment, latent_loss_sum
from megatron.core.models.jepa.model import JointEmbeddingModel, Predictor
from megatron.core.models.jepa.packing import SegmentedTokens
from megatron.core.models.timeseries.encoder import EncodedViewInput, TemporalEncoder
from megatron.training import pretrain
from megatron.training.argument_utils import gpt_config_from_args, pretrain_cfg_container_from_args
from megatron.training.arguments import parse_and_validate_args
from megatron.training.global_vars import get_train_state, set_run_config


def make_encoder(data, config, pg):
    cfg = data.cfg
    return TemporalEncoder(
        config,
        get_bert_layer_with_transformer_engine_spec(),
        slot_dim=cfg.slots * (4 + 2 * len(data.ds.registry["flags"])),
        geometry_dim=2 * len(data.periods) + 4,
        channels=len(data.ds.channels),
        modalities=len({c.modality_id for c in data.ds.channels.values()}),
        pg_collection=pg,
    )


def restore_contract(module, state_dict, prefix, *_):
    stored = state_dict.get(prefix + "input_contract")
    if stored is None or not torch.equal(stored.cpu(), module.input_contract.cpu()):
        raise ValueError("checkpoint input, model, schedule or topology contract mismatch")


class Pretraining:
    """Own the example providers and keep checkpointed sample progress in TrainState."""

    metric = "latent_mae"

    def __init__(self, data):
        self.data = data

    def model_provider(
        self, pre_process=True, post_process=True, vp_stage=None, config=None, pg_collection=None
    ):
        cfg = self.data.cfg
        if not pre_process or not post_process or vp_stage is not None:
            raise ValueError(
                "dense temporal pretraining currently requires a single pipeline stage"
            )
        pc = replace(
            config,
            num_layers=cfg.predictor_layers,
            hidden_size=cfg.predictor_width,
            num_attention_heads=cfg.predictor_heads,
            num_query_groups=cfg.predictor_heads,
            kv_channels=cfg.predictor_width // cfg.predictor_heads,
            ffn_hidden_size=4 * cfg.predictor_width,
        )
        predictor = Predictor(
            pc,
            get_bert_layer_with_transformer_engine_spec(),
            encoder_width=cfg.width,
            query_width=self.data.query_width,
            pg_collection=pg_collection,
        )
        model = JointEmbeddingModel(
            config,
            partial(make_encoder, self.data, config, pg_collection),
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
        rank, size = (
            parallel_state.get_data_parallel_rank(),
            parallel_state.get_data_parallel_world_size(),
        )
        return tuple(
            WindowSchedule(
                self.data.indices[s],
                rank=rank,
                size=size,
                global_batch=self.data.cfg.global_batch_size,
                micro_batch=self.micro_batch,
                committed=(
                    (lambda: get_train_state().consumed_train_samples) if s == "train" else None
                ),
                eval_batches=self.data.eval_batches,
            )
            for s in ("train", "validation", "test")
        )

    def forward_step(self, iterator, model):
        ids = next(iterator)
        windows = ids if isinstance(ids, tuple) else (ids,)
        device = torch.device("cuda", torch.cuda.current_device())
        xs, qs, ts, alignments = [], [], [], []
        for i in windows:
            x, q, t, plan = self.data.views(i)
            xs.append(EncodedViewInput.from_numpy(x, device))
            qs.append(torch.as_tensor(q, device=device))
            ts.append(EncodedViewInput.from_numpy(t, device))
            alignments.append(
                Alignment.from_keys(
                    plan.queries,
                    plan.teacher.keys,
                    plan.prediction_rows,
                    plan.teacher_rows,
                    pool_cells=self.data.policy.mode == "future",
                )
            )
            if self.audit_dir:
                self.record_view(i, plan, model.training)
        if self.layout == "dense":
            context, queries, teacher = xs[0], qs[0], ts[0]
        else:
            context = EncodedViewInput.concatenate(xs, self.layout)
            queries = SegmentedTokens(torch.cat(qs), tuple(map(len, qs)), self.layout)
            teacher = EncodedViewInput.concatenate(ts, self.layout)
        # Individual window identities were validated before translating local rows to batch rows.
        selections = ([], [], [])
        p_offset = t_offset = eligible_offset = 0
        for a, q, t in zip(alignments, qs, ts):
            selections[0].append(a.predictions + p_offset)
            selections[1].append(a.teachers + t_offset)
            selections[2].append(a.inverse + eligible_offset)
            p_offset += len(q)
            t_offset += len(t.channel)
            eligible_offset += len(a.predictions)
        align = tuple(torch.as_tensor(np.concatenate(s), device=device) for s in selections)
        pred, target = model(context, queries, teacher)

        def loss(output):
            total, count, reports = latent_loss_sum(output, target, align)
            if model.training:
                reports["_samples_seen"] = torch.tensor(
                    sum(i is not None for i in windows), device=device, dtype=torch.int64
                )
            return total, count, reports

        return pred, loss

    def record_view(self, i, plan, training):
        """Record only stable source identities and indices for exact restart validation."""
        phase = "train" if training else "eval"
        rank = torch.distributed.get_rank()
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
                        "window": self.data.ds.windows[i].window_id if i is not None else None,
                        "view": view_hash.hexdigest(),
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
    if int(os.environ.get("WORLD_SIZE", 1)) > cfg.global_batch_size:
        raise ValueError("global batch must accommodate all data lanes")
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
        str(cfg.max_tokens * 2),
        "--max-position-embeddings",
        str(cfg.max_tokens * 2),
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
    if recipe.layout == "dense" and recipe.micro_batch != 1:
        raise ValueError("dense single-window mode requires micro batch size one")
    if recipe.layout != "dense":
        data.contract["layout"] = {
            "attention": recipe.layout,
            "micro_batch_size": recipe.micro_batch,
        }
    if (
        args.tensor_model_parallel_size,
        args.pipeline_model_parallel_size,
        args.context_parallel_size,
        args.global_batch_size,
    ) != (1, 1, 1, cfg.global_batch_size):
        raise ValueError("dense temporal recipe requires TP1/PP1/CP1 and the configured batch")
    if any(
        getattr(args, n, False)
        for n in (
            "sequence_parallel",
            "overlap_param_gather",
            "use_torch_fsdp2",
            "use_megatron_fsdp",
            "override_opt_param_scheduler",
            "no_load_optim",
            "no_load_rng",
            "finetune",
        )
    ):
        raise ValueError("requested combination is unsupported for strict temporal pretraining")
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
        "dp": int(os.environ.get("WORLD_SIZE", 1)),
        "layernorm_epsilon": tc.layernorm_epsilon,
        "add_bias_linear": tc.add_bias_linear,
        "normalization": tc.normalization,
        "gated_linear_unit": tc.gated_linear_unit,
        "ffn_hidden_size": tc.ffn_hidden_size,
        "non_homogeneous_layers": tc.hetereogenous_dist_checkpoint,
    }
    if args.load:
        complete_iteration(args.load)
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
    pretrain(
        full,
        datasets,
        ModelType.encoder_or_decoder,
        recipe.forward_step,
        model_provider=recipe.model_provider,
        callbacks=callbacks,
        build_tokenizer=False,
    )


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--layout", choices=("dense", "padded", "thd", "auto"), default="dense")
    parser.add_argument("--run-config", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    options, rest = parser.parse_known_args()
    data = RecipeData(options.data_manifest, SmokeConfig.read(options.run_config))
    recipe = Pretraining(data)
    launch(recipe, data, options, rest, callbacks=[MomentumCallback()])


if __name__ == "__main__":
    main()
