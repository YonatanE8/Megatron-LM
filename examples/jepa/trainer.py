# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Opt-in single-stage objective composition through Megatron pretrain."""

from functools import partial

from examples.jepa.step import STEP_SUPPORT
from megatron.core.enums import ModelType
from megatron.training import pretrain
from megatron.training.argument_utils import gpt_config_from_args, pretrain_cfg_container_from_args
from megatron.training.arguments import parse_and_validate_args
from megatron.training.global_vars import set_run_config
from megatron.training.training import _ModelProviderWithOptimizer


def run_dense(
    recipe,
    *,
    callbacks=(),
    next_train_iterator=None,
    run_eval=None,
    configure=None,
    optimizer_factory=None,
    tensor_parallel=False,
    context_parallel=False,
    pipeline_parallel=False,
):
    """Launch the normal trainer with recipe-owned data and the counted step gate."""
    args = parse_and_validate_args(
        args_defaults={"tokenizer_type": "NullTokenizer", "vocab_size": 1}
    )
    requested_tensor = (
        args.tensor_model_parallel_size > 1
        or args.sequence_parallel
        or args.use_distributed_optimizer
    )
    eligible_tensor = (
        tensor_parallel
        and args.tensor_model_parallel_size == 2
        and args.bf16
        and not args.overlap_param_gather
    )
    eligible_context = (
        context_parallel and args.context_parallel_size == 2 and args.bf16 and not requested_tensor
    )
    eligible_pipeline = (
        pipeline_parallel
        and args.pipeline_model_parallel_size == 2
        and args.virtual_pipeline_model_parallel_size is None
        and args.bf16
        and not requested_tensor
        and args.context_parallel_size == 1
    )
    unsupported = (
        (requested_tensor and not eligible_tensor)
        or (args.pipeline_model_parallel_size > 1 and not eligible_pipeline)
        or (args.context_parallel_size > 1 and not eligible_context)
        or args.dynamic_context_parallel
        or args.use_torch_fsdp2
        or args.use_megatron_fsdp
        or args.fp8
        or args.fp4
        or args.cuda_graph_impl != "none"
    )
    if unsupported:
        raise ValueError(
            "unsupported JEPA layout or optimizer; choose dense DP or an explicit BF16 scale profile"
        )
    args.calculate_per_token_loss = True
    args.ddp_average_in_collective = False
    model_config = gpt_config_from_args(args, vocab_size_from_tokenizer=False)
    config = pretrain_cfg_container_from_args(args, model_config)
    config.train.supervision_metric = STEP_SUPPORT
    config.train.report_objective_components = True
    config.checkpoint.save_tokenizer_assets = False
    if configure is not None:
        configure(args, config)
    set_run_config(config)
    provider = None
    if next_train_iterator is None:
        provider = partial(recipe.datasets)
        provider.is_distributed = True

    def input_stage(ranks):
        return ranks[:1]

    model_provider = recipe.model_provider
    if optimizer_factory is not None:
        model_provider = _ModelProviderWithOptimizer(model_provider, optimizer_factory)

    pretrain(
        config,
        provider,
        ModelType.encoder_or_decoder,
        recipe.forward_step,
        model_provider=model_provider,
        get_embedding_ranks=input_stage,
        get_position_embedding_ranks=input_stage,
        callbacks=list(callbacks),
        build_tokenizer=False,
        next_train_iterator=next_train_iterator,
        run_eval=run_eval,
    )
