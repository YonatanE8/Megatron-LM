---
title: "Temporal JEPA"
description: "Train and transfer an encoder for irregular multichannel observations."
---

{/*
   Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# Temporal JEPA

Temporal JEPA trains a bidirectional encoder to predict the latent representations of
withheld observations. The online encoder reads the visible history. The predictor
receives the encoded history and scheduled queries. A separate moving-average encoder
supplies targets for queries that have eligible evidence.

## Prepare data and choose a view

Prepare continuous and binary observations with stable source and channel IDs. Record the
acquisition time, when the value became available, whether the value was observed and
which quality flags are known. The reader preserves an observed zero and a known false
flag. Physical-time patches bound the number of observations per token. Only the
training split determines feature scaling.

For retrospective pretraining, select independent targets, time blocks, modalities or
derivation families. For prospective pretraining, define the query channels and times
at the prediction origin. An unavailable future label contributes zero support, while
its scheduled query still receives a prediction.

## Train and recover

The public example runs with Megatron's ordinary pretraining entry point and external
window iterator. Its report includes the FP32 latent-loss sum and the global number of
eligible queries. An iteration with zero global support consumes its real windows and
preserves the optimizer, scheduler and teacher. Successful optimizer updates advance
the teacher once.

Keep the immutable input manifest, recipe and complete checkpoint generations together.
Exact resume restores the same model topology, training schedule, optimizer and data
position. For transfer, export either the online or the moving-average encoder, then
attach a supervised head. Frozen fitting trains the head. Full fitting also updates the
encoder.

The worked example prepares both timelines of the public UCI household-power fixture.
It includes runnable commands for eight-update training, a three-plus-five restart,
encoder export, both forecast fit modes, layout selection and rollback.
[Public-data example and commands](https://github.com/YonatanE8/Megatron-LM/blob/ye_temporal_release/examples/timeseries/README.md)

## Objective-program recipes

The [JEPA objective examples](../../../examples/jepa/README.md) cover shared image and clip views, regular-grid Weather prediction, and as-of temporal forecasts with independently counted raw and latent targets. Their versioned configurations and public qualification workflows are linked from the example guide.
