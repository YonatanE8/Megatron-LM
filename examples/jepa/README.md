# JEPA objective recipes

The objective program combines named losses over a shared image, video or time-series encoder. A recipe specifies the views, the target source for each forecast, the reduction and the coefficient. Each additive loss divides by its own count. The optional distribution penalties operate on complete view groups. The original masked temporal recipe retains its [existing entry point](../timeseries/README.md).

The [reviewed workplan](../../docs/developer/workplans/jepa-objectives/README.md) defines the public corpora, finite training schedules, required comparisons and release gates. The `*_ci.yaml` profiles are compact engineering runs. The `*_bf16_control.yaml` and `*_bf16_candidate.yaml` files specify matched workloads for qualification. Image and video candidates reuse decoded or converted source pixels across views and batch compatible encoder inputs. Each view retains its own crop, photometric draws and patch IDs. Read the [validation criteria](../../docs/developer/workplans/jepa-objectives/validation.md) before using a candidate or making a performance claim.

Full image and video presets use four CPU threads per data owner for reading and transforming the current microbatch. Threads return views in sampler order, and the owner copies those results to its training device. Compact presets use serial transforms. The optional `--view-workers` flag controls separate ordered reader processes.

The `*_bf16_input_candidate.yaml` media presets reuse the source image conversion and reuse each video shard handle within a clip. They use the same encoder calls and statistics as the matched control. Select one with `MEGATRON_JEPA_BENCHMARK_CANDIDATE` when running the benchmark and collective diagnostics.

The image benchmark compares its serial control with `lejepa_image_bf16_prepass_candidate.yaml`. This preset groups equal-resolution crops for the forward pass that collects readouts for the objective. The gradient-carrying pass keeps the control's per-view order. The native preset matched all 624 trained tensors exactly after eight updates on four GB300s. In the first full-size instrumented timing pair, the same grouping processed 11.84 images/s versus 8.42 for the control and matched all 624 trained tensors at update 120. Candidate model FLOP utilization was 0.0512%. The earlier `lejepa_image_bf16_candidate.yaml` batches both passes and changes how statistics are reduced. That combination exceeded the 1% tensor limit. Set `MEGATRON_JEPA_BENCHMARK_CANDIDATE` to its path to reproduce the comparison.

The video `*_bf16_prefetch_candidate.yaml` presets add one batch of host-side public crop and mask preparation ahead of the current GPU update. The scheduled attempt determines every view and mask. The training thread admits the prepared batch and reads any supervision. On the four-rank full video profiles the prepared view tensors occupy about 1 GiB of extra host memory per rank. The benchmark's input stall includes wait time for the prepared batch and its device transfer.

The video `*_bf16_patches_candidate.yaml` presets prepare the same crops and retain their original patch coordinates. They select the admitted RGB patches on the host and transfer those values to the existing per-view encoder. The encoder's attention mask, rotary positions and statistics see the same sequence as the dense crop input. The host normalizes only selected RGB values. For v1, it also renders only frames with retained patches.

The matched UCI candidate prepares normalized features once for the union of the tokens retained across views. Each view keeps its original token IDs, and bidirectional views recompute preceding-observation gaps within their own retained history.

The Weather benchmark uses `ts_jepa_weather_bf16_fp32_predictor_control.yaml` and `ts_jepa_weather_bf16_fp32_predictor_candidate.yaml`. Both keep the predictor in FP32 and the encoder in BF16. On the reference one-layer, width-128 model, the vectorized candidate passed the strict 1% trained-tensor limit at updates eight and 120. The twelve-layer scaling model exceeded that limit. Choose a matched control and candidate with `MEGATRON_JEPA_BENCHMARK_CONTROL` and `MEGATRON_JEPA_BENCHMARK_CANDIDATE` when comparing other precision settings.

The `*_bf16_cache_candidate.yaml` UCI presets retain up to 256 as-of public prefixes per reader. Every draw still selects its own views and computes view-specific history gaps. Supervision continues through the ordinary target reader.

The `*_bf16_forward_candidate.yaml` presets derive the same compact loss gradients from the live forward when each dense data lane has one microbatch. A same-attempt retry reuses that derivative and its single BatchNorm update. Use the control or cache preset for layouts with multiple microbatches.

## LeVJEPA 1.6

Install the locked dev dependencies before launching this preset. Its Muon optimizer uses the `emerging-optimizers` version pinned in `uv.lock`.

Use `METHOD=levjepa_video_v16` for the eight-update scaling-paper preset. It reads 16 frames per clip, makes one global and six local crops, retains 5% of patches and uses a prepended CLS with frame-block causal attention. It pairs local-to-global agreement with SIGReg at weight 0.06, drawing directions independently per data rank from replayable seeds. The hybrid optimizer uses Muon for matrices and AdamW elsewhere. The compact preset uses the canonical public trailer frames at stride one, reduced crop/model dimensions and 32 directions. The paper used 8 fps, larger crop/model presets and 1,024 directions. Export with `--source ema` for this recipe. [Scaling paper](https://arxiv.org/html/2612.06223v1#S2) The named presets route the flattened convolution weight and CLS to AdamW using their ranks in the released encoder. Transformer and projector matrix weights use Muon. Set `muon_source_ranks: false` to resume a checkpoint created with the earlier fork routing. [Source encoder](https://github.com/MLO-lab/LeVJEPA/blob/3ea0dda16030bc0fd6472bf809fc0a0ad836a812/module.py) · [Scaling-paper optimizer](https://arxiv.org/html/2612.06223#S2.SS3)

## Prepare the input

Provision the public files named in [the fixture inventory](fixtures/sources.json). Preparation uses Pillow for images and a pinned FFmpeg 7.1 build or a previously verified canonical RGB release for video. Training reads immutable objects from a manifest. The Weather converter fits the normalizer on observed training rows and keeps the stable row ordinal. Use `--sentinel-preserving` for the released reference data control. For irregular series pass the UCI ZIP, or a compatible existing temporal manifest. `--irregular` applies the documented UCI thinning.

```bash
METHOD=ts_jepa_weather
INPUT=/path/to/weather.csv
RUN=/path/to/fresh/run
python -m examples.jepa.prepare --recipe "$METHOD" --source "$INPUT" --output "$RUN/data"
SPLIT="$RUN/data/manifest.json"
CFG="examples/jepa/configs/${METHOD}_ci.yaml"
```

## Train, resume and export

Run from the fork checkout in a Megatron environment with CUDA, NCCL and Transformer Engine. Supply the same resolved config, data manifest and topology on resume. Use a separate directory for alternate objectives, normalization or layouts. Store run outputs and logs on shared storage when using Slurm.

```bash
train=(python -m torch.distributed.run --standalone --nproc-per-node=4 -m examples.jepa.pretrain)
"${train[@]}" --run-config "$CFG" --data-manifest "$SPLIT" \
  --save "$RUN/control" --audit-dir "$RUN/control-trace"
"${train[@]}" --run-config "$CFG" --data-manifest "$SPLIT" \
  --save "$RUN/restart" --audit-dir "$RUN/restart-trace" --exit-interval 3 --save-interval 3
"${train[@]}" --run-config "$CFG" --data-manifest "$SPLIT" \
  --load "$RUN/restart" --save "$RUN/restart" --audit-dir "$RUN/restart-trace"

python -m examples.jepa.verify_resume --control "$RUN/control" --resumed "$RUN/restart" \
  --control-trace "$RUN/control-trace" --resumed-trace "$RUN/restart-trace"
python -m examples.jepa.checkpoint export-encoder --checkpoint "$RUN/control" \
  --source online --output "$RUN/encoder"
```

The run descriptor binds the recipe, model, view and normalization settings to the source and topology. The resume path validates the selected Megatron generation and cursor before reading a sample. Use `--ckpt-step` to select a retained generation and a fresh output directory. Pass `--view-workers 2` on the resumed launch to read through new ordered workers. The standalone shared encoder exporter uses one GPU. A forecasting experiment can export its trained head by supplying `--checkpoint`, `--head`, `--encoder` and `--output` to `export-forecast-head`. The head carries the digest of the corresponding online encoder and checks the source generation at export.

Use `latent_source: online_detached` for a detached pre-update copy of the online encoder, or select `frozen_encoder` with `latent_encoder_sha256` and supply the exported encoder via `--latent-encoder`. The UCI binary preset schedules the derived switch channel and fits BCE with explicit observed-only support. The deployment command `python -m examples.jepa.predict --encoder ENCODER --head HEAD --prefix PREFIX.pt` reads the artifacts and a version-one `jepa_public_prefix`. The prefix contains `start`, `stop`, `origin` and the original `token_ids`, plus normalized `pixels` for video or the encoded `slots`, `geometry`, `channel`, `modality` and integer `ticks` for time series. It returns standardized and native units.

## Fit and evaluate

```bash
for mode in frozen full; do
  python -m torch.distributed.run --standalone --nproc-per-node=4 -m examples.jepa.fit \
    --run-config "$CFG" --data-manifest "$SPLIT" --encoder "$RUN/encoder" \
    --encoder-mode "$mode" --save "$RUN/$mode"
  python -m torch.distributed.run --standalone --nproc-per-node=4 -m examples.jepa.evaluate \
    --run-config "$CFG" --data-manifest "$SPLIT" --checkpoint "$RUN/$mode" \
    --split test --output "$RUN/$mode.json"
done
```

Weather reports direct prediction from measured history and recursive rollout from a fixed initial prefix. Recursive evaluation feeds back each predicted patch. Image fitting uses the last two CLS activations. Video fitting supports an attentive classifier and a separate `--task pixel_forecast` probe. The public trailer classification scorer uses clip brightness. Supply `--labels` with a labeled corpus for a different classification task. The temporal probe reports native-unit active power error and persistence.

## Qualification

The [functional workflow](../../tests/functional_tests/test_cases/jepa_objectives/workflow.sh) accepts a case, a public input directory and a fresh output directory. Set `MEGATRON_JEPA_PROFILE` to select one family for an individual run. The benchmark case first compares matched same-precision checkpoints and sample traces, then runs three alternating pairs with 20 warmup and 100 measured attempts. It checks the state from each timed pair before selecting a config. It records throughput, peak memory, coverage, and rank-max time spent on input admission and transforms. The image and time-series workflows continue through their finite training schedules and restored downstream evaluation. Video v1/v2 finish at matched timings and use the bounded `release_replay` case for restart, export, and restored brightness and next-frame RGB evaluation. LeVJEPA 1.6 uses the bounded replay case.

Both `benchmark_full` and `benchmark_only` require the GPU name, dense BF16 peak per GPU and specification source shown below. Both stop after writing `paired.json` when any candidate arm reaches 20% model FLOP utilization or less. The `config-name` receipt identifies the selected benchmark preset. With `MEGATRON_JEPA_REQUIRE_OPTIMIZATION=1`, a comparison below the throughput and memory criteria exits after writing its paired timing results. When MFU passes and the relative improvement falls short, the default full image or time-series case finishes its dense control and returns status 3 for the missed optimization gate. Video stops after the comparison. The separate `benchmark_collectives` case uses PyTorch's CUDA profiler on one steady update of each arm. It reports per-rank NCCL device time, including the part with no overlapping CUDA compute kernel. The paired timing comparison excludes these separately profiled runs.

After full training, set `MEGATRON_JEPA_TERMINAL` to the directory containing `input/manifest.json` and `full-encoder/`. Run the `representation_quality` case with `MEGATRON_JEPA_FULL_CONFIG` set to the exact training preset. The workflow compares test-split covariance rank and per-coordinate variance with a step-zero encoder from the same initializer. It fits the same frozen probe on the step-zero encoder for a held-out comparison.

The default recipes use one pipeline stage and one context lane. The BF16 TP2 image, video, pure temporal and Weather scale-test presets include sequence-sharded and synchronous optimizer variants. The video and Weather checkpoints preserve dense Q/K/V order across tensor shards so the exported encoder can restore into a single rank. The fixed PP2 causal-temporal and CP2 bidirectional-temporal scale tests combine shared views with a raw scalar head. PP2 sends one bounded activation stream per view through the ordinary Core schedule. CP2 partitions tokens through fused attention, pools public readouts and assigns each scheduled scalar query to one context rank. The explicit `*_reference_scope.yaml` video variants use reference-minibatch statistics and save per-lane BatchNorm state. Refer to the qualification evidence before using any of these scale layouts.

The `shared_temporal_forecast_tp2*_raw_ci.yaml` presets add the five-minute active-power head to the causal TP2 scale test. Each tensor rank executes the replicated head against the same admitted prefix, and data ranks reduce the unique query population. The latent forecasting presets use dense data parallelism.

The fixed bidirectional context tests pair `lejepa_temporal_context_bf16_fp32_affines_cp2_ci.yaml` and `lejepa_temporal_context_bf16_fp32_affines_cp2_raw_ci.yaml` with the corresponding two-data-lane controls. The shorter `lejepa_temporal_cp2_ci.yaml` and `lejepa_temporal_cp2_raw_ci.yaml` names resolve to the same two presets. They use all-gather attention and FP32 embedding, attention, and affine computations. Projector BatchNorm removes constant shifts, so the pure objective keeps the final LayerNorm bias fixed. The raw forecast recipe trains that bias because it affects the head's predictions. The workflow checks the strict 1% gate on matched gradients and eight-update checkpoints, then verifies exact restart and exports the online encoder and raw head. The earlier `lejepa_temporal_context_bf16_{control,cp2}*_ci.yaml` presets without `fp32_affines` reproduce the intermediate precision comparisons that exceeded 1%. Restore an older checkpoint with its original topology, exchange and precision settings.

The `tensor_optimizer` workflow loads each published BF16 TP2 preset directly. It derives the dense control from the TP2 preset with sequence parallelism off and saves the initial weights before training. It loads those weights into each TP2 layout, refreshes FP32 optimizer copies, and compares exact sample traces and all model and optimizer tensors after eight updates. Each passing layout restarts in fresh processes at update three and exports the restored encoder. The image test keeps patch embedding and position computations in FP32. The video tests keep their backbones in FP32. The Weather test runs the same FP32 attention and normalization computations on the control and tensor lanes. The temporal tests use FP32 affines and gradient reductions. The causal temporal and Weather tests fix the redundant key offset to zero because it cancels under softmax. To resume an older checkpoint, use the preset saved with its run. See the execution receipts before selecting a parallel layout or an image shape-batching optimization.

Keep the pinned control release `22e0391a7ea5d703e067f694f09c9ddc5b9c56b4` and its checkpoints for rollback. Resume the control with its original CLI. To switch to another training objective, start from a separately exported encoder and create a new run.

### Single-GPU qualification and model FLOPs utilization

For video v1, 1.6, v2 and the shared temporal recipes, set
`reuse_single_forward: true` when each data-parallel replica processes its
whole local batch in one microbatch. Set `global_batch` to `micro_batch`
times the number of replicas and use TP, PP and CP sizes of one. The trainer
builds the batch-level objective from the live encoder readouts, then applies
its gradient through that same encoder forward. The option preserves per-view
encoding order. It requires enough device memory for the local microbatch.

Set `three_patch_attention: true` to run Weather's three visible online patches
through a BF16 Triton attention kernel with 64 channels per head. It keeps the
normal query/key/value and output projection parameters. The option applies to
training with dense replicated encoders. The teacher, predictor, longer
sequences and exported encoders retain their ordinary attention operators.

For the gathered video v1/v2 and pure temporal LeJEPA/LeVJEPA objectives,
`rank_ordered_dp: true` assigns complete contiguous microbatches to each data
replica. Video checkpoints also accept the original `rank_ordered_video_dp`
setting. One replica contributes
the shared projector derivative. The recipe sums FP32 gradient shards in ascending
data-rank order and replicates the result. This mode uses synchronous replicated
gradients and TP, PP and CP sizes of one. Keep the microbatch size fixed when
comparing replica counts. Multiple local microbatches introduce an additional
level of FP32 accumulation. The checkpoint records the selected mode.

Set `CUDA_VISIBLE_DEVICES` to a single physical GPU or four local GPUs for
`release_replay`, `benchmark_only` and `benchmark_collectives`. For X20 the
tensor, sequence and optimizer layouts require four communicating ranks.
Choose the matching preset and use one fresh output directory per invocation.

```bash
export MEGATRON_JEPA_PROFILE=levjepa_video_v1
export MEGATRON_JEPA_DEVICE="$exact_cuda_device_name"
export MEGATRON_JEPA_DENSE_BF16_TFLOPS="$dense_bf16_tensor_peak_per_gpu"
export MEGATRON_JEPA_PEAK_SOURCE="$specification_for_the_exact_gpu_sku"
bash tests/functional_tests/test_cases/jepa_objectives/workflow.sh benchmark_only "$inputs" "$fresh_output"
```

The bounded case compares the eight-update checkpoints and work traces, then
measures three alternating pairs. Each arm uses 20 warmup and 100 timed updates.
It checks the final state of each pair, applies the throughput and memory
criteria and requires sustained model FLOP utilization above 0.20 in **each**
candidate arm. All six timing receipts must identify the same physical GPUs.
A new hardware layout requires three new pairs. The v1/v2 candidates transfer
retained patches. The 1.6 timing preset uses 120 updates with 20-update warmup
and decay schedules. Its compact restart and evaluation preset uses eight.

For the named default objectives, `model_flops` counts learned matrix products
and convolutions on the admitted rows and score/value products on visible
attention edges. Video uses the actual retained patches and frame mask.
Temporal forecasting includes supported prediction heads and the detached
teacher forward on eligible targets. Weather counts its tokenizer, three
visible online rows, ten predictor rows and the configured teacher population.
A multiply-add is two FLOPs. A trainable product receives credit for its
forward and the derivatives required by its inputs and weights. Padding,
replay, fixed random projections, collectives and optimizer updates receive
zero credit. Custom objectives require accounting for their own active paths.

The denominator is the sum of rank-maximum end-to-end update times multiplied
by the number of GPUs and the SKU's dense BF16 peak. Reports identify the
metric used for the 20% gate in `mfu_basis`. Older timing receipts with only
transformer projection counts retain the `projection_mfu_lower_bound` measure.

### Bounded Weather batch-size benchmark

On four GPUs, run the following with the same GPU name, dense BF16 peak and
source as the paired benchmark.

```bash
bash tests/functional_tests/test_cases/jepa_objectives/workflow.sh weather_scaling "$inputs" "$fresh_output"
```

This measures 4, 8, 16 and 32 real windows per GPU in one microbatch,
giving global batches of 16, 32, 64 and 128. The reference encoder has
one layer, width 128 and two heads. The larger encoder has twelve layers,
width 768 and twelve heads. Both use 64 features per attention head,
a one-layer FP32 predictor and a BF16 online encoder. The full-window
teacher stores its EMA weights in FP32, casts them to the online parameter
dtypes for its forward pass, and normalizes its targets in FP32.
Every window keeps the same three visible and seven masked
32-row patches.

On four GB300s the reference-size vectorized model's worst tensor deviations
at update eight were 0.227%, 0.231%, 0.309% and 0.415% for 4, 8, 16 and 32
windows per GPU. At the same batch sizes the larger vectorized model's
deviations were 7.352%, 6.079%, 5.164% and 4.220%. In each case the reference
was the samplewise model with the same parameter shapes, data and masks.
The highest end-to-end model MFUs across the four batch sizes were 0.00302%
and 0.122%, respectively. Use `vectorized: false` for the larger model's
samplewise reference.

The samplewise Weather encoder casts its current FP32 EMA teacher weights
once per microbatch, then applies the same snapshot to each window. At update
120 the four larger-model batch sizes matched all 810 logical training tensors
from the original per-window casting implementation. In one matched timing
at each size, reusing the cast increased throughput by 8.5%, 13.2%, 14.0%
and 18.1%. The native implementation at 32 windows per GPU processed
224.4 windows/s at 0.00879% model MFU.

The published Weather split contains only 105 eligible nonoverlapping
training windows. This scaling case prepares a separate manifest from the
same public observations with a 32-row stride in the training split. Of
1,040 eligible overlapping windows, it uses the first 1,024 to give all
eight configurations full batches. A window visit counts once even when
it overlaps another window. Validation, test and train-only normalization
use the original rows. The ordinary Weather recipe uses its original
320-row stride and keeps the short batch at each epoch boundary.

Each configuration compares eight updates of serial and vectorized training
with matching sample and mask traces. It then measures the vectorized
trainer for 20 warmup and 100 timed updates. `scaling.json` records each
model and batch size, the worst trained-tensor error, actual visits, peak
memory, step time, throughput and end-to-end model MFU. Status 3 identifies
a numerical or MFU miss. Each cell is a single timing measurement. The
three alternating pairs in `benchmark_only` are required to qualify an
optimization. To repeat a specific cell with paired controls, use its
generated configs and the same train stride. For example, after the ladder
completes, run the following in the same four-GPU environment.

```bash
MEGATRON_JEPA_PROFILE=ts_jepa_weather \
MEGATRON_JEPA_WEATHER_TRAIN_STRIDE=32 \
MEGATRON_JEPA_BENCHMARK_CONTROL="$fresh_output/larger-32/control.yaml" \
MEGATRON_JEPA_BENCHMARK_CANDIDATE="$fresh_output/larger-32/candidate.yaml" \
bash tests/functional_tests/test_cases/jepa_objectives/workflow.sh benchmark_only "$inputs" "$paired_output"
```

The shared-view recipes accept a positive integer `sigreg_chunk_size`. It sets
how many random projection directions SIGReg evaluates together. The default
is 64. The three temporal `*_bf16_sigreg_candidate.yaml` presets keep the
single-forward workload and evaluate all 1,024 directions in one compiled
call. Larger direction batches can reduce launch overhead and use more
intermediate memory on larger projection batches. Use the matching
`*_bf16_forward_candidate.yaml` as the control. Each pair must pass the
trained-state and end-to-end performance checks before selection.

For a kernel breakdown use `benchmark_collectives` in a separate run with
the same control and candidate files. The trace reports kernel names, call
counts, summed device times and the union of kernel-active intervals on each
rank. For image SIGReg, `lejepa_image_bf16_sigreg_candidate.yaml` keeps the
dense crop and projector path and enables `compile_sigreg` to compile the
bounded characteristic-function reductions. Other shared-view profiles can
use the same option. Its numerical and speed gates apply independently of
the shape-batching candidate.

Video training presets can set `compile_video_rope: true` to compile the
query and key rotary operations together across retained sequence lengths.
The kernel preserves the eager intermediate rounding used by the video
attention blocks. This option uses the same checkpoint tensors and exported
encoder format for v1, v2 and 1.6. Run the bounded comparisons to measure
its effect on a particular model and crop schedule. For example, set
`MEGATRON_JEPA_BENCHMARK_CANDIDATE=examples/jepa/configs/levjepa_video_v1_bf16_rotary_candidate.yaml`
with `MEGATRON_JEPA_PROFILE=levjepa_video_v1` in the `benchmark_only` workflow.

The [data-parallel scaling design](data_parallel_scaling.md) describes the proposed layouts, matched public controls, batch ladder and end-to-end qualification for encoders up to 10B parameters.
