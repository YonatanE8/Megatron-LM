# Timestral encoder pretraining with LeVJEPA 1.6

This native PyTorch recipe trains a Timestral-shaped encoder from random initialization. It learns a representation of a multivariate time window by predicting a global embedding from six local views. The training module has 206,476,032 trainable parameters, including its projector. The upstream 209M model includes a quantile forecast head.

## Architecture and objective

The encoder uses 32-sample patches with value and missingness features, causal patch-end normalization and asinh scaling. Its 24 layers have width 768, 12 heads, gated time attention with half-head RoPE, RMSNorm and a 2,048-wide SwiGLU. Every fourth layer also attends across the variates of the same sample at the same retained timestamp. Each view has a learned CLS per variate. Placing CLS last in the time kernel gives it access to all retained patches while preserving patch causality. The shared projector reads the mean of the final per-variate CLS vectors. We retain original patch coordinates for RoPE. A contiguous local time interval plays the role of a spatial crop in the video recipe. [Timestral configuration](https://huggingface.co/mistralai/Timestral-209M/blob/main/config.json) · [Reference implementation](https://github.com/mistralai/timestral/tree/a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff)

The default global interval covers 1,024 patches. Each of six locals covers half the interval. Each view retains a uniformly sampled 5% of its patches, rounded to the nearest integer with at least one retained. All variates within a view share those timestamps. One backward pass propagates gradients through both sides of the mean squared residual. The loss adds 0.06 times the per-view, batch-size-scaled SIGReg statistic over 1,024 fresh unit directions and a 17-point positive-frequency quadrature. The regularizer is an explicit argument to the objective. [LeVJEPA scaling recipe](https://arxiv.org/html/2612.06223v1#S2)

Muon updates two-dimensional linear weights, including continuous patch projections and both projector matrices. The learned CLS, biases and normalization affine parameters use AdamW. Muon uses Nesterov momentum 0.95, five Newton–Schulz iterations and matrix-specific RMS scaling. AdamW uses betas (0.9, 0.95). Weight decay is 0.04 for rank two or higher. Gradient clipping uses a global norm of 1.0. Both optimizers share a warmup–stable–decay schedule. The bounded default uses one sixth of the schedule for warmup and one sixth for cooldown. The evaluation encoder receives an FP32 EMA update with decay 0.99 after each optimizer update.

The six local views share a batched encoder call. The encoder uses PyTorch SDPA, fused QKV and fused gate/up MLP projections. The hybrid update batches equal-shaped Muon matrices, keeps each matrix's normalization independent, uses fused AdamW on CUDA and updates EMA with a multi-tensor operation. The single-device trainer accumulates gradients into local parameters in one backward pass. With `--packed`, all seven views share the per-layer projection and MLP matrix products, while two causal attention calls preserve the global and local view boundaries. PyTorch compilation is optional.

## Train from real time series

Use a float32 NumPy array of shape [ordered time, channels], with nonfinite readings marked missing. Supply a single contiguous training series already separated from validation and test data. The bounded benchmark stages the array in device memory and samples new windows at every update. For the public fixture, download the original household electricity archive and convert its first 80% of rows.

```sh
curl -fL https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip -o power.zip
python -m examples.jepa.timestral.prepare_power power.zip power_train.npy
python -m examples.jepa.timestral.train --data power_train.npy --precision bf16 --batch 8 --compile --save step20.pt
python -m examples.jepa.timestral.train --data power_train.npy --precision bf16 --batch 8 --compile --resume step20.pt --save step40.pt
python -m examples.jepa.timestral.train --data power_train.npy --precision fp32 --batch 8 --compile
```

The defaults take 20 updates and exclude the first five from timing. The benchmark includes window and view sampling, scaling, projection, both objective terms, backward, clipping, both optimizer updates and EMA. Compilation warmup, initial dataset staging and final checkpoint writes are outside the timer. Each report includes the input hash, seed, precision, elapsed time and model FLOP count. The BF16 run uses FP32 master weights and loss statistics and BF16 Newton–Schulz. The FP32 run disables TF32 and also uses FP32 Newton–Schulz. The input scaler computes causal moments in FP64 in both modes.

The FLOP numerator counts forward and backward matrix products in the first 23 blocks at the actual retained lengths, including the CLS tokens. It omits the final block, patch stem, attention score products, projector and objective for a conservative MFU estimate. Optimizer and EMA work consume elapsed time and receive no FLOP credit. Supply the dense device peak for the selected arithmetic through `--peak-tflops`. Compare BF16 and FP32 using both seconds per update and the corresponding precision-specific MFU. [H100 specifications](https://www.nvidia.com/en-us/data-center/h100/)

For bottleneck attribution, run a separate diagnostic with `--phase-timings`. It reports CUDA-event intervals for view preparation, encoder and projector, objective, backward, finite checks and clipping, Muon, AdamW and EMA. Leave diagnostics off for MFU qualification.

On a single H100 SXM 80 GB, run `python -m examples.jepa.timestral.benchmark_h100 --phase ladder --precision bf16 --data power_train.npy --output run1`. Repeat with phase `compile`, then `confirm`. The ladder tests batch sizes 4, 8, 16 and 32 and includes a two-call encoder control. Confirmation repeats the fastest observed configuration three times with five warmup and 30 timed updates per repetition. Use the same phases with `--precision fp32` for the strict FP32 comparison.

## Short-view training on Hopper

New runs initialize CLS using a truncated normal with standard deviation 0.02. A zero token enters the first pre-normalization layer with a scale set entirely by its epsilon. The initial CLS distribution follows the public LeVJEPA encoder. The stock and short-view controls keep the residual stream, small projector and its batch normalization in FP32. The encoder matrix products use the requested BF16 or FP16 precision. Previous checkpoints select their original zero initialization and autocast policy on resume. Use `--readout legacy` for a new control with the earlier semantics. [Authors' CLS initialization](https://github.com/MLO-lab/LeVJEPA/blob/c1f6049543bbaa1fe652c6def5be157f592b3f92/legacy/vision_transformer.py#L690)

The `--packed --short-views --compile` path groups complete global sequences first and local sequences second. Its temporal kernel performs rotary embedding and causal attention in one tile per short sequence and head. Its backward kernel computes all three input derivatives together. The variate kernel handles the complete channel axis within one program. In the final layer, the time attention evaluates only the CLS queries. Only these queries can contribute to the loss. This mode supports BF16 and FP16 CUDA training with 64 features per head, 1–8 variates and views of at most 64 tokens including CLS. The ordinary packed path provides the stock PyTorch control. Both paths share the model parameters, optimizer partition and objective.

Run `benchmark_h100 --phase short` through the same Python module as above for a BF16 sweep over batches 4, 8, 16, 32, 48, 64 and 80. Then run the confirmation phase in the same output directory. For a short-view candidate, confirmation first compares eight matched updates against compiled stock PyTorch at the candidate batch. It records every failed size and times the fastest setting which passes. For a numerical comparison, use the same seed and save the two BF16 runs at the same update and batch with and without `--short-views`. Compare their model and EMA states with `python -m examples.jepa.timestral.compare_checkpoints reference.pt candidate.pt`. The limit is strictly below 1% relative L2 on each floating tensor, including normalization buffers. Non-floating buffers must match exactly. For a same-backend restart, pass `--exact` to compare all checkpoint contents, including both optimizer states.

IEEE FP16 training selects `--precision fp16`. It uses FP16 encoder matrix products and Newton–Schulz products, FP32 master weights, and an FP32 projector and loss. The optimizer normalizes each Muon direction before its FP16 cast. Dynamic loss scaling starts at 256. An overflow restores BatchNorm buffers, discards gradients, halves the scale and retries the same sampled batch before either optimizer can advance. Checkpoints include the loss-scale growth counter. The H100 confirmation thresholds are at least 40% of dense FP16 peak and at least 50% of dense FP32 peak. The BF16 target remains strictly above 30%. At BF16 batch sizes below 16 the trainer selects the stock packed kernel to preserve checkpoint agreement.


## Fused four-channel FP16 recipe

The optional Hopper path uses PyTorch 2.9.1, Triton and the prebuilt `quack-kernels==0.6.3` package with `nvidia-cutlass-dsl==4.6.3`. Its CUDA kernel compiles at runtime through PyTorch and NVRTC. The qualified workload uses four input channels, 1,024 patches per window and the default global and six local views. The encoder uses FP16 residuals and FP32 master weights. The projector, BatchNorm, objective and EMA use FP32. The optimizer and loss-scale policy match the portable FP16 control.

```bash
python -m examples.jepa.timestral.benchmark_h100 --phase hopper --precision fp16 --data power_train.npy --output h100-fp16
python -m examples.jepa.timestral.benchmark_h100 --phase confirm --precision fp16 --data power_train.npy --output h100-fp16
```

The survey measures batches 128 and 144. Confirmation first checks the candidate's entire eight-update model and EMA against stock attention at the same batch, using activation recomputation so the reference fits. The direct training flags are `--precision fp16 --packed --short-views --compile --hopper-fp16`. Use the same flags for a restart.

Four changes reduce memory traffic in this workload. The loader indexes rolling count, mean and sum of squared deviations once, then combines only the patches inside each sampled window to obtain its causal normalization. Each timed update draws fresh views and normalizes their actual values. The program reports one-time statistics staging separately. The four-channel CUDA attention kernel packs query, key, value and gate for each feature together so a warp can read them in aligned 16-byte loads. The final layer projects every key and value and computes query and gate only for the CLS readouts. The encoder fuses residual addition with RMS normalization and uses the QuACK SwiGLU matrix-multiplication epilogues in both directions. Stored weights retain their original names and shapes. [QuACK v0.6.3](https://github.com/Dao-AILab/quack/tree/v0.6.3)

### Single-H100 qualification

On one H100 SXM 80 GB, the table gives total useful work divided by total elapsed time over three fresh processes. Each process used five warmup and 30 timed optimizer updates. Both runs used the same public UCI training series, four channels per window, and seven views per window. Each sampled window covered 32,768 observations per channel. The arithmetic-specific dense peaks were 989.5 TFLOP/s for FP16 and 67 TFLOP/s for FP32. [Measured source revision](https://github.com/YonatanE8/Megatron-LM/commit/32fed4147f861f7c1caa2a926c71ce3751d1bff9)

| Precision and execution | Windows per update | Seconds per update | Windows/s | Useful TFLOP/s | MFU |
|---|---:|---:|---:|---:|---:|
| FP16, fused four-channel encoder | 144 | 0.352 | 409.6 | 402.0 | 40.63% |
| Strict FP32, compiled stock attention | 32 | 0.915 | 35.0 | 34.3 | 51.20% |

The three FP16 timing windows measured 40.65%, 40.62% and 40.62% MFU with zero overflow retries. The FP32 windows measured 51.31%, 51.18% and 51.12%. After eight matched FP16 updates, all 208 floating model tensors and 200 floating EMA tensors passed. The largest relative L2 deviations were 0.03854% for the model and 0.00276% for EMA. A fresh FP16 process restored at update three and reproduced the uninterrupted update-eight checkpoint byte-for-byte for every tensor, including the two optimizers and loss-scaling state.
