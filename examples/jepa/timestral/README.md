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
