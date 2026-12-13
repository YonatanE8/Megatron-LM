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

On a single H100 SXM 80 GB, run `python -m examples.jepa.timestral.benchmark_h100 --phase ladder --precision bf16 --data power_train.npy --output run1`. Repeat with phase `compile`, then `confirm`. The ladder tests batch sizes 4, 8, 16 and 32 and includes a two-call encoder control. Confirmation checks candidates in measured speed order. A candidate must fit both uninterrupted training and checkpoint continuation, reproduce the checkpoint exactly, and pass its applicable accuracy comparison. The driver records failed candidates and times the first passing configuration in three fresh processes with five warmup and 30 timed updates each. Use the same phases with `--precision fp32` for the strict FP32 comparison.

## Short-view training on Hopper

New runs initialize CLS using a truncated normal with standard deviation 0.02. A zero token enters the first pre-normalization layer with a scale set entirely by its epsilon. The initial CLS distribution follows the public LeVJEPA encoder. The stock and short-view controls keep the residual stream, small projector and its batch normalization in FP32. The encoder matrix products use the requested BF16 or FP16 precision. Previous checkpoints select their original zero initialization and autocast policy on resume. Use `--readout legacy` for a new control with the earlier semantics. [Authors' CLS initialization](https://github.com/MLO-lab/LeVJEPA/blob/c1f6049543bbaa1fe652c6def5be157f592b3f92/legacy/vision_transformer.py#L690)

The `--packed --short-views --compile` path groups complete global sequences first and local sequences second. Its temporal kernel performs rotary embedding and causal attention in one tile per short sequence and head. Its backward kernel computes all three input derivatives together. The variate kernel handles the complete channel axis within one program. In the final layer, the time attention evaluates only the CLS queries. Only these queries can contribute to the loss. This mode supports BF16 and FP16 CUDA training with 64 features per head, 1–8 variates and views of at most 64 tokens including CLS. The ordinary packed path provides the stock PyTorch control. Both paths share the model parameters, optimizer partition and objective.

Run `benchmark_h100 --phase short` through the same Python module as above for a BF16 sweep over batches 4, 8, 16, 32, 48, 64 and 80. Then run the confirmation phase in the same output directory. For a short-view candidate, confirmation first compares eight matched updates against uncompiled stock PyTorch at the candidate batch. It records every failed size and times the fastest setting which passes. For a numerical comparison, use the same seed and save the two BF16 runs at the same update and batch with and without `--short-views`. Compare their model and EMA states with `python -m examples.jepa.timestral.compare_checkpoints reference.pt candidate.pt`. The limit is strictly below 1% relative L2 on each floating tensor, including normalization buffers. Non-floating buffers must match exactly. For a same-backend restart, pass `--exact` to compare all checkpoint contents, including both optimizer states.

IEEE FP16 training selects `--precision fp16`. It uses FP16 encoder matrix products and Newton–Schulz products, FP32 master weights, and an FP32 projector and loss. The optimizer normalizes each Muon direction before its FP16 cast. Dynamic loss scaling starts at 256. An overflow restores BatchNorm buffers, discards gradients, halves the scale and retries the same sampled batch before either optimizer can advance. Checkpoints include the loss-scale growth counter. The H100 confirmation thresholds are at least 40% of dense FP16 peak and at least 50% of dense FP32 peak. The current dense BF16 target is at least 50%. For new BF16 runs with fewer than 32 windows per GPU, the ordinary short-view preset uses uncompiled stock packed attention and the uncompiled objective. This preserves the reference gradient on the measured 4-, 8- and 16-window batches. Checkpoint continuation reuses the original kernel choice. The run record includes the requested and effective compile settings. An explicit `--fused-bf16` benchmark exercises the candidate at the requested batch and reports its measured accuracy. The fused BF16 trainer writes residual and update gradients in their respective precisions in one normalization kernel. Its Muon optimizer updates FP32 momentum and packs each group of up to eight BF16 matrix directions in one kernel before the five Newton–Schulz iterations. The optional `--bf16-patch-residual` mode stores ordinary patch residuals in BF16 and retains each view’s CLS residual in FP32. It updates the CLS rows separately during normalization and backward. The encoder’s forward and backward matrix products use BF16. Use the same option with `benchmark_h100 --phase hopper` and `--phase confirm` to qualify this mode.


## Fused four-channel FP16 recipe

The optional Hopper path uses PyTorch 2.9.1, Triton and the prebuilt `quack-kernels==0.6.3` package with `nvidia-cutlass-dsl==4.6.3`. Its CUDA kernel compiles at runtime through PyTorch and NVRTC. The qualified workload uses four input channels, 1,024 patches per window and the default global and six local views. The encoder uses FP16 residuals and FP32 master weights. The projector, BatchNorm, objective and EMA use FP32. The optimizer and loss-scale policy match the portable FP16 control.

```bash
python -m examples.jepa.timestral.benchmark_h100 --phase hopper --precision fp16 --data power_train.npy --output h100-fp16
python -m examples.jepa.timestral.benchmark_h100 --phase confirm --precision fp16 --data power_train.npy --output h100-fp16
```

The survey measures batches 128 and 144. Confirmation first checks the candidate's entire eight-update model and EMA against stock attention at the same batch, using activation recomputation so the reference fits. The direct training flags are `--precision fp16 --packed --short-views --compile --hopper-fp16`. Use the same flags for a restart.

Four changes reduce memory traffic in this workload. The loader indexes rolling count, mean and sum of squared deviations once, then combines only the patches inside each sampled window to obtain its causal normalization. Each timed update draws fresh views and normalizes their actual values. The program reports one-time statistics staging separately. The four-channel CUDA attention kernel packs query, key, value and gate for each feature together so a warp can read them in aligned 16-byte loads. The final layer projects every key and value and computes query and gate only for the CLS readouts. The encoder fuses residual addition with RMS normalization and uses the QuACK SwiGLU matrix-multiplication epilogues in both directions. Stored weights retain their original names and shapes. [QuACK v0.6.3](https://github.com/Dao-AILab/quack/tree/v0.6.3)

### Single-H100 qualification

The measurements below use a single H100 SXM 80 GB and the 206,476,032-parameter model. Each window contains four channels and 32,768 readings per channel. The global view retains 51 patches and each of the six local views retains 26, plus a CLS token per channel in each view. MFU is total useful model FLOPs divided by the total wall time of 90 complete optimizer updates and the dense peak for the selected arithmetic. Three fresh processes each ran five warmups and 30 timed updates. Peak is 989.5 TFLOP/s for FP16 and BF16 and 67 TFLOP/s for strict FP32. Initial data staging, compilation warmup and checkpoint I/O are outside the timer. [Timing records](results/h100.json)

| Measured execution | Windows/update | ms/update | Windows/s | Useful TFLOP/s | MFU | Target |
|---|---:|---:|---:|---:|---:|---:|
| FP16, fused four-channel encoder | 144 | 350.99 | 410.27 | 402.68 | 40.695% | ≥40% |
| Strict FP32, compiled packed attention | 32 | 915.32 | 34.96 | 34.31 | 51.215% | ≥50% |
| BF16, experimental temporal attention and split residuals | 152 | 372.32 | 408.25 | 400.70 | 40.495% | ≥50% |
| BF16, regular trainer with automatic batch selection | 144 | 358.79 | 401.35 | 393.93 | 39.811% | ≥50% |

FP16 and FP32 were timed at signed revision `bac9f85d6`. At a fixed batch of 80 FP16 windows, stock packed training took 466.15 ms, short-view kernels took 256.89 ms, and the full Hopper path took 206.19 ms per update. The full path thus processed the same windows 2.26 times as fast as stock. The strict FP32 run used the compiled packed PyTorch path with highest matmul precision and TF32 disabled. It sustained 34.31 TFLOP/s against its 67 TFLOP/s peak. [FP16 and FP32 source](https://github.com/YonatanE8/Megatron-LM/tree/bac9f85d6e5c93ab8a834fc96bd9e56165e9594a/examples/jepa/timestral)

The fastest BF16 experiment used BF16 patch residuals and retained each CLS residual in FP32. Its fused short-sequence attention saved per-row log normalizers for backward. The regular trainer at 144 windows has a different temporal kernel. During its instrumented update, window and view preparation took 0.25 ms, the encoder and projector 108.61 ms, backward 230.10 ms and Muon 17.58 ms. GPU busy time averaged 99.2% while Tensor Core activity averaged 50.2% across ten samples. At batch 152 the experimental update must fall from 372.32 ms to 301.54 ms to reach 50% BF16 MFU. [Exact experimental source and replay commands](https://github.com/YonatanE8/Megatron-LM/tree/29c5903afc3b9c65f1e7a7a0a482482ad0e82d31/examples/jepa/timestral) · [BF16 timing and correctness](results/h100-bf16-b152.json)

For FP16 and experimental BF16, every one of the 208 model and 200 EMA floating tensors passed the strict 1% relative L2 limit after eight updates. The largest model deviations were 0.03854% and 0.50890%, respectively. In each of FP16, strict FP32 and experimental BF16, a fresh process continued the three-update checkpoint for five further updates and reproduced the uninterrupted update-eight checkpoint exactly, including optimizer state. The FP16 run had zero overflow retries across its three timing windows. Strict FP32 used the compiled stock implementation as its training path.

### Further H100 experiments

Two optional implementations are preserved at signed revision `31509d7da`: grouped temporal projections and an independent CUDA stream for MLP weight gradients. Their CPU output and gradient checks passed. H100 speed, eight-update device accuracy and device restart still require measurement. The regular training command on this branch uses its existing attention and backward schedule. [Candidate source and test commands](https://github.com/YonatanE8/Megatron-LM/tree/31509d7da00aa493f99da90c33cefb0ea82b7c41/examples/jepa/timestral/experiments)

## BF16 reductions and window data parallelism

New CUDA BF16 runs retain FP32 partial sums inside dense matrix multiplications. On the H100 at batch 112, reduced-precision partial sums in the compiled stock trainer changed a BatchNorm running mean by 11.98% relative to eager PyTorch after eight updates. FP32 partial sums reduced the largest model deviation to 0.662%. Existing BF16 checkpoints retain their original reduction policy when resumed. The H100 BF16 confirmation uses eager PyTorch at the same batch as its accuracy reference.

The optional `--packed --compile --short-views --fused-bf16` path combines four-channel attention, residual normalization, retained-patch input preparation and gated MLP matrix products. It requires QuACK and a supported GPU. The encoder uses BF16 matrix operands, FP32 residuals, FP32 master weights and a FP32 projector. The single-H100 BF16 target is 50% of dense peak.

The optional `--bf16-fp16-residual` setting stores the residual stream in IEEE FP16 and keeps dense encoder and Muon products in BF16. It uses dynamic loss scaling with a starting scale of 256, FP32 master parameters and an FP32 projector. Pass the flag to both `benchmark_h100 --phase hopper` and `--phase confirm` to measure this variant. Its receipts are written under `bf16-fp16-residual/`. The default BF16 benchmark keeps FP32 residuals.

With `torchrun`, each rank encodes a disjoint slice of the same global window draw. The projector, BatchNorm and SIGReg see the global batch. The backward pass sums readout gradients back to each window owner, then averages the parameter gradients before clipping and the Muon and AdamW updates. Checkpoints record the global batch and require the same data-parallel size on restart. `--batch` means windows per rank. The reported step time uses the slowest rank and MFU uses the combined dense peak of all ranks.

The following commands run inside an allocated four-GB300 node. Use a new output directory for each run series. Run the layout and batch surveys for each precision, then qualify a batch size chosen from that precision's survey.

```bash
python -m examples.jepa.timestral.benchmark_gb300 --phase layout --precision bf16 --data power_train.npy --batch-per-rank 4 --output gb300-bf16
python -m examples.jepa.timestral.benchmark_gb300 --phase survey --precision bf16 --data power_train.npy --batch-per-rank 4 8 16 32 --output gb300-bf16
python -m examples.jepa.timestral.benchmark_gb300 --phase layout --precision fp32 --data power_train.npy --batch-per-rank 4 --output gb300-fp32
python -m examples.jepa.timestral.benchmark_gb300 --phase survey --precision fp32 --data power_train.npy --batch-per-rank 4 8 16 32 --output gb300-fp32
```

For qualification, use `--phase qualify` with one surveyed `--batch-per-rank`. The driver compares the eight-update checkpoint against eager training, checks an exact fresh-process restart at update three, and measures three independent processes with 30 timed updates each. The four-device targets are at least 40% BF16 MFU and 50% strict FP32 MFU. These commands define the hardware tests. The release results above cover the single H100.
