# Measured 152-window BF16 experiment

This revision preserves the 19 training source files used for the 40.495% dense BF16 MFU measurement on one H100 SXM 80 GB. The regular trainer and the FP16 and FP32 recipes are maintained on the branch tip. The full timing, model/EMA comparisons and exact restart are in [the measurement record](results/h100-bf16-b152.json).

Run at this revision with Python 3.12, PyTorch 2.9.1+cu128, Triton 3.5.1, quack-kernels 0.6.3 and nvidia-cutlass-dsl 4.6.3. Prepare the public UCI training array with `python -m examples.jepa.timestral.prepare_power power.zip power_train.npy`. Its SHA-256 is `027abad68965e77bda708fd2966670ba688b3eecc6732854759e476be2400c22`. Use one visible H100 and an empty run directory for checkpoint and timing output.

```bash
export PURE_CARRY=split SAVED_NORM=norm16 RESIDUAL=full SAVE_RAW=0 GRAM=0 BF16_SCALE=1
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
common=(--precision bf16 --batch 152 --channels 4 --data power_train.npy --packed --peak-tflops 989.5)
fused=(--compile --short-views --hopper-fp16)
python -m examples.jepa.timestral.train "${common[@]}" --reference-recompute --steps 8 --warmup 4 --save eager.pt
python -m examples.jepa.timestral.train "${common[@]}" "${fused[@]}" --steps 8 --warmup 4 --save eight.pt
python -m examples.jepa.timestral.compare_checkpoints eager.pt eight.pt
python -m examples.jepa.timestral.train "${common[@]}" "${fused[@]}" --steps 3 --warmup 0 --save three.pt
python -m examples.jepa.timestral.train "${common[@]}" "${fused[@]}" --steps 5 --warmup 0 --resume three.pt --save resumed.pt
python -m examples.jepa.timestral.compare_checkpoints --exact eight.pt resumed.pt
for repeat in 1 2 3; do
    python -m examples.jepa.timestral.train "${common[@]}" "${fused[@]}" --steps 35 --warmup 5 > "timing-$repeat.log" || exit 1
done
```

The historical switch `--hopper-fp16` selects the fused implementation in this snapshot. The precision argument selects BF16 matrix products. Ordinary patch residuals use BF16, CLS residuals and master parameters use FP32. For the reported MFU, sum the useful FLOPs for the 90 timed updates and divide by their total elapsed seconds and by 989.5 trillion FLOPs/s.
