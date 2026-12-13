# Single-H100 BF16 candidates

This revision adds two optional changes to the regular BF16 trainer. The first groups temporal attention heads in the projection output. The second schedules up to four MLP weight-gradient jobs on a separate CUDA stream and joins them before gradient clipping. The default head-group count is one, and the default overlap depth is zero. Full-width CPU arithmetic and compiled backward checks are available below. The candidate GPU speed, eight-update H100 parity, and 152-window restart still require measurement.

From the root of the checkout, use the public training array and H100 runtime described in the main recipe. Run each command in its own process. Use a fresh output location for each GPU run.

```bash
python -m examples.jepa.timestral.experiments.verify_layout
python -m examples.jepa.timestral.experiments.verify_short_attention
python -m examples.jepa.timestral.experiments.verify_weight_gradients
python -m examples.jepa.timestral.experiments.verify_compiled

python -m examples.jepa.timestral.experiments.qualify --data power_train.npy --results restart-152 --restart-152-only
python -m examples.jepa.timestral.experiments.measure_projection --batch 144 --output head-layout.json
python -m examples.jepa.timestral.experiments.qualify --data power_train.npy --component head-layout.json --results bf16-qualification
```

The timed qualification uses complete optimizer updates, three fresh processes, the fixed 989.5 TFLOP/s dense H100 peak, eager-reference accuracy and exact restart. Its output records failed candidates and the actual measured MFU.
