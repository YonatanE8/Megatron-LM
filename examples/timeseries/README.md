# Irregular multichannel observations

Run preparation from the repository root with Python 3.12+ and NumPy.
Download the ZIP for Georges Hebrail and Alice Berard's *Individual Household Electric Power
Consumption* dataset (CC BY 4.0). The preparer checks the archive, original member and
raw excerpt before converting any observations. [UCI dataset and license](https://doi.org/10.24432/C58K54)

```sh
python -m examples.timeseries.prepare --source-format uci-household \
  --source /path/to/household.zip --output /tmp/power-measured
python -m examples.timeseries.prepare --source-format uci-household --irregular \
  --source /path/to/household.zip --output /tmp/power-multirate
```

The excerpt runs from 23 April through 6 May 2007 (local civil time). The training,
validation and test periods start on 23 April, 30 April and 3 May. The 64-minute
histories have a five-minute-ahead active-power outcome in the same split.
Missing measurements retain an explicit observed bit. Both profiles add a binary
indicator for positive sub-metering 2 with its source's family ID. The irregular
profile retains voltage on minute residues 0, 1 and 4 modulo 7, and sub-metering 1
on residue 0 modulo 11. Availability at acquisition is an example assumption.

```python
from examples.timeseries.data import TemporalDataset

data = TemporalDataset("/tmp/power-measured/manifest.json")
first = data[0]
print(first.window.window_id, first.events.value[first.events.observed][:5])
```

## Supplying another source

Use `--source-format events-v1 --source DIRECTORY`. Provide the following files.

- `registry.json` declares `major: 1`, `time_unit: "us"`, ordered flag IDs,
  canonical units and channels. Each channel has an integer channel and modality ID,
  label, canonical unit, kind (continuous or binary), presentation (waveform or event),
  role (target, past_only, known_future or static), derivation family and source identity.
  Convert input units and align source clocks before preparation.
- `windows.jsonl` contains one JSON object per window with dataset_id, entity_id,
  encounter_id (may be empty), record_id, window_id, a_us, b_us, origin_us and split
  (train, validation or test). Histories include a_us and exclude b_us. Supply a window
  entry even when it has no events. By default every entity belongs to exactly one split.
  For a single timeline, `splits.json` may declare mode `chronological` and integer
  `intervals` indexed by split.
- `events.csv` contains the header below. Add `flag_known.ID,flag_value.ID` for each
  registered flag. Write integer microseconds and 0/1 booleans. A missing value or
  unknown availability time may be blank. An observed binary value must equal 0 or 1.
  Distinct sequence numbers denote distinct observations. An exact retransmission
  coalesces. Model input selection can impose a stricter as-of revision policy.
- Optional `availability.csv` has columns dataset_id, record_id, channel_id, start_us,
  end_us, state, issued_us and source_seq. States are available, unavailable and unknown.
  An empty issue time or a revision issued after the origin is ineligible.

```csv
dataset_id,entity_id,encounter_id,record_id,channel_id,event_time_us,available_time_known,available_time_us,source_seq,observed,value
example,meter,,record,1,0,1,0,0,1,0
example,meter,,record,1,60000000,0,,1,0,
```

Publication uses same-filesystem hard links and directory fsync on a local POSIX
filesystem. Each output directory identifies one immutable version. Repeating a successful
publication with identical inputs converges on the same manifest. Choose a new output
directory for changed data. The reader verifies every referenced digest on open. Forecast
labels are written separately to `labels.json`, bound to the published manifest digest.
The CSV importer uses a temporary on-disk index to order rows and detect conflicting retransmissions. Set `TMPDIR` to a location with space for the input index and one recording.

A native waveform reader can supply one `WaveformBlock` per contiguous clock interval.
Give each block its channel ID, first acquisition tick, integer period, first source sequence
number and typed value, timing and flag arrays. NumPy memory maps are supported. Construct a
`WaveformRecording((dataset_id, record_id), blocks, channels, nflags)` and call
`recording.read(window, max_events=capacity)` to obtain the same `TemporalBatch` accepted
by the view and patch functions. A gap between two blocks contributes no sample rows.

Run the offline tests with the real ZIP provisioned locally.

```sh
MEGATRON_UCI_HOUSEHOLD_ZIP=/path/to/household.zip python -m pytest \
  --confcutdir=tests/unit_tests/temporal_jepa tests/unit_tests/temporal_jepa/test_data.py
```

## Train, restart and export

Use a Megatron development environment with working CUDA, NCCL and Transformer Engine.
From the checkout root, run the following in Bash with two visible GPUs. The smoke recipe
uses two encoder layers, four windows per global batch and eight optimizer iterations.
The external iterator partitions whole windows across data-parallel ranks. Only training
histories determine the pretraining schedule. The separate forecast label file is first
opened during supervised fitting.

```bash
data=/tmp/power-measured
run_dir=$(mktemp -d)
recipe=(--run-config examples/timeseries/configs/smoke.yaml --data-manifest "$data/manifest.json")
train=(python -m torch.distributed.run --standalone --nproc-per-node=2
       -m examples.timeseries.pretrain_jepa "${recipe[@]}")
"${train[@]}" --save "$run_dir/control" --audit-dir "$run_dir/control-trace"
"${train[@]}" --save "$run_dir/resumed" --audit-dir "$run_dir/resumed-trace" \
  --exit-interval 3 --save-interval 3
"${train[@]}" --load "$run_dir/resumed" --save "$run_dir/resumed" \
  --audit-dir "$run_dir/resumed-trace"
python -m examples.timeseries.verify_resume --control "$run_dir/control" \
  --resumed "$run_dir/resumed" --control-trace "$run_dir/control-trace" \
  --resumed-trace "$run_dir/resumed-trace"
python -m examples.timeseries.checkpoint export-encoder --checkpoint "$run_dir/control" \
  --source online --output "$run_dir/encoder"
```

A restart checks the input manifest, registry, feature statistics, model and schedule
descriptor, topology and the tracked checkpoint generation. Keep each completed generation
and its descriptor. A damaged or incompatible tracked generation raises an error. To recover
from a failed experiment, select a complete archived run directory with its original tracker.
The exporter accepts `--source ema` to select the FP32 momentum encoder.

## Fit a forecast head

Use the same data directory, recipe and encoder artifact for both comparisons.
Each example predicts active power five minutes beyond the end of its history.
The model receives the public query horizon and available observations. The loss
uses the separate label validity bit.

```bash
for mode in frozen full; do
  python -m torch.distributed.run --standalone --nproc-per-node=2 \
    -m examples.timeseries.finetune "${recipe[@]}" --task forecast \
    --encoder "$run_dir/encoder" --encoder-mode "$mode" --labels "$data/labels.json" \
    --save "$run_dir/$mode" --audit-dir "$run_dir/$mode-trace"
done
```

To resume a retained earlier generation, pass `--load "$run_dir/control" --ckpt-step 3`
and use a fresh save directory. The temporal entry point checks the selected generation's
shards and training cursor, verifies agreement between the latest text and binary trackers,
and pins the trainer to the checked iteration. A disagreement between trackers requires
recovery from a verified generation.

The fit audit records parameter and buffer hashes at training start and end, along with
direct optimizer group membership. During evaluation it also fingerprints the actual predictions
and labels and records support per owned window. The restart workflow compares these across
fresh processes for both fit modes. Use the validation split for model selection and the
test split for the final forecast metric. For a multirate replay, prepare the irregular
fixture and start a separate run with its manifest. FLOP estimates in the shared trainer
use its language-model formula. Compare temporal workloads by measured observations and
eligible queries per second.

### Define another supervised task

Pass `--task-spec task.json` to the same fitting command. This example emits two
active-power forecasts for channel 0, each with a scalar output.

```json
{"version": 1, "granularity": "forecast", "loss": "mae", "outputs": 1,
 "unit": "kW", "channels": [0], "horizons_us": [60000000, 300000000]}
```

Use `sequence` for one pooled prediction per window, or `token` for visible patch rows
with optional channel filtering. Use `binary` for one logit, `multiclass` for class
logits, or `mae`/`mse` for continuous output vectors in the declared unit. The label
JSON contains `version: 1`, the manifest SHA-256 in `manifest_sha256`, matching
`granularity` and `unit`, and a `labels` array. Each entry names `window_id`,
`origin_us`, `label_valid` and `value`. Forecast rows additionally name `target_id`
and `horizon_us`. Token rows name `channel_id`, `start_us` relative to the window
start, and `ordinal`. Supply a numeric scalar for a scalar label, or a flat numeric
array of exactly `outputs` elements for regression. A multiclass label is an integer class
index. A missing or invalid label contributes zero support. An observed forecast outcome must lie within its window’s chronological split. The trainer
generates the task grid from the visible input before joining labels. The task and
label digest participate in strict restart checks. The prepared UCI label file uses
the original `--task forecast` contract.

## Availability, split ownership and forecasting

A version-one reader accepts additive window annotations. An omitted encounter ID is the
empty string. Without an availability table, channel status is unknown. Two conflicting
status intervals for the same issue time and source sequence are invalid wherever they
overlap. For an entity split, a source can supply an `entity_groups` array in `splits.json`.
Each entry gives `dataset_id`, `entity_id` and an opaque `group_id`. Windows in a supplied
group must all belong to one split. The data owner supplies the groups.

A registry can supply `unseen_channel_scales`, a map from decimal continuous channel IDs
to positive scales in canonical units. An observed channel without training statistics then
uses zero center and its declared scale. Enabling this feature adds a geometry indicator
for channels with no training observations and binds the choice to the encoder artifact.

Patch widths default to `cell_minutes` across channels. Use a YAML mapping such as
`channel_widths_us: {"2": 60000000}` to override a registered channel's duration in
integer microseconds. The reader, mask generator and encoder feature contract use the
same widths.

The default smoke configuration uses retrospective masking. To run prospective
pretraining, add a `view` mapping to a copy of the smoke YAML. The following offsets
are relative to the prediction origin, in integer microseconds. Both name channel 0
and align with its four-minute cells.

```yaml
view:
  mode: future
  future_cells: [[0, 0], [240000000, 0]]
  teacher_subpatch_cap: 1
```

A scheduled future cell reaches the predictor even when its eventual value is missing.
Only observations and revisions available at the origin can enter the student. The
teacher reads the scheduled evidence horizon within the split. Patches in an overlapping
derivation family are withheld together. To prepare views on separate CPU processes,
pass `--view-workers 2` to pretraining. The default is synchronous. Prefetch operates
on immutable window indices and recovery uses the committed real-window count. Training
and evaluation audit traces include a digest of the typed inputs and target alignment
alongside the window and view identities.
Set `bucket_windows` in the YAML to group nearby training windows by visible context
length within each span of the seeded schedule. The default of one preserves the
original order. Validation and test windows are ordered by prediction origin, with
stable window ID breaking ties, independently of their manifest order.

For a dense window owned by one rank, optional YAML `pool_weights: {cell: 0.25, window: 0.1}`
adds absolute mean residuals pooled by physical cell start or by window. Each group
contributes in proportion to its eligible query count. Data parallelism still normalizes
the sum by the global eligible count. Both coefficients default to zero.

The `momentum` field accepts a constant or
`{version: 1, start: 0.99, end: 0.999, updates: 1000}`. The linear schedule starts at
successful update zero, reaches its endpoint after the specified number of updates and
then holds it. Globally empty or overflowed steps preserve the EMA update counter.

For a token-level head under fixed CP2, pass the globally scheduled token rows to the
head and index labels with the positions returned by `ContextLayout.owned_token_rows`.
The local predictions and labels preserve their relative order, including on an empty owner.

Set `predictor_attention_dropout` and `predictor_hidden_dropout` in the recipe to give the predictor independent dropout probabilities. Omitted values inherit the online encoder settings. The EMA teacher runs in evaluation mode.

Set `view.target_channels` and/or `view.target_families` to restrict retrospective
prediction to registered target channels. For independent masking, `target_groups`
selects a fixed number of time/family groups. The positive integer
`min_target_cells`, `min_context_cells` and `max_attempts` default to one. Coverage
counts distinct channel/time cells. The audit records the number of attempts,
target groups, omitted teacher rows and the reason for an empty selection.

The training schedule pads the tail of each epoch and advances by real windows.
The next epoch deterministically reshuffles training IDs and reseeds views. Fixed PP reads each lane’s CPU inputs for the next global batch before the activation exchange. If a source ends early, all stages receive the failure during that preflight. Evaluation
keeps chronological order. Set `MEGATRON_TEMPORAL_INDEX_DIR` to a shared writable cache
for distributed launches. Rank zero publishes each admission index under a file lock and shares it through
the launch rendezvous. Peer processes open recording payloads only when they own
a data lane. The optional `attention_budget` bounds context, teacher and predictor attention
work per window. A prospective teacher uses its scheduled capacity during admission.

## Execution profiles

| Mode | Pretraining options and constraints |
| --- | --- |
| Dense | `--layout dense` is the single-window reference. The global batch must divide evenly across the data lanes and microbatches. |
| Padded or packed | Use `--layout padded` or `--layout thd` with `--micro-batch-size 2 --bf16 --attention-backend fused`. Context, teacher and predictor have separate document boundaries. `thd` requires a supported native half-precision kernel. |
| Tensor and sequence parallel | Add `--tensor-model-parallel-size 2` and optionally `--sequence-parallel`. Features and indices retain their separate wire types. |
| Distributed optimizer | Add `--use-distributed-optimizer --bf16`. Use synchronous parameter gathering for this example. `--dist-ckpt-optim-fully-reshardable` records parameter-addressable moments for topology comparisons. |
| Fixed pipeline | Use `--pipeline-model-parallel-size 2`, TP1, CP1, noninterleaved dense windows and an even encoder depth. The predictor and supervised head are last-stage modules. Supervised fitting sends one context-capacity activation buffer containing prefix rows. The last stage looks up forecast channels locally. Core synchronizes the two channel-table gradients during full fitting. |
| Fixed context | Use `--context-parallel-size 2 --bf16 --attention-backend fused`, TP1, PP1 and dense single-window input. Teacher evidence and query ownership are resolved separately. CP rank zero owns each sequence-level label. |
| Supervised fitting | Single-window sequence, token and forecast heads accept a fresh output dimension. The public example fits its five-minute forecast. Standalone supervised encoder imports use TP1. The fitter assigns each token label to its unique CP owner. |

Keep the checkpoint topology when doing an exact restart. The exporter reconstructs full
encoder weights in an isolated, one-rank process group. A version-three artifact records source topology, global tensor sizes, chunk offsets and sizes, and dense tensor bindings. It binds its
feature and normalization metadata to backbone options including activation, normalization
and attention dimensions. A downstream fitting recipe can choose its own seed, global batch,
training length and predictor settings. Channel and modality embeddings resolve by stable IDs.
Changing a flag's column position, a channel mapping, a normalization statistic or patch
geometry requires an explicit migration. The loader also reads v2 artifacts and v1 smoke artifacts with the
original default backbone settings. Compare both exports with the distributed checkpoint
on all validation windows as follows.

```bash
python -m examples.timeseries.checkpoint export-encoder --checkpoint "$run_dir/control" \
  --source ema --output "$run_dir/ema"
python -m examples.timeseries.verify_embeddings --checkpoint "$run_dir/control" \
  --manifest "$data/manifest.json" --online "$run_dir/encoder" --ema "$run_dir/ema" \
  --output "$run_dir/validation-latents.json"
```

The report includes checkpoint-to-artifact embedding errors, validation MAE for both the
predictor and a training-target median baseline, feature variance and covariance
participation ratio. For a supported asynchronous `torch_dist` save use
`--async-save --use-persistent-ckpt-worker`, wait for the writer to finish and verify the
durable generation before loading it in a new process.

## Reproduce performance and functional checks

Start from one pinned device for a layout pair. Each command uses the normal Megatron
optimizer. Use fresh output filenames. Run five matched pairs for `high` and `low`,
alternating the layout order for each pair and keeping its device and seed fixed.

```bash
python -m torch.distributed.run --standalone --nproc-per-node=1 \
  -m examples.timeseries.benchmark --profile high --layout padded \
  --output "$run_dir/high-pair-0-padded.json"
python -m torch.distributed.run --standalone --nproc-per-node=1 \
  -m examples.timeseries.benchmark --profile high --layout thd \
  --output "$run_dir/high-pair-0-thd.json"
python -m examples.timeseries.compare_benchmarks "$run_dir" --profile high
```

Each repeat defaults to 20 warmup updates and 100 measured updates. The summaries verify
matching capture hashes and eligible counts before reporting throughput and peak memory.
The storage profile runs separately. Prepare the irregular public fixture and its native
representation, then run both readers through the same optimizer.

```bash
irregular=/tmp/power-multirate
python -m examples.timeseries.waveform_fixture --manifest "$irregular/manifest.json" \
  --output "$run_dir/native"
for reader in events waveform; do
  python -m torch.distributed.run --standalone --nproc-per-node=2 \
    -m examples.timeseries.profile_source --source-profile "$reader" \
    --run-config examples/timeseries/configs/smoke.yaml --data-manifest "$irregular/manifest.json" \
    --native-dir "$run_dir/native" --output-dir "$run_dir/profile-$reader" --train-iters 4
done
```

Each rank records source and feature hashes, transfer time, process peak RSS and logical
payload bytes. On Linux the kernel's process block-read counter includes page-cache
effects. The reader verifies the backing files when it opens the recording. Compare
window IDs and both hashes before interpreting timing differences.

The four-GPU functional case lives in
`tests/functional_tests/test_cases/temporal_jepa/pretrain_dense/`. Its GB300 recipe runs
the standard functional shell harness and checks all eight integer supervision counts.
Provide the original ZIP as `uci-household.zip` in `MEGATRON_UCI_CACHE` (default
`/opt/data`). The GB300 recipe also registers `restart_transfer`, `supervised_tasks` and `parallel_parity`. Replay a product locally with `bash tests/functional_tests/test_cases/temporal_jepa/workflow.sh CASE /path/to/uci-household.zip /fresh/output` on four GPUs. The restart product measures identical post-checkpoint iterations and verifies both fit modes. The empty-update and replay cases in the same directory
exercise the optimizer, rerun state machine and distributed checkpoint readers directly.

For rollback, retain each immutable input and complete checkpoint directory. Use the
corresponding earlier code revision and run directory together. For a layout regression,
start a separate dense run. Loading an incompatible data contract or changing the
checkpoint tracker to point at an unfinished generation fails strict recovery.
