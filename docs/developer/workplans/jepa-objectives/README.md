# Training LeJEPA, LeVJEPA and TS-JEPA in Megatron

## Context

**Implementation handoff · 5 December 2026 · proposed work.** Start from `22e0391a7ea5d703e067f694f09c9ddc5b9c56b4` on `ye_temporal_release` in the dedicated `YonatanE8/Megatron-LM` fork. This plan is on `ye_jepa_objective_plan`. Create successive review branches in that fork from the last accepted unit. Sign and sign off commits. Push explicitly to the verified fork. The submission destination for any draft, issue or discussion in this assignment is the dedicated fork only. One implementer can own both production and test work. [Baseline tree](https://github.com/YonatanE8/Megatron-LM/tree/22e0391a7ea5d703e067f694f09c9ddc5b9c56b4) · [Repository conventions](../../../../AGENTS.md) · [Contribution guide](../../contribute.md)

The original November plan (planning revision `6873a6cd0a32c21aee4bcdd9d03b7f1264dfb259`) delivered a data contract, continuous encoder, masked latent prediction, training and transfer on Megatron. A JEPA learns from relationships between encoded observations. The existing learner predicts individual held-out representations using a frozen moving-average target. LeJEPA learns image-level agreement between augmented views. LeVJEPA applies that idea to spatial crops of the same video interval using causal attention across frames. For the latter two, gradients flow through both sides of the agreement loss. A shared encoder factory alone cannot change those gradient paths or the loss denominator. TS-JEPA is closer to the current model, but its released regular-grid tokenizer, predictor and forecasting protocol require additional implementation. [Baseline and primary-source audit](evidence.md)

Read this file, then [numerical and data contracts](contracts.md), [training recipes](recipes.md), and [acceptance tests and execution](validation.md). [Evidence](evidence.md) identifies the exact source behind each profile, the original D01–D20 decisions and their measured limits. This package defines the implementation without requiring access to the planning repository, personal logs or this conversation.

## Goal

From a clean fork checkout, one operator can prepare public images, video and time series, train **each named model from random initialization through its configured final update**, interrupt and resume, export the encoder, fit or score a held-out downstream task and recover from failure. Measured optimizations compare with a dense reference on one four-GPU node. Video release evidence comes from bounded functional checks and, for v1/v2, matched timing. Additional irregular-series recipes accept the LeJEPA-style shared-view objective, replaceable representation regularizers and simultaneous raw and latent forecast supervision. Every supported combination must have a published executable case. Quality claims about a paper's benchmarks require its dataset, protocol, compute and independent metrics.

## Non-negotiables

- All new paths use Megatron's ordinary trainer, real data readers, optimizers, checkpoint generations and process groups. Keep research packages and their training frameworks out of production dependencies. Use independent implementations, with licensed, pinned references for parity tests. Public non-clinical data qualify the framework. Patient linkage, device mappings, clinical labels and the later study remain decisions of the data/study owners.
- Apply the forecast origin before any value-dependent transform, tokenization, pooling or selection. Generate future coordinates independently of which labels ultimately exist. Share identical parameters for all online views. Give every tensor an explicit gradient owner and every loss its own unit of support.
- Baseline loaders, CLI, wire formats, objective, checkpoint semantics, dense fallback and certified configurations remain regression requirements. A multi-GPU speed claim requires a numerical comparison and matched-work timing for that specific recipe.

## Deliverables

1. A typed, versioned objective interface with built-in alignment, invariance, SIGReg, variance/covariance and forecast terms. An independent encoder adapter and independently registered loss exercise its public extension points.
2. Fork-owned image, clip, regular-series and irregular-series adapters, reference-compatible model configurations, public preparation commands and bounded, deterministic iterators.
3. Full training, restart, evaluation, encoder export and supervised fitting recipes. Include measured four-GPU controls and optimized profiles, a compact LeVJEPA 1.6 recipe, and temporal and forecasting ablations. [Required profile contents](recipes.md)
4. Atomic changes E01–E24 with matching acceptance cases X01–X24, an environment and input manifest, structural/gradient comparisons, fault tests, paired benchmarks and a clean-checkout replay. [Test specification](validation.md)

## Cross-dev dependencies

The adapter supplies admissible public inputs and a separate supervision package. The learner owns modules, readouts and the graph. Loss providers consume explicitly named outputs and supervision. The step coordinator owns reduction scope, replay, counts and state commits. The recipe owns dataset manifests, model/profile construction and Megatron CLI wiring. Export consumes a completed training generation and its backbone descriptor. The trainer and Core remain the owners of learning-rate scheduling, pipeline transport, gradient synchronization and sharded serialization. [Fork integration points](evidence.md)

```mermaid
flowchart LR
  D[Source and split manifest] --> V[Seeded views and public query grid]
  V --> E[Shared online encoder]
  E --> P[Readouts and projector]
  P --> R[View agreement and regularizers]
  V --> H[Forecast or masked-query head]
  E --> H
  D --> T[Loss-only evidence and optional detached target encoder]
  H --> L[Aligned latent or raw losses]
  T --> L
  R --> S[Weighted objective and successful-update gate]
  L --> S
  S --> C[Full checkpoint]
  C --> X[Strict export and downstream fit]
```

## Detailed atomic tasks list

Paths beginning with `+` are proposed, other paths denote existing integration points. In the table, `J` = `megatron/core/models/jepa/`, `T` = `megatron/core/models/timeseries/`, `A` = `megatron/temporal_data/`, `F` = `examples/timeseries/`, `R` = proposed `examples/jepa/`. Public type names below are proposed unless identified as baseline in the audit. Develop and execute each row's test alongside the change. The dependencies refer to interfaces that must pass before accepting the row.

| Unit | Depends on | Files and reviewable change | Exit proof |
|---|---|---|---|
| E01 | baseline | Pin existing fork, three author trees (both video revisions), license boundaries, runtime and four raw fixtures. Generate a machine-readable baseline inventory from actual definitions and collect legacy test IDs. Save legacy restore/export outputs at the pinned SHA. Add versioned fixture manifests under +`R/fixtures/`. | X01 |
| E02 | E01 | +`J/objectives.py`, +`R/config.py`. Define immutable typed term specs, versioned program, capability validation, explicit extension registry and canonical digest. Compile named profiles into ordered module and reduction requirements before parallel initialization. | X02 |
| E03 | E02 | +`J/multiview.py`, `A/views.py`. Define sample/view/token keys, public queries and isolated supervision. Extend deterministic seed domains, epoch, view, augmentation and admission counters. Preserve existing v1 views through an adapter. | X03 |
| E04 | E03 | +`J/multiview.py`. Build one shared trainable encoder and readout/projector for all views. Provide explicit graph outputs. Bind masked-prediction profiles to existing `J/model.py` and `J/loss.py`. Add optional evaluation-average ownership separate from latent-target ownership. | X04 |
| E05 | E04 | +`J/terms.py`. Implement global-centre/all-views and global/local invariance presets with explicit denominators. Wrap current sparse latent MAE without altering eligibility or old state keys. Produce named metrics and integer support. | X05 |
| E06 | E05 | +`J/statistics.py`. Implement FP32 per-view Gaussian characteristic-function loss, specified quadrature, sample multiplier, shared directions and chunked sufficient statistics. Dense direct-autograd version first. | X06 |
| E07 | E06 | +`J/statistics.py`, +`R/config.py`. Implement regularizer replacement, addition and removal. Land differentiable variance hinge and off-diagonal covariance using masked moments. Validate identities, coefficients, domains and memory budget for covariance width. | X07 |
| E08 | E05–E07 | +`R/step.py`, `F/pretrain_jepa.py`, existing trainer metric/skip gate. Register the opt-in step with the normal Megatron trainer here so later adapters can exercise it before the profile CLI ships. Wire a one-microbatch dense optimizer update with independent denominators and global support OR. Make capabilities explicit wherever code branches on the string `latent_mae`. Add two-pass global-step statistics and exact VJP replay for accumulation as a second commit. | X08 |
| E09 | E03 | +`R/prepare.py` (public preparation dispatcher), +`R/prepare_media.py`, +`R/media.py`. Implement immutable checksummed image and multi-episode video manifests, decoder/color/PTS contract, image directory and clip sampler, fixture converters and worker replay. Bound CPU memory and prefetch per data lane. | X09 |
| E10 | E04, E09 | +`megatron/core/models/vision/jepa_image.py`, `R/media.py`. Use Core vision blocks with flexible spatial grid, image CLS readout and deterministic multi-crop transforms. Honor patch-grid divisibility, resolution groups, last-two-layer probe and true sample ownership. | X10 |
| E11 | E04, E09 | +`megatron/core/models/vision/jepa_video.py`. Implement frame patchification, original token indices, v1 whole-clip CLS mask and v1 rotary semantics. In a separate commit implement v2 sliding-window, last-frame readout, rotary sections and normalized Q/K. Add the scaling-paper LeVJEPA 1.6 recipe with v1 CLS visibility, six local views, rank-local SIGReg directions and Muon–AdamW. Validate dense before optimized attention. | X11 |
| E12 | E03, E04 | `A/views.py`, `A/features.py`, `T/encoder.py`. Build same-span temporal views and physical-time causal readouts. Track latest contributing evidence, deterministic family/channel dropout, known-future rules and per-view coverage. Preserve bidirectional prefix as an explicit profile. | X12 |
| E13 | E04, E09 | +`T/regular_grid.py`, +`R/prepare_series.py`. Register Weather preparation and the existing UCI manifest reader with the E09 dispatcher. Add strict regular-patch reader, Conv1d tokenizer, position-aware online encoder and mask-token predictor. Support released full teacher + extra LayerNorm and paper masked-only teacher as distinct choices. Implement parameter mapping for strict reference comparisons. | X13 |
| E14 | E03, E09, E11, E12 | `F/tasks.py`, +`R/targets.py`. Materialize a deterministic future grid, match observed native scalar, binary, RGB and future latent targets by stable key and split. Publish versioned supervision manifests independently from input schedules. | X14 |
| E15 | E04, E08, E14 | +`J/forecast.py`, `T/heads.py`, +`J/terms.py`. Attach trainable origin-conditioned head(s) during pretraining. Route raw time-series, raw pixel and detached future-latent targets through independent losses. Implement combined and standalone ablations with explicit target source. | X15 |
| E16 | E08, E10–E15 | +`R/pretrain.py`, +`R/configs/`, `F/runner.py`. Ship resolved end-to-end recipe variants from the recipe table. Implement real runner selection, attempt/accepted-update/epoch stopping rules and validation reduction for each term. Test the final partial batch and fault-injected skip against the prescribed endpoint. Package reader and model dependencies on the qualified ARM64 image. | X16 |
| E17 | E16 | `F/checkpoint.py`, +`R/checkpoint.py`, `F/verify_resume.py`. Bind all module/optimizer/RNG/buffer/cursor state to the committed generation and descriptor v2. Support legacy resume through the v1 path and strict encoder export across all adapters. For forecast runs export and reload the trained deployment head alongside its matching encoder. | X17 |
| E18 | E13, E17 | +`R/evaluate.py`, +`R/fit.py`, `F/finetune.py`. Wire image linear probe, video token probe, TS next-patch fitting with rolling and direct forecast protocols and temporal frozen/full fitting. Record native-unit metrics and coverage against persistence. | X18 |
| E19 | E08, E16, E17 | +`R/parallel.py`, `J/packing.py`. Qualify DP1/2/4 with unequal counts, then group by resolution/length, pre-attention drop, pack only compatible masks, chunk statistics, prefetch input. Bound memory. Keep dense execution selectable. | X19 |
| E20 | E17, E19 | `J/packing.py`, +`R/parallel.py`, per-adapter layer specs. Add TP2 with SP off/on, BF16 and synchronous sharded optimizer. Assemble projection coordinates exactly once and restore corresponding master weights/moments. | X20 |
| E21 | E17, E19 | `J/pipeline.py`, `F/transport.py`, +`R/parallel.py`. Replace fixed two-stream assumptions only on opt-in path. Define bounded multi-view envelope and gradient return for each live stream, last-stage term ownership and coherent pipeline replay. | X21 |
| E22 | E17, E19 | `J/context.py`, +`R/parallel.py`. Assign per-document readouts and queries, route summary gradients, construct causal block masks with absolute token IDs, reduce each label/statistic once across CP. Reject infeasible backends before allocation. | X22 |
| E23 | E16–E22 | `F/benchmark.py`, +`R/benchmark.py`, +`R/configs/`. Benchmark each named recipe against its own correct dense reference. Publish winning config, optimizer/precision, useful work/s, memory and input costs. Run finite corpus schedules for image and time series. For video v1/v2, finish at matched timing and use compact checkpoints for the restart, export and downstream checks. | X23 |
| E24 | E17, E18, E23 | +`R/README.md`, `docs/user-guide/features/temporal_jepa.md`, feature navigation and new products adjacent to `tests/test_utils/recipes/gb300/temporal-jepa.yaml`. Run real workflows and negative cases from a clean fork checkout. Deliver per-profile compatibility, commands, logs, hashes, failure/recovery record and release ledger. | X24 |

**Contribution sequence.** Start with E01/E02 inheritance and a typed loss definition, then E03–E08 and an actual two-loss CPU and GPU step. Build adapter-specific components behind this exercised API. E09–E13 may proceed in dependency order independently of forecast heads. Train all dense profiles before optimizing. Qualify DP before TP, fixed PP and fixed CP. Publish the defaults only after the comparative benchmarks. No change to a shared subsystem without inspecting the current implementation, running the affected existing regressions and recording why a recipe-local change cannot satisfy the contract. [Upstream overlap and refresh](evidence.md)

## Data & contracts

Schema v2 describes a training graph. Existing observation schema v1 remains the input for irregular-series training. Resolved method, source identities, units, availability, augmentation, normalization, tensor layouts, term reductions, state ownership and version migration are specified in [contracts.md](contracts.md). Each enabled term defines its admissible input, loss-only target, unit of count, minimum support, gradients, normalization scope and rank ownership.

## Compatibility

Baseline dense, padded/packed, TP/SP, sharded optimizer, fixed PP and fixed CP continue on the original recipe. New profiles gain support one row at a time under the [qualification matrix](validation.md). Default production target is single-node DP4 BF16 on four GB300s. Dense FP32 is the reference. Unsupported intersections, changed-layout training resumes, dynamic CP, virtual pipelines, FP8 and streaming KV inference require new evidence and explicit configuration support. Decoder/normalizer and objective changes start a new training run. Encoder transfer may reuse compatible learned features.

## Verification plan

Unit and contract cases cover analytical loss values, gradients, view construction, joins, schema and restore. Integration cases use real transformer layers, optimizer and distributed collectives. End-to-end cases cover training to the configured endpoint, fresh-process restart, export, fitting and performance. Fuzz tests save failing seeds and inputs. The [acceptance plan](validation.md) specifies independent expected results, commands, precision, thresholds, artifacts and later manual checks.

### Manual replay

The operator runs the [clean-checkout commands and expected outputs](recipes.md) and checks the reported source of the exported encoder, optimizer endpoint and held-out support. Automated verification and subsequent human review have distinct owners in [validation.md](validation.md).

## Rollback plan

Use immutable input manifests and run directories. A failed optimization selects the passing dense profile in a fresh run or resumes a compatible completed generation on the same layout. Keep the last two validated generations. Re-read hashes, state keys, training cursor and next actual sample before discarding the previous generation. Restore a v1 job with its original descriptor, baseline binary and immutable inputs. Revert in reverse dependency order. An exported encoder initializes a new experiment with new objective, optimizer and counters. Record the provenance in the new descriptor.

## Risks and unresolved external conditions

Batch-dependent projectors and nonlinear regularizers make an apparently correct microbatch average numerically wrong. Future data can leak through scheduling, masks, normalization and even a cell timestamp. Fixed pipeline/context routes can multiply statistical counts or silently discard gradients. The tests include a targeted counterexample for each. Data ownership, original paper-scale compute, public CI availability and exact container qualification are external dependencies. Keep resource limitations and untested configurations in the release record. Separate model quality, reference agreement and optimization results in that record.
