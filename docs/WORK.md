# Work tracker

How work is dispatched across sessions. **GitHub issues are the source of truth for what to do next.** This file is the map; it does not replace the issues.

## Where things live

| Thing | Where |
|---|---|
| What to do next | [GitHub issues](https://github.com/espetro/comilla-vsr/issues) (labelled, milestoned) |
| Licence and provenance decisions | `docs/provenance-register.md` |
| Decision history, append-only | `docs/decisions.md` |
| Research and spikes | `docs/research/YYYY-MM-DD-*.md` |
| System map | `ARCHITECTURE.md` |
| Measured results | `eval/results.jsonl` — written by `eval/run.py` only |
| Current status | `docs/memory/status.md` |

## The workstreams

### Data (the binding constraint)

| Issue | What | Status |
|---|---|---|
| #10 | Measure DVIDS and conditional government-source yield; resolve written-clarification video leads (S3) | DVIDS measured as conditional; recut-validation and Palazzo/EC/VOA measurement pending |
| #9 | Measure House floor training-only yield and CREC alignment (S10) | technical measurement done, written clarification or owner risk decision pending |
| #3 | Data wanted: openly licensed video | open, standing call |
| #1 | YouTube acceptability | open, supplementary not primary |
| #16 | GRID modality preprocessing and training-view manifests | done, issue closed |

The English model needs roughly 400 hours to escape the memorisation regime. YouTube-Commons has a measured ~200h ceiling, so it cannot get there alone. GRID is the controlled training bed for architecture, modality and performance work. Open-vocabulary scale still has to come from accepted real video, consented capture, synthetic data, DVIDS if its per-asset and caption controls pass, and possibly the House floor if its use-rights gate passes; its technical clip-alignment gate has a conditional pass. The DVIDS probe suggests enough conditional English scale to keep pursuing, but not accepted training data yet.

### Model

| Issue | What | Status |
|---|---|---|
| #15 | Performance-first spikes: steady-state baseline, fused AdamW, activation checkpointing | done |
| #17 | Finish GRID recipe, size and output-unit comparison (S1) | in progress |
| #12 | Cross-domain exploration: 2×2 init×output matrix, ASR auxiliary | not started |
| #2 | Roadmap to a model that reads lips | open |
| #4 | Runtime portability across stacks | in progress, separate thread |

Scope deliberately extends beyond the lip-reading literature: AVTSE (Falcon's domain) and ASR as an auxiliary task. The raw-frame arm is parked because the evidence does not justify it before crop-path unification.

### Synthetic data

| Issue | What | Status |
|---|---|---|
| #11 | MuseTalk pipeline and an internal synthetic training partition | not started |

Synthetic data is training input only. Its provenance is documented in the register and in model cards, but no separate dataset partition is released.

### Evaluation and risk

| Issue | What | Status |
|---|---|---|
| #13 | Close observability gaps, add memorisation check, populate the shipping gate | implemented on `feat/harness-metrics-s8` |

`shipping-permissive-v1` now has 50 eligible clips from 25 speakers. It still has no verdict because there is no permissive candidate checkpoint. The current app checkpoint has an informational 37.3607% WER reference score on the same held-out clips.

### Automation

| Issue | What | Status |
|---|---|---|
| #8 | Continuous data-source and synth-approach search | not started |

Licence terms in this space move (UK Parliament banned AI training effective 2026-04-01; BharatGen re-licensed three times in 2026), so the job also re-reads terms of sources already in the register.

## Labels

| Label | Meaning |
|---|---|
| `spike` | Time-boxed experiment with a metric gate |
| `data` | Data sourcing, provenance, corpus |
| `licensing` | Licence, provenance, weight chain |
| `model` | Architecture, init, training |
| `synth` | Synthetic data generation |
| `automation` | Background or scheduled job |
| `adversarial` | Adversarial POV, cross-domain lead |
| `eval` | Evaluation, metrics, harness |
| `priority:high` | Do this first |

## Milestone

**v0.2: Permissive English model** (due 2027-03-31): ship an Apache/MIT English lip-reading model trained on accepted data, replacing the research-only auto_avsr chain. The model card and paper list the datasets used with provenance and attribution. No media dataset or reconstruction package is released.

**Release coupling.** When this milestone lands, `espetro/comilla` issue #120 executes: the app's `Resources/English.json` points at the permissive model, the auto_avsr download is deleted, and `docs/models.md` is updated. The two repositories are linked at release, not before.

## Rules that do not change

- Only `eval/run.py` writes scores. Nothing grades itself. No hand-written numbers.
- Every dataset, checkpoint, teacher and eval asset needs a provenance-register row before use.
- Research-only data never enters a shipping artifact or a `shipping-gate` suite.
- Do not fine-tune or distil from a checkpoint whose data chain is not clean. The auto_avsr checkpoint is a yardstick, never a teacher or an init.
- **The app's current auto_avsr English checkpoint cannot be shipped commercially.** Verified 2026-12-28: BBC terms say "Anything plucked from our services to develop or train artificial intelligence" requires permission, and LRS2 is non-commercial academic research only.
- **It is removed in the next release.** Owner decision 2026-12-28. Tracked in `espetro/comilla` issue #120. It stays only until the permissive English model lands, because its quality is low anyway.

## Dispatching a session

1. Read the issues, pick one, comment that you are taking it.
2. If it needs a new dataset, checkpoint or teacher, add a provenance-register row first.
3. If it produces a number, that number comes from `eval/run.py`.
4. When it finishes, record the outcome in the issue and, if it changes a decision, append to `docs/decisions.md`.
