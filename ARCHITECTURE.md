# Architecture

2026-12-28. This is the map of the whole system: how permissive video becomes a model that ships, how that model reaches a user's lips, and where every number in this repository comes from. It describes what exists today and marks what is planned.

Read it with [the licence gate](docs/provenance-register.md), [the eval contract](docs/eval-plan.md) and [the project memory](docs/memory/README.md). Where this file and those disagree, those win.

The app lives in [espetro/comilla](https://github.com/espetro/comilla). This repository owns the models, the data pipeline and the tools that run them.

## The one-sentence version

Permissively licensed video is mined, cropped to mouths, auto-labelled by a permissively licensed ASR teacher, and used to train a lip-reading model that is exported to ONNX, quantised to int8, and scored by a harness that is the only thing allowed to write a quality number.

## Two tracks

Everything in this project is on one of two tracks, and the licence rules differ completely between them.

| | Track A | Track B |
|---|---|---|
| Purpose | The app that users install | The weights that ship with it |
| Data | Anything, including research-only corpora | Only `accepted` provenance |
| Weights | The published `auto_avsr` checkpoint, research-only | Trained here, MIT or Apache-2.0 |
| Licence status | Non-commercial, research and private study | Commercial use allowed |
| Score meaning | Informational only | Can gate a release |

Track A is what people download today. Track B is the goal. The two meet at one seam: the ONNX encoder that the app loads.

```mermaid
flowchart LR
    subgraph A["Track A — research-only, ships in the app today"]
        A1[auto_avsr LRS3 checkpoint<br/>research-only licence]
        A2[English / Spanish beta<br/>app models]
    end
    subgraph B["Track B — permissive, the goal"]
        B1[CC BY / CC0 / public domain video]
        B2[Trained here<br/>MIT or Apache-2.0]
        B3[espetro/comilla-vsr-es<br/>-fr -it on Hugging Face]
    end
    A1 --> A2
    B1 --> B2 --> B3
    A2 -.->|one seam:<br/>the ONNX encoder<br/>the app loads| B3
```

**The seam is the whole problem.** Track A weights are non-commercial. Track B weights are not good enough. Every honest statement about this project has to name which track it is talking about.

## End to end

```mermaid
flowchart TB
    subgraph MINING["1. Mining — find permissive talking heads"]
        direction LR
        M1[YouTube-Commons<br/>index of CC BY videos]
        M2[Internet Archive<br/>gov.* public domain]
        M3[VOA / Casa Rosada<br/>Palazzo Chigi / EC]
        M4[GRID / AMI<br/>controlled training]
    end
    subgraph CLEAN["2. Cleaning — crop the mouth, check the truth"]
        direction LR
        C1[crop_video.py<br/>MediaPipe landmarks<br/>88x88 gray at 25 fps]
        C2[asr_validate.py<br/>Parakeet TDT 0.6b v3<br/>CC BY 4.0 teacher]
        C3[caption check<br/>pass &le; 15%<br/>reject &gt; 30%]
    end
    subgraph PACK["3. Packaging"]
        P1[dataset_manifest.py<br/>speaker-disjoint splits<br/>the register decides membership]
        P2[to_auto_avsr.py<br/>label CSV tree]
    end
    subgraph TRAIN["4. Training"]
        T1[auto_avsr recipe<br/>Apache-2.0 code]
        T2[CTC + phoneme head<br/>audio teacher head]
        T3[QAT fine-tune then<br/>weight-only int8 STE]
    end
    subgraph EXPORT["5. Export"]
        E1[ops/onnx/export.py<br/>fp32 encoder + CTC]
        E2[quantize.py<br/>dynamic int8]
        E3[export_decoder.py<br/>decoder_step.onnx]
    end
    subgraph EVAL["6. Evaluation — the only writer of scores"]
        V1[eval/run.py]
        V2[eval/results.jsonl<br/>append-only ledger]
    end
    subgraph SHIP["7. Shipping"]
        S1[Hugging Face<br/>Apache-2.0 weights<br/>ATTRIBUTION.csv]
        S2[Comilla app loads<br/>the ONNX encoder]
    end

    M1 --> C1
    M2 --> C1
    M3 --> C1
    M4 --> C1
    C1 --> C2 --> C3 --> P1 --> P2 --> T1 --> T2 --> T3 --> E1 --> E2 --> E3
    E2 --> V1
    E3 --> V1
    V1 --> V2
    E2 --> S1 --> S2
    V2 --> S1

    classDef accepted fill:#e8f5e9,stroke:#2e7d32,color:#1b5e20
    classDef gate fill:#fff3e0,stroke:#ef6c00,color:#e65100
    classDef ledger fill:#e3f2fd,stroke:#1565c0,color:#0d47a1
    class P1 accepted
    class C3 gate
    class V2 ledger
```

## The licence gate, mechanically enforced

The register is a document. The gate is code. A source with no row in [the register](docs/provenance-register.md) does not exist for this project, and the tooling refuses it.

```mermaid
flowchart LR
    subgraph REG["Provenance register — one row per source"]
        R1[accepted<br/>may enter training<br/>and shipping]
        R2[candidate<br/>experiments only<br/>never a gate]
        R3[research-only<br/>experiments and reference evals<br/>never Track B]
        R4[rejected<br/>with a reason]
    end
    R1 --> OK[converter accepts]
    R2 --> NO1[converter refuses]
    R3 --> NO2[converter refuses]
    R4 --> NO3[converter refuses]

    subgraph SUITE["Eval suite kinds"]
        S1[app-smoke<br/>plumbing only]
        S2[research-reference<br/>informational]
        S3[runtime-parity<br/>gates a runtime switch]
        S4[shipping-gate<br/>accepted provenance only]
    end
    OK --> S4
    S2 -.->|never| S4

    classDef good fill:#e8f5e9,stroke:#2e7d32
    classDef bad fill:#ffebee,stroke:#c62828
    classDef gate fill:#fff3e0,stroke:#ef6c00
    class R1 good
    class NO1 bad
    class NO2 bad
    class NO3 bad
    class S4 gate
```

The rule the loader enforces: **a `shipping-gate` suite whose provenance is not `accepted` is refused before anything runs.** That is how "research-only data never reaches a gate that decides what ships" becomes a fact rather than a habit.

Status values, in full: `candidate` (unreviewed), `accepted` (licence and quality reviewed), `rejected` (with a reason), `research-only` (usable in experiments and reference evals, never in a shipping artifact or its training chain).

## Data sources and what each one is for

Sources are not interchangeable. A corpus is worth its licence, its hours and its transcripts together.

```mermaid
flowchart TB
    subgraph STAT["Government and parliamentary candidates"]
        S2[DVIDS US DoD<br/>generally uncopyrightable<br/>commercial use authorised<br/>per-asset and caption controls]
        S3[Casa Rosada, Congreso, Althingi,<br/>Camara video, Senado video<br/>written clarification or lawful access needed]
    end
    subgraph OPEN["Open vocabulary — the only kind that teaches a real model"]
        O1[YouTube-Commons<br/>CC BY 4.0<br/>index only, video from YouTube]
        O2[Internet Archive gov.*<br/>public domain<br/>~816 items, ASR captions]
        O3[VOA, Palazzo Chigi, EC<br/>conditional public domain and CC BY<br/>hundreds of hours, pseudo-labels]
        O4[CCTV17 Migrante Justicia<br/>CC BY 3.0<br/>2.75 h, Parakeet pseudo-labels]
    end
    subgraph BOOT["Controlled training: closed grammar, not open-vocabulary evidence"]
        B1[GRID 51-word grammar<br/>CC BY 4.0, ~28 h<br/>never a quality claim]
        B2[Lombard GRID<br/>CC BY 4.0, ~4-5 h]
    end
    subgraph RESEARCH["Research-only — the yardstick, never a shipping input"]
        RE1[LRS3, LRS2,<br/>VoxCeleb2, AVSpeech,<br/>CMU-MOSEAS, mTEDx]
    end
    S2 --> REG[per-source review<br/>before acceptance]
    S3 --> REG
    REG --> TRAIN[training]
    O1 --> TRAIN
    O2 --> TRAIN
    O3 --> TRAIN
    O4 --> TRAIN
    B1 --> TRAIN
    B1 --> PIPE[pipeline, decode tiers,<br/>relative model comparison]
    B2 --> PIPE
    RE1 --> YARD[yardstick only:<br/>the app model scored<br/>on our clips, never a teacher]
```

The finding that shapes the plan: **there is no permissively licensed open-vocabulary lip-reading corpus for English or Spanish, and no permissive checkpoint or teacher that reads lips.** Accepted open-vocabulary real video is still far below the training need. GRID is controlled training data, not open-vocabulary evidence. That is why the plan is still a data-collection plan, with GRID used to measure model and training choices cheaply.

The House floor is a training-only candidate after the owner re-read House Rule V. Its clip-level technical alignment gate now passes conditionally for measured offsets plus triangular caption/CREC/ASR verification and word-level cutting, with bare caption cutting and naive CREC interpolation rejected. It is still not counted as accepted scale because written clarification or an explicit owner risk decision is required. DVIDS is the next English statutory measurement because commercial use is expressly authorised, subject to per-asset screening, the non-endorsement disclaimer and caption confirmation. Casa Rosada is downgraded to written-clarification required because the licence scope of its YouTube videos is unproven. Palazzo Chigi, EU-owned EC Audiovisual files and exclusively VOA-produced material are conditional sources. Congreso video, Senado video, Alþingi video and Câmara video need written clarification or a lawful access path before harvest. The dataset-release goal is closed: sources are documented and attributed in the register, model cards and paper, and no media corpus or reconstruction package is shipped.

## Training: what is trained and what is not

Two model families exist in this repository. They are not interchangeable, and the difference is the licence.

```mermaid
flowchart LR
    subgraph INIT["Where the weights come from"]
        I1[Random init<br/>clean chain<br/>the current Track B option]
        I2[auto_avsr published checkpoint<br/>LRS3 lineage<br/>research-only<br/>yardstick and calibration only]
        I3[SSL encoder<br/>own pretraining on accepted video<br/>stage 1: no measurable gain]
        I4[enactic japanese-avhubert<br/>Apache-2.0, 2250 h Japanese AV<br/>candidate init, spike S9<br/>never a plan]
    end
    subgraph RECIPE["Recipe — auto_avsr code, Apache-2.0"]
        R1[frontend: 3D conv + ResNet-18]
        R2[encoder: 12-block Conformer, d=768]
        R3[decoder: 6-block Transformer + CTC]
        R4[planned: 10-40M encoder<br/>CTC over phonemes<br/>audio teacher head]
    end
    subgraph LOSS["Loss — the current setting fights us"]
        L1[now: 0.9 attention decoder<br/>the decoder memorises the text]
        L2[planned: CTC only<br/>frame-wise norm<br/>batch 8, horizontal flip<br/>short clips first]
    end
    I1 --> R1 --> R2 --> R3
    I2 -.->|never a Track B init| R3
    I3 -.->|stage 1 inconclusive| R2
    R3 --> L1
    R4 --> L2

    classDef clean fill:#e8f5e9,stroke:#2e7d32
    classDef research fill:#ffebee,stroke:#c62828
    classDef plan fill:#e3f2fd,stroke:#1565c0
    class I1 clean
    class I2 research
    class R4 plan
    class L2 plan
```

The decoder is the problem in the current recipe. With 90% of the loss on an attention decoder that sees the previous tokens, a few hours of video teaches the model the training text instead of the lips. The Spanish run showed it exactly: decoder training loss fell from 317 to 177 while validation rose from 309 to 348, and CTC loss stayed near 410 to 450.

## Export and the two runtimes

One model, two runtimes, and a gate that says they agree.

```mermaid
flowchart LR
    CK[PyTorch checkpoint<br/>767 tensors] --> EXPORT[ops/onnx/export.py]
    EXPORT --> FP32[encoder_ctc.onnx<br/>fp32, ~747 MB<br/>100% frame agreement]
    EXPORT --> FP32D[decoder_step.onnx<br/>fp32]
    FP32 --> QUANT[quantize.py<br/>dynamic int8<br/>per-output-channel symmetric]
    QUANT --> INT8[encoder_ctc.int8.onnx<br/>~200 MB]
    INT8 --> ORT[ONNX Runtime<br/>crates/decode, Rust]
    FP32 --> MLX[Apple MLX<br/>Engine/ in the app]
    ORT -.->|compare the two| PARITY[M1.4 parity gate<br/>wer_delta &le; 1.0 point<br/>argmax agreement &ge; 0.95<br/>latency 552/884/997 ms at T=37/73/151]
    MLX -.-> PARITY
```

The contract the app depends on, from [platforms](docs/platforms.md):

| Thing | Shape and meaning |
|---|---|
| Mouth crop | 25 fps, 88x88, grayscale, upright, unmirrored, normalised `(x / 255 - 0.421) / 0.165` |
| Encoder input | `video` float32 `[1, 1, T, 88, 88]` |
| Encoder output | `log_probs` `[T, V]`, opset 17, default operator domain |
| Decoder input | `tokens`, `memory` `[B, T, 768]`, six cache tensors |

## Evaluation: nothing grades itself

This is the part that makes every number in the repository worth something.

```mermaid
flowchart TB
    subgraph SRC["Score sources"]
        S1[eval/run.py<br/>the only writer]
        S2[human<br/>forbidden]
        S3[an agent reading a log<br/>forbidden]
    end
    subgraph BACK["Backends — the thing scored is the binary"]
        B1[eval/backends/onnx.py<br/>compiled decode --eval]
        B2[eval/backends/mlx.py<br/>compiled lipread --eval]
    end
    subgraph REC["One row per run, append-only"]
        R1[suite_id<br/>model_hash<br/>dataset_hash<br/>metric and value<br/>ts<br/>command<br/>normalization<br/>suite_kind, provenance<br/>threshold, verdict]
    end
    subgraph USE["What a number may be used for"]
        U1[shipping-gate verdict<br/>may block a release]
        U2[informational<br/>research-reference]
    end
    S1 --> BACK --> R1 --> U1
    S2 -.->|not a number| U1
    S3 -.->|not a number| U1
    R1 --> U2
```

A row without a model hash and a dataset hash cannot be reproduced or invalidated later, so it is not a score. `eval/results.jsonl` is append-only: a run appends a row, it never rewrites one.

### The metrics that exist

| Metric | Where | What it means |
|---|---|---|
| `wer` | `eval/comilla_eval/metrics.py` | Word error rate, corpus-level, not mean-of-clips |
| `cer` | same | Character error rate, for spaceless scripts |
| `wer_delta` | parity suites | Candidate runtime error rate minus reference runtime error rate, same clips |
| `argmax_agreement` | backend sidecar | Mean per-clip frame-level argmax agreement between runtimes |
| `compare_window_latency_ms` | backend sidecar | Mean encode-window latency per window length |

`wer` and `cer` pick by language; a manifest may override. Normalization is versioned (`v1`) and never edited in place, so a historical score stays reproducible.

### The metrics that do not exist yet

These are gaps, not oversights. Each one is named here because the next spike needs it.

| Missing | Why it blocks a decision |
|---|---|
| `per` — phoneme error rate | The English base model is planned to output phonemes. WER cannot compare a phoneme model to a word-piece model |
| `label_quality` — the ASR teacher's error rate on the clip | The training signal is only as good as the teacher, and 10.6% of auto-caption clips should have been rejected in one sample |
| `data_yield` — hours accepted per wall hour | Every schedule in the scaling plan depends on it and only one estimate exists |
| `speaker_diversity` — distinct speakers and their share of hours | Several test sets are dominated by one person |
| `crop_agreement` — training crops vs device crops | A 6 to 7.5 WER point GRID gap is measured and unexplained |
| `decode_latency` per tier on the target device | The MLX budget is measured; the ONNX path is not |
| `silence_hallucination_rate` | A model that outputs nothing scores 100% WER; a model that outputs something when silent is a different failure |

## Where the numbers stand

From `eval/results.jsonl`, all 19 rows.

| Result | Value | Reading |
|---|---|---|
| GRID, small model, 33M, letters, training speakers | 43.3% WER | The setup learns. Guessing in the 51-word grammar gives about 80% |
| GRID, same model, unseen speakers | 60.1% WER | Generalisation gap is real and measurable |
| Spanish published checkpoint | 99.9% | 1,921 of 1,927 reference words missing |
| French published checkpoint | 100% | No reference word correct |
| Italian published checkpoint | 99.6% | 882 of 919 words missing, one test speaker |
| English scratch, 40 clips, 60 epochs | 97.2% | Train loss fell, validation rose: pure memorisation |
| ONNX int8 vs MLX parity | 0.0 WER delta | The portable runtime matches the reference |
| MediaPipe vs Vision crops | +5.8 to +7.5 WER points | Training crops and device crops are not interchangeable |
| SSL stage 1 probe | 0.33% loss reduction | Under the 1% floor set in advance. Inconclusive |

The differences between 97% and 100% say nothing about which model is better. All of those are failures. The GRID pair is the only row that says a setup works at all.

## What would have to be true

The plan is a data plan. Every published system that reaches a usable WER does it with hundreds to thousands of hours, and none of those hours are available under a permissive licence today.

```mermaid
flowchart LR
    G1["Licence clear<br/>data, teacher, checkpoint"] --> G2["Hours<br/>~400 h labeled<br/>~1700 h unlabeled"]
    G2 --> G3["Recipe that scales<br/>CTC only, curriculum,<br/>no decoder memorisation"]
    G3 --> G4["Measured on our own<br/>English held-out set<br/>not LRS3"]
    G4 --> G5["Ship under MIT<br/>or Apache-2.0"]
    G1 -.->|today: all four fail| G5
```

The gap between the published systems and this one is the gap between "a licence that permits commercial use" and "a licence that permits commercial use and enough hours to train a model that reads lips". The second one does not exist yet in any published form, which is why the three published checkpoints here are honest about failing.

## Plan for the English base model

From [english-base](docs/memory/english-base.md). An MIT or Apache-2.0 English model that predicts phonemes, every other language a fine-tune of it.

```mermaid
flowchart TB
    A[English base<br/>MIT or Apache-2.0<br/>predicts phonemes] --> B[Spanish fine-tune]
    A --> C[French fine-tune]
    A --> D[Italian fine-tune]
    A --> E[German fine-tune]
    A --> F["Portuguese fine-tune"]
    B --> G[phoneme-to-word<br/>lexicon + n-gram, or<br/>a small Apache-2.0 LM]
    G --> H[ship per language]
```

Why phonemes: the output is shared across languages, so a fine-tune keeps most of the output layer. It also shrinks the output from about 5,000 subwords to a few dozen symbols, which should make a small dataset harder to memorise. That hypothesis is untested.

The plan needs four things chosen before the next run, and the register needs a row for each: the phoneme inventory in IPA with the Spanish, French, Italian and German sounds included from the start; the spelling-to-phoneme source; the phoneme-to-word stage; and phoneme error rate in the harness.

## Related documents

| Document | What it holds |
|---|---|
| [provenance-register.md](docs/provenance-register.md) | The licence gate. Every source, checkpoint, teacher and evaluation asset |
| [eval-plan.md](docs/eval-plan.md) | The contract for every quality number |
| [decisions.md](docs/decisions.md) | Append-only log of decisions and the evidence behind them |
| [memory/](docs/memory/README.md) | What we currently believe, and why |
| [training-pipeline.md](docs/training-pipeline.md) | How the published checkpoints were made |
| [multilingual.md](docs/multilingual.md) | Every published model for our languages, with its licence |
| [research/](docs/research/) | The dated studies |
| [eval/results.jsonl](eval/results.jsonl) | The scores |
