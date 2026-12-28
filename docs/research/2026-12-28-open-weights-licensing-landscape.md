# Open-weights licensing landscape: how the field actually ships models


**Addendum, later on 2026-12-28:** the owner withdrew the dataset-release goal. The ZONOS3 analysis below remains useful background on how other projects document licence partitions, but it is no longer a template this project intends to implement. ComillaVSR will list training datasets in the docs, model cards and paper with provenance and attribution; it will not ship a media corpus or reconstruction package.

2026-12-28. A survey of what permissively licensed AI models actually do about their training data, across speech/audio, image/video/multimodal, and text/code. Written to be shared with other projects. Everything below is quoted or paraphrased from a named primary source retrieved on this date. Code licence, weights licence and training-data licence are three different things throughout; conflating them is the mistake this document exists to prevent.

## The short answer

**Shipping MIT or Apache-2.0 weights over imperfectly licensed or undisclosed training data is the dominant industry norm.** Across roughly 110 checkpoints checked in three domains, only a small minority have a genuinely clean chain. What is unusual is not the chain, it is the disclosure: very few projects name the licences of their training corpora, and almost none publish a per-source evidence file.

**But the clean-chain releases are not imaginary, and they are the ones that survive an audit.** Kokoro, NVIDIA Granary/Nemotron, OLMo, Molmo and ZONOS3 all ship permissive weights over permissive data with documentation. These are the outliers, and they are the outliers that a one-person project can copy without a legal team.

So the practical posture for a one-person project is neither "rebuild everything from scratch" nor "disclose nothing". It is: **license the artifact you own, be explicit about the artifact you do not own, and separate the weight licence from the data terms in writing.** That is what the most defensible permissive-weight releases do.

## Category counts across the survey

| Domain | Sample | (a) Clean chain | (b) Permissive weights over disclosed NC data | (c) Permissive weights over undisclosed data | (d) NC/research-only weights | (e) Bespoke commercial-but-restricted |
|---|---|---|---|---|---|---|
| Speech/audio | 34 | 8 | 9 | 6 | 11 | — |
| Image/video/multimodal | 32 | 2 | 1 | 17 | 3 | 9 |
| Text/code/general | 46 | 6 | 4 | 22 | 7 | 7 |

(c) is the modal category in two of three domains. (d) is the largest single bucket in speech/audio, and the usual reason given is exactly the data licence. Being strict about the chain is not normal; being careful about disclosure is even less normal.

## The taxonomy of weight licences in 2026

| Pattern | Example | What it actually permits |
|---|---|---|
| OSI MIT / Apache-2.0 on weights and code | Qwen3, DeepSeek-R1, Phi-3/4, OLMo, SmolLM3, Granite, gpt-oss | Commercial use and derivatives with notice/attribution. **Says nothing about the training data.** |
| "Open weights" is not open source | OSI OSAID 1.0 (2024-10-28) requires Data Information + code + parameters, all under OSI terms | Only OLMo-family, Pythia and SmolLM3 approach it. OSI's December 2026 assessment: **zero of the 60 most prominent open-weight models meet the Open Source AI Definition.** |
| Community licence with a threshold | Llama 3.x/4 (>700M MAU), Qwen2.5-72B (>100M MAU), DBRX | Commercial below the threshold; separate licence above it. Attribution/naming obligations apply. |
| Bespoke permissive-but-restricted | CreativeML OpenRAIL-M/++-M, Stability Community, DeepSeek LICENSE-MODEL, Gemma Terms, NVIDIA Open Model License, LTX-2.x | Commercial use allowed **plus use-based restrictions** (Attachment A), revenue clauses, acceptable-use policies, remote-restriction rights. |
| Research-only / non-commercial | Mistral Research License, EXAONE NC, CC BY-NC variants, FLUX.1-dev | Non-commercial use only. Often paired with a permissive **code** licence, which is the trap. |
| Weights with no licence stated | DeepSeek-V3 HF frontmatter, many mirrors | Absence of a licence is all-rights-reserved by default. Common in rehosts. |
| Permissive code, restricted weights | DeepSeek-V3 (MIT code, custom weights), YuE2-3B (Apache code, CC BY-NC weights), Ministral | The single most common source of false "permissive" claims. |

## The reusable legal wording

Three exact sentences from real releases, all verified:

- DeepSeek `LICENSE-MODEL`: `"Data" means a collection of information and/or content extracted from the dataset used with the Model... **The Data is not licensed under this License.**`
- Ai2 Dolma: `By using this dataset, you are also bound any license agreements and terms of use of the original data sources.`
- Ai2 Tulu-3 SFT mixture: `different licenses apply to subsets of the data. Some portions of the dataset are non-commercial. We present the mixture as a research artifact.`
- OpenRAIL-M (Attachment A header): `Licensor claims no rights in the Output you generate` and `The Data is not licensed under this License`.

These four lines resolve the exact question a permissive-weight project faces: the grant covers the weights, and explicitly makes no claim about the data.

## The five best precedents, verified directly

### 1. Zyphra ZONOS3 — the closest template to what ComillaVSR wants

Verified from `huggingface.co/Zyphra/ZONOS3-Small` (`cardData.license: apache-2.0`, createdAt 2026-12-17) and its model card `## Training Data` section verbatim.

Apache-2.0 weights. The corpus is **partitioned into one repository per licence family**, with a fixed source-hours/accepted-hours accounting and an evidence file:

| Repository | Licences | Configs | Source hours | Accepted hours |
|---|---|---|---|---|
| ZONOS3-dataset-cc0 | `cc0-1.0`, `public-domain` | 22 | 106,479 | 88,675 |
| ZONOS3-dataset-cc-by | `apache-2.0`, `cc-by-2.0/3.0/4.0`, `mit`, `odc-by-1.0` | 100 | 200,674 | 133,856 |
| ZONOS3-dataset-cc-by-sa | `cc-by-sa-3.0/4.0` | 53 | 12,964 | 4,787 |
| ZONOS3-dataset-labels | `cc-by-3.0`, `cc0-1.0` | 56 | 1,644,745 | 731,672 |

The card states: "Every released source dataset, its license, and supporting provenance are listed in `sources.csv`." The dataset repo carries `license_name: per-source`.

**Why this is the template:** it ships weights plus an itemised corpus with a fixed-hour accounting, it partitions by licence family so downstream users can pick a compatible subset, and it ships a labels-only repo for sources whose media is hosted upstream. That is exactly the structure ComillaVSR wants for a VSR corpus plus a synthetic augmentation set.

### 2. Kokoro-82M — the cleanest small-team precedent

Verified from `huggingface.co/hexgrad/Kokoro-82M` `### Training Details` verbatim:

> "Kokoro was trained exclusively on **permissive/non-copyrighted audio data** and IPA phoneme labels. Examples of permissive/non-copyrighted audio include: Public domain audio; Audio licensed under Apache, MIT, etc; **Synthetic audio generated by closed TTS models from large providers**."

The card footnotes `https://copyright.gov/ai/ai_policy_guidance.pdf` for the synthetic-data rationale and notes "No synthetic audio from open TTS models or 'custom voice clones'". It then ships an enumerated CC BY attribution table:

| Audio data | Duration used | Licence | Added after |
|---|---|---|---|
| Koniwa `tnc` | <1h | CC BY 3.0 | v0.19 |
| SIWIS | <11h | CC BY 4.0 | v0.19 |

82M parameters, a few hundred hours, ~$1000 of A100 time. **This is the proof that a one-person or very small team can ship a permissive model with a documented data chain at modest cost.**

### 3. NVIDIA Granary / Nemotron — the industrial data-card pattern

Granary ships CC BY 4.0 weights and a CC BY 4.0 dataset, with "Original Audio Corpora: See respective source licenses". Nemotron publishes the most thorough data card of any major lab, with headings including `Training, Testing, and Evaluation Datasets`, `Public Datasets`, `Private Non-publicly Accessible Datasets of Third Parties`, `Online Dataset Sources`, and `NVIDIA-Sourced Synthetic Datasets`, plus per-dataset token counts, collection periods, and the teacher model for every synthetic set.

**This is the itemised fixed-hour corpus pattern at scale.** A one-person version is entirely feasible: a manifest with source hours, accepted hours, per-source licence and provenance.

### 4. Ai2 OLMo / Molmo — the OSI-shaped release

OLMo ships Apache-2.0 weights with Dolma/Dolmino under ODC-BY, plus a file-level `provenance.csv`. Molmo 3 (2026-12-02) ships Apache-2.0 weights, 11 datasets and fine-tuning code under one licence. Molmo also discloses what it *cannot* characterise: "we utilize a closed-data SigLIP 2 image encoder" and "closed text-only LLMs for data generation... reduces the transparency of our data collection pipeline".

**The lesson:** disclose the uncertainty, do not launder it. Saying "this part is closed and I cannot verify it" is strictly better than silence.

### 5. Falcon / KittenTTS / PocketTTS — the permissive-tag-over-mixed-data norm

- **Falcon** (`JusperLee/Falcon`): Apache-2.0 code and Apache-2.0 weight tags, README says "The code and the released weights are licensed under the Apache License 2.0... LRS2, LRS3 and VoxCeleb2 are subject to their own licenses" and "Code/weight licensing does not override dataset access or usage terms". Its frozen CTCNet visual encoder is LRW/BBC-trained. **A permissive tag over a research-only chain, disclosed honestly.**
- **KittenTTS**: pico/nano/mini Apache-2.0, corpus not stated; the 1.7B flag model uses a "Stellon Labs Community License" with a <$1M revenue/funding threshold, registration, a "Powered by KittenML" obligation, and **a no-distillation clause**. Repo README: "do not assume the code's license extends to the weights".
- **PocketTTS** (Kyutai): MIT code, CC BY 4.0 weights, gated with a prohibited-use prompt. Voice bank disclosed per-file, including CC BY-NC voices (Expresso, EARS) flagged "Non-commercial use only". **The best per-file licence ledger in the survey.**

These three are the exemplars the ComillaVSR team originally cited. They are the norm, not the exception, and Falcon is honest enough to say so.

## The counter-examples that matter

Being permissive is the norm; **getting it wrong is also the norm, and the field does correct itself.**

- **Spark-TTS** started Apache-2.0 and re-licensed down to CC BY-NC-SA "due to the licensing terms of some training data".
- **Statim** re-audited 163 training-mixture sources and switched to PolyForm Noncommercial "because rights in the training data that Statim does not hold cannot be passed on".
- **BharatGen Sooktam2** changed licence at least three times in 2026 (MIT -> BharatGen Research License -> vendor page claims Apache). **Treat the per-repo LICENSE file, not the vendor page, as truth.**
- **Kakao LM-SPT** ships CC BY-NC weights because Emilia is NC, while Emilia's own HF tag misleadingly reads `cc-by-4.0`.
- **FLUX.2 [klein]** is Apache-2.0 at 4B and non-commercial at 9B: same family, split by size.
- **OSI, December 2026:** zero of the 60 most prominent open-weight models meet the Open Source AI Definition. Permissive weights alone do not make an open-source AI system.

The pattern: **the pressure to fix the chain is real, and the fix is usually a downgrade, not a re-train.** A one-person project is better off disclosing correctly from day one than re-licensing later.

## What ComillaVSR should do

### Licence the artifact you own, disclaim the artifact you do not

Ship three separate strings and a data card, exactly as DeepSeek, OLMo and ZONOS3 do:

1. **Code:** MIT or Apache-2.0.
2. **Weights:** MIT or Apache-2.0, with an explicit clause that the grant covers the weights only.
3. **Data card:** what was trained on, each source's licence, what could and could not be verified, and the sentence "The Data is not licensed under this License".

That is not a legal shield, and this is not legal advice. It is the disclosure pattern the most defensible releases use, and it is strictly better than either silence or an implied claim that the data is clean.

### Separate the three acts, because they have different risk profiles

- **Training** on a source.
- **Distributing the weights** that result.
- **Redistributing the media** or derived clips.

A permissive weight licence is defensible for (1) and (2) under the industry norm with proper disclosure. (3) is a separate, harder question and is the reason NC/ND media cannot be re-hosted under CC BY 4.0. **Do not conflate them.** A "download script + timestamps" dataset is a reconstruction package, not a redistributable dataset, and it does not grant downstream users rights the upstream licence withheld.

### Release the corpus the way ZONOS3 does

ComillaVSR's planned release maps directly onto the ZONOS3 structure:

- A **public-domain/CC0 partition** (US House floor, DVIDS, other statutory sources).
- A **CC BY / Apache / MIT partition** (YouTube-Commons CC BY, GRID, consented recordings).
- A **labels-only partition** for sources whose media stays upstream, with timestamps and transcript mappings.
- A **`sources.csv`** per-source evidence file: URL, licence text, retrieval date, and what could not be verified.
- A **synthetic augmentation set** shipped separately, with its own provenance, following Kokoro's footnoted synthetic-data rationale.

This is achievable by one person. It is a manifest, a fixed-hour accounting and a licence column, not a legal department.

### Do not copy these three things

- A "Modified MIT" that hides a display obligation or revenue threshold (Kimi K2.5, MiniMax Music3, Mistral Large 4).
- A family where the permissive size is small and the capable one is non-commercial (FLUX.2 klein 4B vs 9B).
- A single global `accepted` flag that merges training permission with media-redistribution permission.

### Adopt these two disclosures

- A StarCoder2-style output caveat: "The model can reproduce content from its training data; downstream users remain responsible for the licences of any reproduced material."
- An OLMo-style honest gap statement for anything closed or unverifiable in the chain, including frozen third-party backbones.

## What this document does not settle

Whether training on non-permissive data and distributing the resulting weights is lawful is a separate, live legal question. The dominant industry practice documented here is evidence about **norms and disclosure**, not a legal opinion and not a defence. The US Copyright Office's reports on generative AI training, the Thomson Reuters v Ross Intelligence holding, and the Ninth Circuit's Doe v GitHub decision are the places to read the actual law. A companion legal reading is being prepared separately.

## Sources

All retrieved 2026-12-28. Primary sources only: HF model cards and `cardData.license` via the HF API, `LICENSE`/`NOTICE` files via raw.githubusercontent.com, official vendor licence pages (stability.ai/license, bfl.ai/legal, ai.meta.com/llama/license, gemma.ai/resources/terms, nvidia.com open-model-license, mistral.ai/licenses), OSI (opensource.org/ai/open-source-ai-definition, /ai/open-weights, /ai/checklist), and the Kokoro footnote to copyright.gov/ai/ai_policy_guidance.pdf.

Full evidence tables per domain are held in the ComillaVSR research notes. This document is the synthesis, and every specific claim above names the page it was read from.
