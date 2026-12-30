# Research leads and spike plan

2026-12-28. Desk research and verification. Nothing was trained and no scores were written for this document; every licence claim names the page it was read from. The spike queue below is the current execution order. Each one is scored through `eval/run.py` and gated before it changes a shipped artifact.

Read with [ARCHITECTURE.md](../../ARCHITECTURE.md), [the register](../provenance-register.md), [english-base](../memory/english-base.md) and [the scaling plan](2026-12-24-vsr-scaling-plan.md).

**Owner correction, later on 2026-12-28:** the dataset-release goal is withdrawn. The paper and docs will list which datasets were used; no redistributable corpus or reconstruction package is planned. GRID is now training data for the controlled model loop rather than only a pipeline check. Performance measurement spikes run before the quality spikes. After re-reading House Rule V, the House floor is back as a training-only candidate: no media redistribution, no public examples, no advertising or political use, and no training before the clip-level CREC alignment gate passes. See [the GRID modality and ranking note](2026-12-28-grid-modalities-and-training-rank.md).

**Licence resolution, 2026-12-29:** the government and parliamentary rows were re-read by four research workers and spot-checked against primary terms. Casa Rosada is downgraded from accepted to written-clarification required because the sampled press-conference video is a Vocería Presidencial YouTube upload with no CC marker. Senado open data, Câmara text/API data, Palazzo Chigi CC-marked videos, EU-owned EC Audiovisual files and exclusively VOA-produced material remain usable under their named conditions. Senado video, Congreso video, Alþingi video, Câmara video and Casa Rosada video are not harvestable training sources yet. See [the licence-resolution note](2026-12-29-licence-resolution.md).

## Executive summary

Three questions were asked: can we ship permissively licensed weights, can we get better quality beyond English, and can we build permissively licensed data that allows commercial use.

The answers, after verifying the model and dataset landscape directly:

1. **Permissive weights: one init lead found, and it needs a spike.** Every published lip-reading *recognizer* we could verify carries a non-commercial chain, including several that wear an Apache-2.0 tag. But `enactic/japanese-avhubert-*` is Apache-2.0, pretrained from scratch on ~2,250h of Japanese AV data, and is the only permissive self-supervised visual encoder we found. It is a candidate init, not a plan, because it is Japanese and audio-visual. Spike S9 tests it.
2. **Better quality beyond English: not by reusing anyone else's checkpoint.** The best Spanish, French and Italian models (MultiVSR, ViSpeR, Yeo et al.) are all non-commercial. The gap is hours, not architecture.
3. **Permissive data for commercial use is still the bottleneck.** No permissively licensed open-vocabulary lip-reading corpus exists for any language we target. The dataset-release goal is closed, so the project will document and attribute training data rather than redistribute it. GRID becomes the controlled training bed because it is synchronized, aligned and legally usable. Open-vocabulary scale still has to come from accepted real video, consented capture, synthetic data, and possibly the House floor if its alignment and use-rights gates pass.

## Part 1 — Verified model licences

Code, weights and training data are three different things. A permissive code licence does not make the weights commercially usable. The table below separates them.

### The primary target: `alisharjeell/SilentWhisper3`

Read from the [model card](https://huggingface.co/alisharjeell/SilentWhisper3), the [files list](https://huggingface.co/alisharjeell/SilentWhisper3/tree/main), and the HF API (no `license` tag in `cardData`; `cardData` carries only `language`, `tags`, `pipeline_tag`).

| Component | File(s) | Code licence | Weight / data terms | Commercial? |
|---|---|---|---|---|
| Visual backbone | `sw3_encoder_ctc.int8.onnx`, `sw3_decoder_attn.int8.onnx` | auto_avsr code Apache-2.0 | Card credits "Auto-AVSR (Ma et al., **research / non-commercial weights**)". Fine-tuned on StormHacks, Confusable-100, Heard and LRS3 | **No** |
| Faint-whisper acoustic | `sw3_small_en_*`, `sw3_base_en_*` | openai/whisper code MIT | `whisper-small.en` / `whisper-base.en` are Apache-2.0 on the Hub. Fine-tuned on Hebrish/Whispered-Sentences, ylacombe/expresso, faint-degraded Librispeech | Whisper weights yes, data mixed |
| Language rescorer | `smollm2_360m_int8.onnx` | — | SmolLM2-360M, Apache-2.0 | Yes |
| Visual vocabulary | `tokens.json` | — | auto_avsr unigram 5000 | Follows the backbone |
| Face landmarks | — | — | MediaPipe Face Mesh, Apache-2.0 | Yes |

**Verdict: the bundle is NOT permissively licensed.** The decisive link is the visual backbone, which the card itself calls "research / non-commercial weights". The rest of the bundle (SmolLM2, MediaPipe, the Whisper acoustic graphs) is permissive, but the encoder is the part that reads lips, and it is not.

Also checked: `alisharjeell/SilentWhisper1` (no licence tag), `SilentWhisper2` (tagged `license:mit`, but the same auto_avsr lineage), and `SilentWhisper3.5`, which is explicit: "**For research and non-commercial use.** Upstream terms apply."

**The valuable part of SilentWhisper is not its weights, it is its recipe and its named data sources.** The 3.5 card lists exactly which silent-speech corpora it trained on, which the earlier cards did not. That is a lead, not a licence.

### Other models, verified

| Model | Tag | Actual chain | Verdict |
|---|---|---|---|
| `harvadeeplabs/Visema-1` | Apache-2.0 | 250.4M, 767 tensors, unigram5000 vocab, 88x88 input. NOTICE says "training corpus launching with Visema-1.5", WER "not yet published". Card itself says "Public Beta … not for production or commercial deployment" | **Treat as unverified.** The Apache tag covers code. The released weights' training data is undisclosed. Do not plan around it |
| `reyazul/BanglaLRS-Base` | Apache-2.0 | Card: "Encoder **initialized from the English LRS3 VSR model** (`vsr_trlrs3_base.pth`)". Bengali, 100h, 57.0% WER | **No.** The Apache tag is contradicted by the LRS3 encoder init on the same card |
| `MahmoodAnaam/MSP-VSR` | Apache-2.0 | AV-HuBERT encoder + CTC. Base `avhubert_encoder_large_noise_pt_noise_ft_433h`, datasets `nguyenvulebinh/AVYT` and `AVCocktail` | **No.** AV-HuBERT is research-only; AVYT is CC BY-NC-SA 4.0 |
| `maxnowack/outloud-lipreading` | non-commercial | Card: "Non-commercial use only." auto_avsr encoder, German decoder trained on Wikimedia Commons CC BY and CC BY-SA | **No**, and it is the honest one. German decoder 77% WER |
| MultiVSR (Sindhu-Hegde) | code unstated | VTP feature extractor + transformer. mTEDx: ES 42.3%, FR 52.4%, IT 44.6% | **No**, see Part 2 |
| `tiiuae/visper` / ViSpeR | CC BY-NC 2.0 | 5,500h. FR 29.8%, ES 39.4%, AR 47.8%, ZH 51.3% | **No** |
| Yeo et al. (vsr-low) | CC BY-NC 4.0 | Whisper auto-labels over VoxCeleb2 + AVSpeech. ES 45.7%, FR 58.3%, IT 51.8%, PT 47.9% | **No** |
| FLARE Large (arXiv 2610.19559) | code MIT, weights CC BY-NC 4.0 | Face + lip dual stream | **No** |
| `krane5555/ghostwriter-flare`, `ferdinandl007/VibeKit-FLARE-Fast` | CC BY-NC 4.0 | FLARE derivatives | **No** |
| `meetween/SpeechLMM-v2.0-*` | CC BY-NC-SA 4.0 | Qwen-Omni based | **No** |
| `jh-y/dllm-vsr` | MIT (code) | AV-HuBERT and USR2 backbones, LRS3 | **No** |
| `aaahmet/silent-lip-reader-model` | MIT (rehost) | Card: "weights were trained on LRS3-derived data; treat as research use" | **No** |
| `eschmechel/auto-avsr-lrs3-vsr-int8-onnx` | other | Card: "quantized copy inherits those terms: do not use it commercially" | **No** |
| `nguyenvulebinh/auto_avsr_visual_trlrwlrs2lrs3vox2avsp_base` | unstated | The app's current English model. LRS3+LRS2+VoxCeleb2+AVSpeech | **No** — the one we ship today, research-only |

**The pattern, stated plainly: of every Apache-2.0 or MIT tagged lip-reading *recognizer* we checked, none has a clean weight chain.** Three of them (BanglaLRS, MSP-VSR, silent-lip-reader) contradict their own tag in their own card. This is the landscape's normal state, which is why the register requires reading the data provenance rather than the tag.

### The one permissive init lead: `enactic/japanese-avhubert-*`

This is the exception to the pattern above, and it deserves care because it is the first thing found that could replace "train from random weights".

| Check | Finding | Read from |
|---|---|---|
| Licence tag | `apache-2.0` on `cardData.license` and `license:apache-2.0` | HF API, 2026-12-28 |
| Code licence | ReazonSpeech repo is **Apache-2.0** | [github.com/reazon-research/ReazonSpeech](https://github.com/reazon-research/ReazonSpeech) LICENSE |
| Training data | ~2,250h of Japanese audio-visual data, from Japanese TV programs | model card, both base and large |
| Is it a warm start from Meta AV-HuBERT? | **No evidence of one.** The model family is published per iteration: `japanese-avhubert-base-iter1`, `-iter2`, `-iter3`, `-penultimate`, and the final `-base` / `-large`. AV-HuBERT pretraining is iterative (cluster, then mask-predict, repeatedly), and publishing an iter1 checkpoint only makes sense for a run that started from random weights. The cards cite the AV-HuBERT *method* papers, and cite no Meta checkpoint | HF API and model cards, 2026-12-28 |
| Is the data permissively licensed? | ReazonSpeech's ASR corpus is described as "free for commercial usage" and its toolkit released under Apache-2.0. The AV corpus is the same TV source | ReazonSpeech corpus paper (ANLP 2023), CC BY 4.0 |

**Why this is a lead and not a plan.** Three honest caveats, in descending order of severity:

1. **It is audio-visual.** AV-HuBERT fuses audio and video during pretraining, and the card's usage example feeds both `raw_audio` and `raw_video`. The lip-reading use case is video-only, and the AV-HuBERT paper handles the discrepancy with modality dropout during pretraining. Fine-tuning it video-only is the intended path, but the representation was shaped by audio it will not see at inference.
2. **It is Japanese.** Japanese phonology, moraic structure and TV-programme domain are a poor match for our target languages. Transfer has to be measured, not assumed. AV-HuBERT's own paper notes the masked-language-modelling objective is language-dependent and that mixing languages increases domain discrepancy, which cuts against the English-base plan's multilingual ambition.
3. **The licence chain of the AV corpus is inferred, not read.** The ASR corpus is documented as commercially free; the specific 2,250h AV subset's terms are not separately published. This is exactly the gap that sank Visema-1, and it is why this stays a candidate.

The two variants to note: `japanese-avhubert-large_noise_pt` is **CC BY-NC 4.0** and `avista-large-plus-v2` is **CC BY-NC 4.0**. Both are excluded. `enactic/avista-*` (the AVista fine-tuned family, `apache-2.0` except that one NC variant) is fine-tuned for transcription and alignment rather than pretraining, so it is a recognizer, and falls back under the pattern above.

**Recommended posture: register as `candidate`, and let spike S9 decide.** The cheap version of the test is "does a video-only fine-tune of this encoder beat our from-scratch English model on the same GRID recipe". If it does not, the permissive-init path is closed and we have spent one MPS session finding out.

### The most important legal finding: the teachers are clean

Both ASR teachers we already use, and the ones we could switch to, permit commercial use and place **no restriction on what you do with their transcript outputs**.

| Teacher | Licence | Read from | Restriction on outputs |
|---|---|---|---|
| `nvidia/parakeet-tdt-0.6b-v3` | CC BY 4.0 | Model card, "GOVERNING TERMS: Use of this model is governed by the CC-BY-4.0 license" | None stated. Attribution required |
| `openai/whisper-large-v3` and all `.en` variants | **MIT** at [github.com/openai/whisper/blob/main/LICENSE](https://github.com/openai/whisper/blob/main/LICENSE) (the HF model cards carry `license: apache-2.0` in their frontmatter, which is inconsistent with the repo; both are permissive) | Model card licence field and the repo LICENSE | None stated. Cautions against non-consensual recording, not against training on transcripts. There is no API-style "output may not be used to develop competing models" clause, because the open weights are not governed by the OpenAI API terms |
| `facebook/wav2vec2-base` | Apache-2.0, LibriSpeech CC BY 4.0 | Model card | None stated. Apache-2.0 places no restriction on distillation or on shipping a model trained on another model's frame-level representations |
| `Qwen/Qwen3-ASR-0.6B` / `-1.7B` | Apache-2.0 | HF tags, not gated | None. No output, distillation or competing-model clause |

This matters because it is the load-bearing assumption of the whole pipeline: **we auto-label video with a permissive ASR teacher and train on the transcripts.** Both the auto_avsr scaling result and Yeo et al. show that auto-labels work about as well as human labels for VSR, and auto_avsr found the choice of teacher barely mattered. So the teacher is not the bottleneck and never was.

The register already accepts Parakeet for pseudo-labels and wav2vec2-base as a frame-level teacher. Whisper large-v3 should be registered as a candidate teacher for the languages Parakeet handles poorly, with the throughput caveat already recorded in [data.md](../memory/data.md).

## Part 2 — Data: the actual bottleneck

### The MultiVSR finding, and why it is a trap rather than a gift

`sindhuhegde/multivsr` on Hugging Face is tagged **`license: mit`**, 12,000 hours, 13 languages, 1.6M clips over 123K YouTube videos, word-aligned transcripts. On the surface this is exactly what we need, and it contradicts the "no licence stated" row in [multilingual.md](../multilingual.md).

It does not hold up:

- The MIT tag is on the **dataset card**, and what the repository actually distributes is `multivsr.tar` (transcripts with word timings, face-track `.pckl`), five CSVs and `ytids.txt`. Total 43 GB, no video.
- The video is fetched separately: "In the filelists folder, `ytids.txt` contains the list of video ids … `python download.py`" pulls full-length videos from YouTube.
- Nothing in the card, the paper, or the download instructions says the source videos are Creative Commons. The sample rows are ordinary commercial YouTube channels. This is not a CC-filtered corpus like YouTube-Commons.

So the MIT licence covers the metadata the authors wrote. It cannot license video they do not own, and the download step is the same unofficial YouTube fetch we already do for YouTube-Commons, **without** the CC-BY provenance that makes our chain defensible.

**Verdict: `research-only` at best, and not even a useful research source for us, because the transcripts have no permissive video behind them.** What MultiVSR *is* good for: the model weights' reported mTEDx numbers are the benchmark we compare against, and the paper's central result (joint multilingual training beats per-language monolingual models) is directly relevant to the English-base plan.

**Recommendation: register MultiVSR as `research-only` with this reasoning, and correct the "no licence stated" row in multilingual.md to "card says MIT for the metadata; the video is unlicensed YouTube."** Do not fetch it.

### Silent-speech corpora: the missing domain

Silent mouthing has flatter lip kinematics than audible speech, and the models that read audible talking heads fail on it. SilentWhisper's published numbers make the point: its camera-only silent WER is 38.79% on personal clips and 46.17% on a held-out speaker, while its faint-whisper boosted WER is 4.22%.

The 3.5 card names its silent sources. We checked each one:

| Dataset | Rows | Licence | Note |
|---|---|---|---|
| `eschmechel/stormhacks-lipread-recordings` | 239 | **unstated** | Prompted sentences, mouth crops |
| `eschmechel/heard-lipread-pairs` | 12 | **unstated** | Opt-in user pairs from the heard app. 96x96 crops + confirmed text |
| `diddmstjr/confusable-100-lipreading` | <1K | CC BY-NC-SA 4.0 | Rejected: NC and SA |
| `Shofo/shofo-talking-head-en` | 1K–10K | other | Needs review |
| `MaximilianH/grid-lipread` | unstated rows | CC BY 4.0 | GRID lip crops, resized to 88x88. Accepted, controlled training only |

**There is no permissively licensed silent-speech corpus at any useful scale.** The two unstated ones total 251 rows. This is a gap we can fill ourselves, and it is arguably the highest-leverage data we could collect, because:

- It is the domain the app actually runs in.
- Nobody else has it under a permissive licence, so it would be a genuine contribution rather than a re-tread.
- The `heard-lipread-pairs` card shows the collection mechanism already works: opt-in, mouth-only crops, user-confirmed text. That is exactly the M4 flywheel the register calls "THE primary Track B data hope".

### Sources by what they can actually deliver

| Source | Licence | Realistic usable hours | Transcripts | Verdict |
|---|---|---|---|---|
| YouTube-Commons | CC BY 4.0, uploader-asserted | ~200h ceiling for English (measured in data.md) | Auto captions, need checking | Keep, but it cannot reach 400h alone |
| Internet Archive gov.* | Public domain (US federal) | Unmeasured, ~816 items found | `.asr.srt`, ASR-generated | Promote after the legal read |
| VOA language services | Public domain, VOA shots only | es ~1,030h, fr ~740h, pt ~710h before filtering | None, Parakeet pseudo-labels | **The largest accepted non-English source we have** |
| Casa Rosada | Site footer says CC BY 2.5 AR, but YouTube video coverage is unproven | ~204h, few distinct speakers | YouTube auto captions | **Written clarification required** |
| Palazzo Chigi | CC BY 3.0, including videos unless otherwise indicated; sampled YouTube uploads are CC-marked | Unmeasured | Auto captions expected | Accepted per item, excluding exceptions |
| EC Audiovisual Service | CC BY 4.0, EU-owned files only | Unmeasured | Not checked | Accepted per file, verify original audio and exclusions |
| Wikitongues | Mostly CC BY-NC 4.0; espnet mirror is CC BY-NC-SA 4.0 | ~54h across 466 languages | 283 of 862 with captions | **Rejected as a bulk source.** Per-file CC BY exists but needs per-file review |
| GRID, Lombard GRID, AMI, DeepLips | CC BY 4.0 | Small or difficult scale | Manual | Accepted; GRID is controlled training data |
| Consented self-recording | User-owned | Unbounded | Exact by construction | **The only route that removes every caveat at once** |

### Public-domain video by statute

Everything above rests on somebody asserting a licence. The second research pass found a category where nobody asserts anything, because the licence is statutory: **parliamentary and government video, where the video and a verbatim human transcript both exist.** This is a different risk profile from every other row in the table. The House floor is again in this class as a training-only candidate; the rest are candidates whose usable hours are still unmeasured.

| Source | Licence basis | Language | Scale | Transcripts | Verdict |
|---|---|---|---|---|---|
| **US House of Representatives floor** ([live.house.gov](https://live.house.gov/), Office of the Clerk) | **Public domain by 17 U.S.C. 105**, not uploader-asserted. Verified on the [GPO policies page](https://www.govinfo.gov/about/policies): "Copyright protection under this title is not available for any work of the United States Government". House Rule V clause 2(c) bars partisan campaign use, commercial-advertising use and commercially sponsored broadcast outside bona fide news or public-affairs programming; it does not name machine-learning training or trained weights | English | **~5,000-10,000h estimated**, 2017-present, one full-floor recording per session day | **Human verbatim** via GovInfo CREC, per-speaker `bioguideId` and party in MODS, split by agenda item | **Candidate, training-only measurement** |
| US House floor, caption side | same public-domain footage | English | same | HouseLive WebVTT, labelled "Text compiled from unreviewed Closed Captions", every speaker `UNIDENTIFIED SPEAKER` | Measurement aid only, never labels or a release artifact |
| [DVIDS](https://www.dvidshub.net/about/copyright) (US DoD visual information) | Generally uncopyrightable US Government visual information, with unmarked third-party exceptions. Commercial use is expressly authorised and narrowly defined as advertising, marketing, promotion, solicitation or fundraising | English + some Spanish | 1.8M+ assets total; video subset unenumerated, so **no verified hour figure**. Expect hundreds to thousands of interview/briefing hours | Timed SRT and WebVTT via `closed_caption_urls`, `has_captions=1` filter, but caption licence coverage is not explicit | **Candidate with named conditions**, per-asset screening and non-endorsement disclaimer required |
| Congreso de los Diputados (Spain) | Bespoke site-wide reuse notice: no alteration, no distortion, cite the source, state the last update date. **Not CC BY**. The no-alteration clause is ambiguous for internal preprocessing, and interpretation audio is expressly prohibited | Spanish | Thousands of hours of podium speech, per-intervention MP4 plus per-sitting HLS | Human, near-verbatim Diario de Sesiones per sitting; open-data records carry a direct MP4 URL and start/end clock times per intervention | **Written clarification required** |
| Alþingi (Iceland) | Recorded statutory basis is Art. 22 plus Art. 46(3), but the Art. 46(1) producer neighbouring right is unresolved and the consolidated statute page could not be re-fetched on 2026-12-29 | Icelandic | ~1,000-3,000h, mostly fixed-camera podium | Human verbatim per speech with exact ISO start/end times, via the official XML service | **Written clarification required** |
| Câmara dos Deputados (Brazil) | Item 29 says portal information is public domain and reproducible with attribution; the open-data FAQ confirms commercial use. Video access is separate: `vod.camara.leg.br` is robots-disallowed and the public path is YouTube | Portuguese | Several thousand hours estimated, no published total | Human, per-speech full text with start clock time via Open Data API v2 | Text/API accepted; **video written clarification or lawful access required** |
| Senado de España | CC BY 4.0 is scoped to the open-data subportal. Session video and audio sit outside that confirmed scope, and robots.txt sets a 60 second crawl delay while disallowing stream paths | Spanish | Unmeasured | Human Diario-style text per session | Open-data accepted; **video written clarification required** |

**Why this class still matters.** DVIDS, the House floor and several government or parliamentary sources offer video whose status does not depend on an uploader's claim, sometimes with human transcripts. Their value is source-specific: timed-caption coverage, talking-head yield, speaker diversity and redistribution or editing conditions all have to be measured per row. The House row has the largest English upside and the narrowest product fit. Its clip-level alignment is unproven, and its use-rights reading still has to be recorded honestly. None of these rows is accepted just because the statutory basis is strong.

**Two traps, recorded so nobody walks into them.** C-SPAN's floor feed is public domain, but C-SPAN's *general* policy is not: committee hearings are not public domain, downloading is forbidden, and segments return 403. House work must use `live.house.gov` and GovInfo, never the general C-SPAN archive. The other live trap is the UK's Parliament video licence effective 2026-04-01, which explicitly bans training AI on the footage. Licence terms in this class are moving and must be re-read, not cached.

**The arithmetic after the owner correction and the 2026-12-29 licence pass:** the scaling plan still needs roughly 400h of labeled English to leave the memorisation regime, and the measured YouTube-Commons ceiling is around 200h. The House floor could fill that gap if alignment and use-rights pass, but it is not counted as accepted scale. DVIDS is the next English statutory measurement because its commercial-use language is favorable, subject to per-asset screening and caption confirmation. For non-English yield, measure Palazzo Chigi, EU-owned EC Audiovisual files and exclusively VOA-produced material under their per-item filters. Casa Rosada no longer counts as accepted scale. The rest of the path is unchanged: keep YouTube supplementary, stand up consented silent recording, and use GRID as the controlled training bed.

## Part 3 — Adversarial review

Each of these is a position against the current plan. They are written to be argued with, not to be agreed with.

### A. "The whole Track B premise may be wrong"

If no permissive corpus exists and none can be collected at 400h, then a permissive model that reads lips is not achievable on this budget, and the three published checkpoints are the evidence. The counter is that the scaling numbers come from curated broadcast corpora and nobody has measured the floor for noisy auto-labelled web video with a modern recipe. **The spike that settles it: finish the GRID comparison and run the hour-ladder on the largest accepted source.** If 100h of accepted video with the fixed recipe still produces nothing, that is the finding, and it should be published as such rather than worked around.

### B. "The uploader-asserted CC BY chain is weaker than the register admits"

YouTube-Commons, PeerTube, and the Internet Archive permissive uploads all rest on the uploader's own claim. A Creative Commons mark on a YouTube video is not verified by anyone, and the archive's permissive-upload row already says "YouTube-rip reuploads under CC0 are common". If a substantial fraction of the training data is mislabelled, the shipped Apache-2.0 weights are not clean either, and the attribution CSV does not fix that. **This is the strongest argument for consented recording over harvesting, and it does not depend on any modelling result.**

*Updated after the House reclassification: this argument still has only a partial answer.* Public-domain-by-statute video does not depend on an uploader's claim. The House floor carries that basis and is now a training-only candidate, but it is not accepted scale until clip-level alignment and the use-rights reading are settled. DVIDS carries the same statutory strength with an explicit commercial-use statement, while its talking-head hours are unmeasured. What survives is narrower and sharper: **for the sources we already have, the uploader-assertion risk is real and unmeasured. Statutory candidates deserve measurement, consented recording remains the cleanest source, and adding unmeasured harvest volume is not a plan.**

### C. "Phonemes may not transfer the way the plan assumes"

The English-base plan bets that a phoneme output makes cross-language fine-tuning cheap. The evidence is thin: VALLR's 18.7% at 30h is unexplained (the paper does not say what the vision encoder started from), and the viseme literature cuts the other way — Howell and Cox found that merging phonemes into visemes *hurt*, because context modelling matters more than unit count. A phoneme inventory shared across English, Spanish, French, Italian and German also hides real differences: Spanish has no /v/ vs /b/ distinction, French has nasal vowels English lacks, and German has the ich/ach contrast. **The spike that settles it: `small-fixed-phones` against `small-fixed-chars` on GRID, which is already planned and never ran.**

### D. "A smaller model is a guess, not a finding"

The architecture study recommends shrinking from 239M to 10–40M on an analogy to Conformer ASR results, and explicitly says "we found no matching size study for lip reading". The one data point we have, `small-fixed-chars` at 33M reaching 43.3% on GRID training speakers, does not separate "smaller is better" from "the fixed recipe is better", because the run changed both at once. **The fix is already in the planned run matrix: `full-fixed-chars` isolates the recipe from the size. Run it before committing to the small model.**

### E. "The crop gap is a 6-point handicap with no known cause"

Training crops come from MediaPipe, the device uses Apple Vision, and the measured cost is 5.8 to 7.5 WER points on GRID. Three ablations (temporal, photometric, geometric) all came back dead. If the cause is residual distributed landmark noise, it may not be fixable by calibration at all, and every trained model carries that handicap into the app. **The cheapest decisive move is to generate training and evaluation crops through the same path, which converts an unexplained gap into a non-issue by construction.**

### F. "Silent-domain data matters more than another 100 hours of talking heads"

The app reads silently mouthed speech. Every accepted source is audible talking-head video. The published gap between audible and silent domains is large, and SilentWhisper's own numbers show it: same model, 4.22% faint-whisper versus 38.79% silent. Adding audible hours may improve a benchmark that does not measure the product. **The spike that settles it: score the app's current English model on silent clips versus audible clips from the same speaker, and put the delta in the ledger.** If the delta is large, the data plan should be re-pointed at silent recording before any more audible harvesting.

### G. "The House floor lead may still fail"

Public domain by statute is stronger than an uploader's claim, and House Rule V is narrower than the first closure assumed. That still does not make the source safe or useful. Three ways this could fail, and each needs a check before we build a training pipeline on it.

The first is scope. 17 U.S.C. 105 covers "work prepared by an officer or employee of the United States Government as part of the person's official duties". The House floor recording is made by the Clerk's recording studio, so the recording has a strong public-domain basis. That does not by itself settle every embedded speech or likeness right for the people on camera. Internal training use is a narrower use than redistribution, but the distinction has to be recorded rather than waved through.

The second is the transcript join. CREC is a document. The House floor video is a recording of proceedings, including things CREC does not contain: votes, procedural interruptions, and the noise of the chamber. If we align CREC text to video naively, we will fabricate speech that was never said, and we will train a lip reader on mismatched pairs. This is the most likely way the House lead produces a broken dataset.

The third is the domain. A rostrum speaker at a fixed camera, delivering prepared remarks about legislation, in a formal register, is a narrow slice of speech. Our target is dictation at a desk.

Owner direction after re-reading Rule V: the source may be measured and may later feed training if the alignment gate passes. It may not be redistributed, used as public examples or evaluation assets, or used in political or advertising contexts. S10 measured part of the question: four session-days, caption offsets, face yield and CREC residual error. The clip-level alignment gate remains unpassed and is the next House task.

### H. "A permissive init would let us skip the data problem, which is exactly why we should distrust it"

`enactic/japanese-avhubert-*` is the one artefact in this document that would let us skip the hard part. That is a reason for suspicion, not enthusiasm.

The argument: AV-HuBERT's own paper reports that pretraining cuts LRS3 WER from 62.3% (LARGE, from scratch) to 28.6% (LARGE, pretrained). If a permissive encoder reproduces even part of that on our data, the 400-hour target could become a 40-hour target, and the entire Track B data problem shrinks to something we can finish. That is a large prize, and large prizes attract motivated reading of the evidence.

The counter: the pretrained model is Japanese, audio-visual, and its corpus licence is inferred rather than read. The reported 62.3% to 28.6% improvement is on LRS3, an English lip-reading benchmark, against a model trained on LRS3-family data; it does not transfer automatically to a different language, a different domain, and a different licence regime. The AV-HuBERT paper itself notes the masked-prediction objective is language-dependent and that mixing languages increases domain discrepancy.

**The spike that settles it: S9 below, and it is cheap.** One video-only fine-tune on the GRID recipe against our from-scratch baseline. If the permissive init does not beat from-scratch on the one benchmark where we can measure learning at all, the question is closed, and we have learned it for the price of one MPS session rather than a data campaign.

## Part 4 — Observability: what we can and cannot see

The eval layer is strong. The layers before it are not.

### What exists and works

| Layer | Instrumentation | State |
|---|---|---|
| Scoring | `eval/run.py` → `eval/results.jsonl`, append-only, model_hash + dataset_hash + normalization + verdict | Solid. 19 rows |
| Gating | Four suite kinds, loader refuses a non-accepted `shipping-gate` | Enforced in code |
| Parity | `wer_delta`, `argmax_agreement`, `compare_window_latency_ms` per window length | Wired with thresholds |
| Mining | `fetch_report.jsonl`, `prefilter_report.jsonl`, per-video rows, `--resume` | Present |
| Cleaning | `verdicts.jsonl` with `mismatch`, `core_mismatch`, `asr_words`, reasons | Present |
| Packaging | `dataset_manifest.py` refusals are listed, never dropped silently; splits computed not read | Present |
| Training | Lightning `metrics.csv`, `train_log.jsonl`, MPS memory, throughput | Present |
| Provenance | Register with status per source, licence text URL and retrieval date | Present |

### The gaps, in order of what they block

1. **The shipping gate is empty.** `shipping-permissive-v1` reports `eligible_clips: 0`, `eligible_speakers: 0`, `status: insufficient-data`. Forty-two clips were held back for not being in the held-out split and five because the reference is not a manual caption. **The one suite that can gate a release has never run.** Everything else is informational. This is the single most important observability fact in the project.

2. **The manual-reference requirement and the data supply contradict each other.** The gate requires manual captions; almost everything we harvest is automatic captions or Parakeet pseudo-labels, both of which are excluded by design. So the gate may stay empty no matter how much we harvest. That is a correct conservative choice, but it means **we currently have no way to measure whether a permissive model is good enough to ship**, and no plan has produced the manual references that would change it.

3. **No teacher-quality metric.** The training signal is the ASR teacher's output. We record per-clip mismatch but never the teacher's own error rate on our domain, and one sample found 10.6% of auto-caption clips should have been rejected. A `label_quality` metric on a hand-checked sample would bound how much of the model's error is the teacher's.

4. **No yield accounting per source.** `data_yield` (accepted hours per wall hour, per source) is the number every schedule depends on. It exists as one estimate for YouTube-Commons and nothing for VOA, Casa Rosada, Palazzo Chigi or the archive.

5. **No speaker-diversity metric.** Several test sets are dominated by one speaker. The Italian checkpoint's 37 clips come from a single speaker, which the card honestly flags. A `speaker_diversity` field (distinct speakers, top-speaker share) belongs in every manifest.

6. **No silent-versus-audible split in any suite.** The product reads silent speech and no suite measures it.

7. **No phoneme error rate.** The English-base plan outputs phonemes. WER cannot compare a phoneme model to a word-piece model, so the planned comparison is currently unmeasurable.

8. **No hallucination-on-silence metric.** A model that outputs nothing scores 100% WER; a model that invents text on a silent clip is a different and more dangerous failure. SilentWhisper tracks this explicitly (0/11 silence hallucinations) and we do not.

## Part 5 — Spikes

Each spike has a question, a cost, a metric, and a gate. None of them writes a score by hand. Spike IDs are stable, so the execution order is not numeric. P1, P2 and P3 were measured on 2026-12-29. S10's technical clip-alignment measurement is also done, subject to the legal acceptance boundary recorded there. The remaining order is **S1, S9, S2, S8, S5, S4, S6, S7, S3**.

### P1: Steady-state GRID training baseline (performance; unblocks every training spike)

- **Question:** what do throughput, memory and step time actually look like for the current GRID recipe once warmup is excluded?
- **Cost:** short MPS runs on the existing prepared GRID tree. No new data.
- **Metric:** steady-state frames/s, seconds/step as per-step deltas, peak memory, batch shape, dtype, device and repeat count.
- **Method:** warm up until MPS shape compilation is out of the measurement, alternate run order, repeat enough times to expose thermal drift, and never use a cumulative average as the steady-state number.
- **Gate:** the artifact is precise enough that a later 2% optimizer or memory change is visible above run-to-run noise.
- **Tracking:** GitHub issue #15.
- **Status:** measured on 2026-12-29. The sustained late-window baseline is about 3.1 s/step, or 191 frames/s, on the fixed small GRID shape. Whole-step noise on the fanless MPS machine is still too high for a 2% end-to-end claim, so optimizer and memory mechanisms have to be measured directly. The artifact is `docs/research/artifacts/2026-12-29-grid-lowlabel-perf.json`.

### P2: Fused AdamW on the comilla Conformer (performance)

- **Question:** does `torch.optim.AdamW(fused=True)` reduce optimizer or end-to-end step time on our model, or is the tiny-tts result architecture-specific?
- **Cost:** controlled variants of the P1 baseline. No quality run.
- **Metric:** optimizer time where measurable, steady-state step time, peak memory, loss at matched steps and finite-gradient count.
- **Gate:** adopt only if it is faster on the measured shape without a quality or stability regression. The direct construction sites are `ops/vsr_train/lowlabel.py` and `ops/vsr_train/ssl_raven.py`; production trainers need the clone patch through `ops/vsr_train/driver.py`.
- **Tracking:** GitHub issue #15.
- **Status:** measured and adopted on 2026-12-29 as an optimizer-cost improvement. Fused AdamW is 1.494x faster on the lowlabel parameter set and 1.288x faster on the ssl-raven parameter set. The small-model whole-step gain is below measurement noise, so no end-to-end speedup is claimed. Fused is now the default in both direct sites and the driver clone patch, with opt-outs recorded in `docs/memory/training.md`. The artifact is `docs/research/artifacts/2026-12-29-adamw-perf.json`.

### P3: Per-submodule activation checkpointing (performance and memory)

- **Question:** does per-submodule checkpointing reduce peak memory enough to buy a larger batch or longer clip on MPS, and what throughput does it cost?
- **Cost:** engineering plus controlled variants of the P1 baseline.
- **Metric:** peak memory, steady-state throughput, gradient parity against the uncheckpointed run, and maximum feasible batch or clip length.
- **Gate:** adopt only if peak memory falls materially at per-submodule granularity. Whole-region wrapping is expected to be a no-op and does not count. RNG-sensitive operations must stay outside the checkpointed region or use a preserved RNG state.
- **Tracking:** GitHub issue #15.
- **Status:** measured on 2026-12-29 and shipped as an opt-in flag. Thirty-three per-submodule regions cut forward live memory by 73.0% and peak driver memory by 19.9%, at about 1.14x step cost. Gradient parity is inside the plain-repeat MPS noise floor. Maximum feasible batch or clip length remains unmeasured. The artifact is `docs/research/artifacts/2026-12-29-grid-lowlabel-perf.json`.

### S1: Finish the GRID comparison (unblocks S3, S4, S5)

- **Question:** does the fixed recipe, the model size, or the phoneme output actually change whether the model learns from lips?
- **Runs left:** `full-fixed-chars`, `small-fixed-phones`, `small-fixed-phones-teacher`. `small-fixed-chars` is done (43.3% / 60.1%), `full-current-chars` was stopped at epoch 14. Every run now uses the modality manifests produced by `ops/vsr_train/grid_modality.py`: `video` for recognizer training, `audio` for the baseline and teacher-control arms, and `audiovisual` only for research measurements.
- **Cost:** MPS hours under the `mps:gpu` lease. No new data.
- **Metric:** WER on training and unseen GRID speakers, through `eval/run.py`.
- **Gate:** a run must beat the 80% guessing floor on unseen speakers to count as learning. `full-fixed-chars` isolates recipe from size; `small-fixed-phones` isolates output units.
- **Kill criterion:** if the schedule is too short to separate the runs, extend the epochs rather than draw a conclusion, as training.md already warns.

### S9: Does a permissive pretrained init beat from-scratch? (unblocks the whole permissive path)

- **Question:** does `enactic/japanese-avhubert-base` used as a video-only encoder init beat our from-scratch encoder on the same recipe and the same data?
- **Why it is cheap:** it is one training run on the GRID tree that already exists, scored through `eval/run.py` on the same suite. No new data, no new licence work.
- **Metric:** WER on training and unseen GRID speakers, exactly as S1 reports it, so the two are comparable.
- **Gate:** the init must beat `small-fixed-chars` (43.3% train, 60.1% unseen) on the unseen-speaker number, on the same recipe, to count. If it does not, the permissive-init path is closed and we publish that finding.
- **Caveat to record with the result:** the encoder is Japanese and audio-visual, so a negative result is evidence about *this* init on *this* task, not proof that no permissive init can work.
- **Blocker:** the AV-HuBERT encoder is a different architecture from our auto_avsr Conformer. It needs an adapter or a second export path, which is why this is a candidate and not a plan. Check the shape mismatch before committing MPS time.

- **Status (2026-12-30):** the blocker is resolved for the video frontend. All 120 parameters of auto_avsr's `Conv3dResNet` match `feature_extractor_video.resnet.*` in `enactic/japanese-avhubert-base` @ `79a71ee7` by name and shape, and with `relu_type="prelu"` the 137 tensors load strictly. Input normalisation is identical (0.421, 0.165). No adapter is needed. Only the frontend transfers (11.2M of 32.8M parameters in the small model); their Transformer has no counterpart in our Conformer. `lowlabel.py --frontend-activation prelu --init-frontend model.safetensors` runs it. Two arms are queued: a PReLU from-scratch control and the PReLU init, so the activation change is not credited to the weights. The S9 gate compares the init with the `small-fixed-chars` unseen number, and the control is what says why it moved.
- **Caveats for the result:** their mouth crop uses different face landmarks from ours. The `fixed` recipe replaces BatchNorm with per-frame GroupNorm, so the pretrained scale and offset carry over but the running statistics do not. A weak result can come from either.

### S2: Build the English held-out set and score the app's model on it (unblocks the target)

- **Question:** what is the actual number a permissive English model has to beat?
- **Why first:** english-base.md says the target "should be measured on our own English held-out set", and that set does not exist. Without it the "within 17 points, then within 5" gates are not measurable.
- **Cost:** data assembly plus one harness run. The app model is research-only, so this is a `research-reference` suite, informational only.
- **Metric:** WER on the new English held-out set, plus the silent-versus-audible split from adversarial point F.
- **Gate:** none. This produces the yardstick every later gate is defined against.

### S8: Register the missing teachers and metrics (unblocks S1-S7 measurement)

- **Question:** can the harness express what the plan needs to measure?
- **Work:** add `per`, `label_quality`, `data_yield`, `speaker_diversity`, `silence_hallucination_rate` to the harness behind the existing versioning rules; register Whisper large-v3 as a candidate teacher; correct the MultiVSR row.
- **Cost:** engineering only.
- **Gate:** each new metric gets a fixture run proving it computes a number, never a quality claim, matching the existing fixture discipline.

### S5: Crop-path unification (unblocks a known 6-point handicap)

- **Question:** does generating training and eval crops through one path remove the MediaPipe-versus-Vision gap?
- **Cost:** engineering, no training.
- **Metric:** `crop_agreement`, and WER on `vsr-eval-grid` versus `vsr-eval-grid-mediapipe` after unification.
- **Gate:** the gap should fall below the noise floor of the existing parity runs. If it does not, the cause is in the landmarks themselves and the handicap gets recorded instead of chased.

### S4: Silent-speech recording pilot (unblocks the product)

- **Question:** can we collect consented silent-mouthing data at a rate that matters, and does training on it move silent WER?
- **Design:** opt-in, mouth-only crops at 25fps, user-confirmed text, exactly the `heard-lipread-pairs` shape. Both audible and silent takes of the same prompts so the domain gap is measurable on one speaker.
- **Cost:** recording tooling plus participant time. No GPU.
- **Metric:** clips per participant-hour, silent WER on held-out speakers, and the silent/audible delta.
- **Gate:** consent and licence clarity are a precondition, not a metric. A clip without a signed CC0 or CC BY grant does not enter the manifest.
- **Why it ranks this high:** it is the only spike that produces data nobody else has, in the domain the product runs in, with no uploader-assertion caveat.

### S6: Teacher-quality audit (unblocks trust in the labels)

- **Question:** how wrong is the ASR teacher on our actual clips?
- **Cost:** hand-checking a stratified sample, no GPU.
- **Metric:** `label_quality` — teacher WER against hand-checked references, per language and per caption kind.
- **Gate:** if teacher error exceeds the clip-acceptance threshold, the acceptance rule needs changing before more data is collected.
- **Note:** this also produces the manual references the shipping gate needs, which makes it the cheapest way to attack gap 1 and gap 2 at once.

### S7 — Fill the shipping gate (unblocks releasing anything)

- **Question:** can `shipping-permissive-v1` reach 50 clips from 10 speakers with manual references?
- **Cost:** follows from S4 and S6.
- **Gate:** the suite's own floors. Until it runs, no permissive model can be called shippable, and that should be said plainly in any release note.

### S3: Measure government and parliamentary source yield (unblocks the data plan)

- **Question:** how many usable hours do the accepted government sources and the statutory parliamentary candidates actually deliver after face, speaking-face, transcript-alignment and language filtering?
- **Cost:** measure DVIDS first for English because its commercial-use language is favorable, then measure Palazzo Chigi, EU-owned EC Audiovisual files and exclusively VOA-produced material under their per-item filters. Casa Rosada, Congreso video, Senado video, Alþingi video and Câmara video need written clarification or a lawful access path before harvest. Câmara text/API and Senado open-data transcripts may be used for metadata and alignment research with attribution.
- **Metric:** `data_yield`: accepted hours per source video-hour, distinct speakers, top-speaker share, transcript-pairing error, and the specific licence or access blocker when a source cannot proceed.
- **Gate:** a source is worth scaling only if its measured yield beats the YouTube-Commons rate and its transcript timing is tight enough to pair speech with lips at clip granularity. A source with unresolved access or licence terms is marked blocked or clarification-needed, never silently accepted.
- **Register:** Casa Rosada is no longer accepted and needs written clarification. DVIDS was measured on 2026-12-30 as a promising conditional candidate: raw candidate caption-face yield 0.0654 across all sampled source hours, 0.434 within captioned candidate source hours, rough strict-pass catalog extrapolation near 1,475 hours, caption licence unresolved, and long-briefing speaker concentration. Congreso, Alþingi, Câmara video and Senado video need written clarification or explicit blockers. Palazzo Chigi, EC Audiovisual and VOA are accepted only under their per-item or per-file conditions. UK Parliament, Stortinget and the other explicit AI-training or non-commercial rejections stay rejected.
- **Tracking:** GitHub issue #10.

### S10: Measure House floor training-only yield and alignment

Reopened by owner direction after re-reading House Rule V. This spike measures whether the source can become internal training input. It does not create a dataset-release artifact.

- **Question:** how much usable, alignable, visibly speaking speech does one House session-day actually yield, and can CREC text be aligned to it correctly at clip granularity?
- **Cost:** finish the bounded measurement already started, then extend only if the clip-level gate passes. No GPU.
- **Use boundary:** measurement and possible internal training only. Do not redistribute source video, audio, frames, crops, aligned clips or reconstruction manifests. Do not use the coverage in a partisan campaign, commercial advertisement or commercially sponsored broadcast. Do not use House clips as public examples or evaluation assets. The Clerk clarification draft asks whether machine-learning training and downstream weight distribution fit Rule V.
- **Metrics:** `data_yield` (accepted hours per session-day), `label_quality` on the hand-aligned sample (CREC-to-video alignment error), `speaker_diversity`, and the fraction of frames with one usable face.
- **Gate:** this spike has to answer adversarial point G before any training use. Specifically: if the hand-aligned CREC span error is large enough to mispair speech and video, the source is rejected regardless of its hour count, because a lip reader trained on mismatched pairs is worse than one trained on nothing.
- **Register:** the House floor row is a training-only candidate. DVIDS, Congreso, Alþingi, Câmara and Senado remain separate candidates and are not decided by this spike.
- **Trap to avoid:** use `live.house.gov` and GovInfo CREC. C-SPAN's general policy is not public domain, forbids downloading, and returns 403 on segments.

### S10 results (measured 2026-12-28 and 2026-12-29)

The spike was implemented in `tools/vsr_data/house_fetch.py`, `house_align.py`,
`house_spike.py` and `ops/s10_house_spike.sh`, with 27 unit tests in
`Tests/test_house_floor.py`. Four session-days were measured end to end.

| Day | Window | Caption offset (s) | Drift (s) | CREC resid med (s) | CREC resid p90 (s) | One-face fraction | Median face px | Session h | Speakers |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026-11-12 | w03600 | 462.0 | 1.87 | 2.22 | 6.63 | 0.618 | 75.5 | 5.10 | 45 |
| 2026-11-19 | w03600 | 325.4 | 0.69 | 2.01 | 6.72 | 0.650 | 54.9 | 4.47 | 37 |
| 2026-12-02 | w03600 | 263.9 | 0.63 | 2.33 | 18.36 | 0.686 | 52.2 | 7.36 | 62 |
| 2026-12-03 | w05195 | 532.9 | 3.09 | 2.50 | 8.64 | 0.409 | 52.6 | 3.53 | 27 |

**Findings that change the earlier assessment:**

1. **The "House floor has a 4.7% frontal yield and is unusable" conclusion was a measurement bug, not a property of the source.** MediaPipe's FaceLandmarker returns zero faces on a 640x360 House floor frame at any upscale factor, but finds the speaker immediately when the frame is tiled. The spike now tiles the frame and dedups hits. One-face yield measured this way is 41–69%, not 4.7%.

2. **The crop pipeline has no frontal-pose filter.** `crop_video.py` accepts a clip when one face is found in ≥90% of its frames and the mouth is in frame. The spike's original "frontal" criterion (`centre_offset < 0.22`) was invented and contradicted the shipping pipeline. The accepted yield is therefore the one-face fraction; the frontal figure is reported but is not the gate.

3. **The camera is tight on the rostrum.** Frame inspection shows the speaker fills the frame, not a wide chamber shot. The earlier "wide shot, Members reading from papers" description was of a different window. There is no alternative camera angle: `east` and `central` are CDN regions serving identical HLS variants.

4. **Caption offsets are real and day-specific.** The measured caption-to-video offset is 264–533 s depending on the day, and it does NOT match the VTT `NOTE CAPTIONS TIME OFFSET`. The spike measures it from ASR word matches and never trusts the NOTE. The 2026-12-01 figure of 18,262 s that appeared in an earlier summary was a stale artifact of a mixed directory layout; the canonical value is 262.5 s.

5. **CREC mapping is monotone after filtering.** A longest-increasing-subsequence filter drops anchors that land on repeated phrases. After filtering, the residual median is ~2 s and p90 is 6.6–18.4 s. The reading rate is ~2.5 words/s.

6. **A window can be entirely silent procedure.** 2026-12-03's original window at 3600 s was a vote overlay with no speech and silent audio. The driver now picks the densest captioned 5-minute stretch instead of one-third into the session, and windows with no captioned speech are reported as unusable rather than as zero measurements.

**Clip-level gate result, measured 2026-12-29:** the technical gate passes conditionally. `tools/vsr_data/house_clip_gate.py` cut 94 candidate spans from the four measured windows and accepted 60 of them, covering 764.6 of 1,197.5 sampled seconds (63.8%). Accepted spans had median caption-to-CREC coverage 0.944, median caption-to-ASR coverage 0.947 and median direct CREC-to-ASR coverage 0.883. After removing each window's systematic live-caption display lag, accepted interior spans had midpoint residual median 0.132 seconds, p90 0.383 seconds and maximum 0.489 seconds. Manual review of accepted and rejected rows plus frame montages found correct speech-video pairing in the accepted rows. Raw caption timestamps are still not a safe cutter: even on accepted spans their boundary error reached 1.761 seconds. Naive CREC interpolation also remains rejected because unspoken insertions and repeated procedural text can mispair by minutes. The passing recipe is therefore narrow: measured day-specific caption offset, triangular caption/CREC/ASR verification, compactness and coverage filters, and word-level aligned cutting. The full result is [2026-12-29-house-clip-alignment](2026-12-29-house-clip-alignment.md) with artifact `docs/research/artifacts/2026-12-29-house-clip-gate.json`. This technical pass does not accept the source: written clarification or an explicit owner risk decision is still required before any training use.

## Part 6 — What we are explicitly not doing

- **Not fine-tuning or distilling from any published VSR checkpoint.** Every one we verified is research-only, including the Apache-tagged ones. The auto_avsr checkpoint stays a yardstick, never a teacher or an init.
- **Not fetching MultiVSR.** The MIT tag covers metadata; the video is unlicensed YouTube.
- **Not adopting the RAVEn or BRAVEn encoder.** Same pretraining requirement, no usable weights, and it would cost a second export path.
- **Not pursuing SSL pretraining further until the data exists.** Stage 1 passed its health gate and showed no measurable gain. The scaling plan's own numbers say the payoff needs hundreds of unlabeled hours we do not have.
- **Not relaxing the shipping gate's manual-reference rule to make it run.** An empty gate is a finding, not an inconvenience.
- **Not treating Visema-1 as a permissive init.** Its weights' training data is undisclosed and its own card says not for commercial deployment. Revisit if Visema-1.5 publishes the corpus and it turns out clean.
- **Not using the NC variants in the `enactic` family.** `japanese-avhubert-large_noise_pt` and `avista-large-plus-v2` are CC BY-NC 4.0 and are excluded even though their siblings are Apache-2.0.
- **Not redistributing House floor media or using it as public examples.** The owner reclassified the source as a training-only candidate on 2026-12-28. Measurement can finish, but no House video, audio, crop, aligned clip or reconstruction manifest is released, and training waits on the clip-level alignment gate.
- **Not releasing a dataset.** The owner closed the ZONOS3-style partition and reconstruction-package goal on 2026-12-28. Docs and the paper list datasets used, with attribution and provenance, but no media corpus or reconstruction package is shipped.
- **Not assuming a permissive corpus licence covers the faces in it.** Public domain in the recording is not public domain in the likeness or the speech of the people on camera. That distinction is recorded per source in the register, not waved through.

## Verification log

Every external claim above was checked on 2026-12-28 against the page named. arXiv identifiers cited in the Gemini conversation were resolved individually and all exist: 2602.19316 (USR 2.0), 2503.21408 (VALLR), 2606.00751 (Head-Pose-Aware VSR with FiLM), 2606.07259 (Assessing True Generalisability of AVSR), 2603.07263 (Seeing the Context), 2601.18177 (Lip-Siri), 2606.07435 (The Lipreading Gap), 2611.33117 (Read My Lips), 2406.12233 (SyncVSR), 2309.08535 (Yeo et al.), 2610.19559 (FLARE), 2605.28456 (DLLM-VSR).

One correction to that conversation worth recording: it describes the English auto_avsr checkpoint as Apache-2.0. The code is Apache-2.0; the weights are not, and this repository's register already classifies them research-only. The distinction is the whole problem.

Second research pass, 2026-12-28. The permissive-corpora sweep checked these directly rather than trusting the sources it was given: the HouseLive session-days endpoint `https://liveproxy-azapp-prod-eastus2-003.azurewebsites.net/sessiondays/2026` returns HTTP 200 with real session-day records; `live.house.gov` returns HTTP 200; the GPO policies page carries the 17 U.S.C. 105 text; the DVIDS copyright page carries "Commercial Use Authorized" and the public-domain statement; the ReazonSpeech repository is Apache-2.0 and its `pkg/avsr` package ships the AV-HuBERT models; every `enactic/*` model's `cardData.license` and `license:` tag was read from the HF API, which is how the two CC BY-NC 4.0 variants in that family were found.

Two licence traps worth naming. C-SPAN's floor feed is public domain but C-SPAN's general policy is not, forbids downloading and returns 403 on segments, so the source must be `live.house.gov`. And the UK Parliament's video licence effective 2026-04-01 explicitly bans using the footage to train AI, which is the reason this class of licence has to be re-read per source rather than cached once.

Rejected in this pass, all verified from the primary page: UK Parliament, Oireachtas, Stortinget (explicit "not for training AI" clause), Bundestag, Tweede Kamer, Folketinget, Riksdagen, Parliament of India, Canada, Australia, C-SPAN outside the floor feeds, NPTEL (CC BY-NC-SA on the live FAQ) and Prelinger (not blanket public domain). EuroSpeech and WorldSpeech are audio-only and CC BY-NC 4.0 at the dataset level, so they are no shortcut to the underlying video. `Soul-AILab/VividHead` is tagged CC BY 4.0 but its own card says non-commercial and that the samples are scraped web video. `FreedomIntelligence/TalkVid` is CC BY-NC 4.0 and needs a signed agreement. None of the silent-mouthing corpora changed status: StormHacks and Heard still carry no licence at all, and Confusable-100 is CC BY-NC-SA 4.0 at 3.4 minutes.
