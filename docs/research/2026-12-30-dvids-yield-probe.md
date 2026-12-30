# DVIDS yield and transcript probe

2026-12-30. Machine-readable aggregate: [2026-12-30-dvids-yield-probe.json](artifacts/2026-12-30-dvids-yield-probe.json). Implementation: `tools/vsr_data/dvids_probe.py`, with fixtures in `Tests/test_dvids_probe.py`. These are data-screening measurements, not recognition quality claims, and no eval score record was written.

## Question

Issue #10 asks whether DVIDS can supply useful English lip-reading training video under its licence conditions. The measurement needed four answers: how much source video survives the rights and caption filters, how much of it shows one speaking face, whether the speaker distribution is broad enough to matter, and whether `closed_caption_urls` supply timed text that can be paired safely with the audio and video.

## Method

The probe sampled 120 video page URLs uniformly at random from the public DVIDS video sitemaps, which contained 642,633 video URLs at collection time. It parsed only public asset pages and player caption endpoints. It did not use the robots-blocked `/download` paths, did not use an API key, did not store video, audio or frames, and deleted transient validation audio after transcription.

The mechanical rights screen is deliberately conservative but is not legal clearance. Assets with explicit third-party or non-US producer markers were rejected. Ordinary `Video by` credits with a unit and no explicit third-party marker were marked `candidate`. `Courtesy` credits, missing credits and unusual credit forms were marked `review`, because DVIDS uses courtesy credit both for military-unit material and for material whose provenance needs checking.

Caption cues were grouped into roughly 6 to 14 second speech windows with the same windowing logic as the YouTube fetcher. For face yield, the probe range-seeked the public MP4 and measured up to 10 caption-time frames per asset with MediaPipe. `one_face_fraction` means exactly one detected face in those sparse frames. It does not prove that the face is the speaker, and it is not a mouth-crop quality metric.

For transcript validation, the probe checked one caption window in every captioned candidate or review asset, 56 assets in total. It extracted only mono 16 kHz audio for that window, transcribed it locally with Parakeet TDT 0.6b v3 through `transcribe-cli`, and scored the caption against the ASR output with the existing `asr_validate.py` thresholds. The ASR output was a validation signal only and was not written as a training label. This is an asset-level census of the captioned candidate and review sample, but only one window per asset, so weighting a verdict by the asset's full measured accepted hours is an extrapolation.

## Rights and caption coverage

The 120 sampled assets represented 13.81 source hours. The first-pass screen produced 73 candidate assets, 43 review assets and 4 rejects. The rejects were external-producer cases, including NATOchannel material. Much of the review bucket was `Courtesy Video`; inspection of the metadata pattern says this often means another military unit, NASA or a government office, but that pattern is evidence for review rather than clearance.

Only 60 of 120 assets had caption tracks. Just one captioned asset lacked the DVIDS warning that the closed caption had not been reviewed. Caption licence coverage remains unresolved: the copyright page covers DVIDS visual information, but it does not say explicitly whether player-generated or reviewed caption text rides with the asset. That unresolved status blocks use of DVIDS captions as training text until clarified. It does not by itself block a route that uses locally generated ASR pseudo-labels for otherwise cleared public-domain video, but that route is a different transcript recipe and needs its own quality measurement.

Captioned assets had median caption coverage of 0.855 and median window coverage of 0.857. The median cue duration was 2.167 seconds. The median difference between asset duration and final caption end was 2.55 seconds, which mostly reflects credits, tail silence or uncaptioned endings. It is not an alignment measurement.

## Face and source-hour yield

`accepted` in this section means only that an asset passed the mechanical candidate screen, had caption windows, and had exactly-one-face sparse frame measurements applied to those windows. It does not mean legal acceptance or transcript validation.

| Measure | Candidate only | Candidate plus review |
|---|---:|---:|
| Accepted hours in sample before ASR validation | 0.904 | 3.303 |
| Fraction of all sampled source hours | 0.0654 | 0.239 |
| Accepted minutes per sampled source hour | 3.93 | 14.35 |
| Yield within captioned candidate or candidate/review source hours | 0.434 | 0.344 |
| Minutes per captioned source hour | 26.0 | 20.6 |

The all-catalog ratio is low mainly because half the sampled assets have no captions and because long review-status briefings dominate the sampled source hours. The caption-filtered ratio is the better operational number for a harvester that can filter on caption presence and the mechanical rights screen before downloading media.

Speaking-face yield was 0.533 on measured candidate caption windows and 0.398 across all measured candidate or review windows. The difference reflects the category mix: B-Roll has no captions in this sample, while interviews, greetings, public-service announcements and video productions often have close talking-head shots.

Asset-resampling bootstrap intervals are wide because a small number of long briefings dominates hours. For the raw candidate yield fraction, the 2.5 and 97.5 percentile bootstrap endpoints were 0.016 and 0.163. For candidate plus review they were 0.108 and 0.405. These intervals capture only which assets happened to enter the 120-asset sample. They do not capture face-frame sampling, caption correctness, licence review outcomes or catalog drift.

## Category mix and concentration

| Category | Assets | Source hours | Captioned assets | Candidate accepted hours | Review accepted hours | Candidate yield in category | Face yield on measured windows |
|---|---:|---:|---:|---:|---:|---:|---:|
| Briefings | 10 | 8.034 | 9 | 0.513 | 2.049 | 0.064 | 0.366 |
| B-Roll | 37 | 3.071 | 0 | 0.000 | 0.000 | 0.000 |  |
| Package | 20 | 0.704 | 16 | 0.210 | 0.000 | 0.298 | 0.489 |
| Newscasts | 11 | 0.679 | 9 | 0.020 | 0.236 | 0.030 | 0.492 |
| Series | 3 | 0.566 | 2 | 0.008 | 0.000 | 0.014 | 0.425 |
| Interviews | 6 | 0.392 | 3 | 0.035 | 0.086 | 0.089 | 0.971 |
| Video Productions | 8 | 0.203 | 8 | 0.097 | 0.000 | 0.481 | 0.638 |
| Greetings | 23 | 0.122 | 11 | 0.009 | 0.029 | 0.070 | 0.897 |
| PSA | 2 | 0.042 | 2 | 0.013 | 0.000 | 0.303 | 0.875 |

Hours are highly concentrated. The longest asset supplied 12.6% of sampled source hours, and the top ten supplied 67.6%. Thirty-five candidate assets had some accepted caption-face time, but one Wright-Patterson town-hall-style briefing supplied 56.7% of candidate accepted hours and the top five supplied 79.1%. This is why the catalog extrapolation is uncertain and why a production harvest needs per-asset and per-speaker caps instead of accepting long briefings wholesale.

Anonymous visual shape clustering found 46 approximate speaker clusters in the measured sample, with the largest cluster carrying 0.302 of the probe's accepted-hour weight. This is not identification and is only approximate. The more robust conclusion is mixed: the sample contains many visually distinct people at asset level, but accepted hours are concentrated in a small number of long assets and therefore probably a small number of speakers.

## Caption timing and text validation

Across the 56 checked caption windows, ASR verdicts were 26 pass, 17 flag and 13 reject. Median core mismatch was 0.133, median full mismatch was 0.149 and median token F1 was 0.875. The p90 core mismatch was 0.533, so the tail is bad even though the median is usable.

The flag breakdown matters. Six flags were boundary cases, nine were partial text mismatches and two contained caption annotations. In accepted-hour weighting, candidate assets had 0.275 hours passing outright, 0.521 hours flagged only as boundary cases, 0.045 hours flagged for partial mismatch, 0.010 hours flagged for annotations and 0.052 hours rejected. Thus 30.5% of raw candidate accepted hours pass the current strict policy immediately, while 88.2% are pass plus repairable boundary rows. That repair is a hypothesis, not a result: the windows must be recut or realigned and then validated again before training.

Reject rows were not subtle timing errors. Eleven were text mismatches and two had no detected speech. Newscasts accounted for seven of the thirteen rejects. Captions cannot be trusted blindly even when they are present.

The caption-to-ASR onset delta had median absolute value 0.16 seconds and p90 0.48 seconds. Medians were similar for pass, flag and reject rows, about 0.15 to 0.21 seconds, which says the main failures are textual rather than wholesale time offsets. This measurement is coarse because batch Parakeet emitted segment rather than word timestamps, but it is precise enough to show that the captions usually locate the correct speech neighbourhood for 6 to 14 second windows. It is not evidence that bare caption start and end times are safe final crop boundaries. Production clipping still needs ASR or forced-alignment verification at clip level.

## Catalog-scale extrapolation

Scaling random per-asset means to 642,633 video sitemap URLs gives roughly 73,976 catalog source hours. The raw candidate accepted-hours estimate is 4,840 hours, with a bootstrap asset-resampling interval of 1,293 to 10,981 hours. If the review bucket were cleared, the raw potential estimate is 17,690 hours, with an interval of 7,087 to 31,450 hours.

Applying the one-window ASR verdict as an asset-level filter reduces the strict estimate but leaves the source worth pursuing:

| Scenario | Estimated candidate accepted hours | Bootstrap endpoints |
|---|---:|---:|
| Raw caption-face yield before ASR validation | 4,840 | 1,293 to 10,981 |
| Strict pass only | 1,475 | 514 to 2,786 |
| Pass plus repairable boundary rows | 4,268 | 760 to 10,364 |
| Pass plus any flag, upper sensitivity case | 4,564 | 1,022 to 10,694 |

The pass plus boundary scenario is not yet harvestable yield. It shows why fixing window boundaries matters. The strict pass row is the safer order-of-magnitude estimate under current validation policy. All of these extrapolations assume the random sitemap sample is representative, treat one checked caption window as representative of its asset, and ignore future catalog drift. They are inventory estimates, not harvest promises.

## Verdict

DVIDS now has a measured status: it is a promising conditional candidate, not accepted training data. The raw talking-head inventory appears large enough to matter even after strict transcript validation, the mechanical candidate bucket alone plausibly leaves on the order of 1,500 strict-pass accepted hours at catalog scale, and the much larger review bucket is worth clarifying because long briefings dominate it.

Training use remains blocked by named controls. The production per-asset rights screen must be documented and applied to every asset, with `Courtesy` provenance review rather than automatic acceptance. The non-endorsement disclaimer must be carried in source and model documentation: "The appearance of U.S. Department of War (DoW) visual information does not imply or constitute DoW endorsement." No use may imply DoW endorsement, depicted individuals' publicity and privacy rights are not waived, and distinctive military markings must be treated according to the DVIDS marketing restrictions.

Caption text is a second gate. The caption licence question is unresolved, most captions are unreviewed, and 13 of 56 checked windows rejected under the existing validation rules. DVIDS captions are good enough to find speech windows after validation, but not good enough to use as labels without clip-level checks. A production recipe either needs written confirmation that captions ride with the asset licence plus validation, or an explicit ASR pseudo-label recipe for otherwise cleared public-domain video.

The next measurement is a small recut-validation spike: repair boundary windows with word-level alignment, rerun the same caption/ASR check on candidate assets, measure how much of the 0.521 candidate boundary hours becomes strict pass, and cap long briefing assets so one speaker cannot dominate the accepted hours.
