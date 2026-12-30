# Data

Updated 2026-12-30. Licence status for every source is in [provenance-register.md](../provenance-register.md).

## Licences

Any licence that lets our weights ship under MIT or Apache-2.0 is fine, with or without attribution: CC0, public domain, CC BY 2.0 to 4.0, ODC PDDL and BY, CDLA, and others after review. Where attribution is required, record it per source and ship it with the model. NC, ND, Creative Commons SA and GPL stay out. ODbL is not decided and is reviewed per source.

`docs/rights-reservations.json` records machine-readable bulk-access and reservation evidence by source. It does not decide copyright or override the register. `rights_basis` says whether a row relies on a licence, a statute or the EU Article 4 text-and-data-mining exception. Only rows relying on that exception are blocked when `tdm_reservation` is not `not-reserved`.

## Sources

There is no permissively licensed open-vocabulary lip-reading corpus for English or Spanish, and no permissive checkpoint or teacher that reads lips. We build the data ourselves: CC-licensed YouTube video located through YouTube-Commons, Internet Archive items, government and public broadcaster material accepted in the register, and GRID and similar corpora for controlled training and pipeline checks. The US House floor is a training-only candidate with large possible English scale. The 2026-12-29 clip-level measurement passed the technical alignment gate only for a filtered recipe using measured caption offsets, triangular caption/CREC/ASR verification and word-level cutting: 60 of 94 spans, 63.8% of sampled caption seconds, interior midpoint residual maximum 0.489 seconds. Bare caption timestamps and naive CREC interpolation are rejected as cutters. The source is still not accepted training data until written clarification or an explicit owner risk decision is recorded. House media and derived clips are never redistributed.

YouTube-Commons supplies transcripts and provenance, with no video and no timestamps. Random rows are mostly not talking heads, so filter candidates before downloading. A detected face does not show that the visible person is the one speaking. GRID is accepted training data for controlled model work and may be part of a training mixture with attribution, but it is too small and closed-vocabulary to supply open-vocabulary scale. No dataset release is planned: sources are documented in the register, model cards and paper rather than redistributed.

## English on hand

The decision log records 772 labeled clips, 2.68 h, in the v4 tree. The manifest stored with that tree reports 460 clips and 1.53 h. Reconcile the two before quoting either. The unlabeled pretraining pool holds 3,437 clips, 10.86 h.

A separate CC BY YouTube harvest (`vsr-en` in the temp area) had 7,941 clips through the transcript check at 10:15 on 2026-12-27: 19.48 h passed, 5.78 h flagged, 2.15 h rejected (results in `vsr-en/out/work/stt_en.jsonl`). Another 1,902 clips were waiting to be checked at that point. The harvest was stopped at 17:35 the same day for the wind-down; it can be resumed by running `vsr-en/runner/deep_en_v4.py` with a new deadline. Clips cut after 16:00 may not be checked yet. Its first batch may overlap the v4 tree.

The known YouTube lists cannot reach 400 h. The deeper pass had at most 116 h of caption windows left before the face and transcript checks, and the unused ranked candidates were estimated at about 60 h. Even at full yield that ends near 200 h, so new English sources are needed. The House floor is the largest statutory candidate whose technical alignment has passed conditionally, subject to the written-clarification or owner-risk gate. DVIDS is now measured and is the most promising conditional English source: a 120-asset random sitemap probe found raw candidate caption-face yield of 0.0654 across all source hours and 0.434 within captioned candidate source hours. Asset-level weighting of the one-window ASR census leaves only 30.5% of candidate accepted hours immediately, but pass plus repairable boundary rows covers 88.2%; catalog-scale extrapolation is roughly 1,475 strict-pass hours, with very wide uncertainty. Captions are mostly unreviewed, their licence coverage is unresolved, and long briefings concentrate speakers, so DVIDS is not accepted training data yet. Casa Rosada no longer counts as accepted training data because the YouTube video licence scope is unproven. Palazzo Chigi, EU-owned EC Audiovisual files and exclusively VOA-produced material remain conditional non-English or multilingual sources. Congreso video, Senado video, Alþingi video and Câmara video need written clarification or a lawful bulk-access path before harvest.

## Transcripts

Audio is transcribed with Parakeet Ultra (CC BY 4.0, attribute Moondream and NVIDIA) through `transcribe-cli`; clips checked before 2026-12-30 used Parakeet TDT 0.6b v3. Whisper is too slow for this. Parakeet has no language option and drifts into English on long Spanish audio, so decode windows of 14 s or less and check the language of the output.

Auto captions need checking. In a sample of 218 scored clips, 10.6% should have been rejected. Rolling captions also overhang the clip by about 2 s, which the fetcher now trims.

In the deeper harvest passes the transcript check passed 570 of 1,581 Italian clips and 160 of 467 French clips. The rest were flagged or rejected.

## Crops

Training crops use MediaPipe landmarks and the app uses Apple Vision, with training geometry matched to the app. On GRID a gap of 6 to 7.5 WER points remains that temporal, photometric and geometry changes did not explain.

New English crops are stored as H.264 CRF 12, at about a fifth of the lossless size. The effect on WER has not been measured.

## Synthetic video

Ready-made lip-sync generators are allowed when their terms let our weights ship under MIT or Apache-2.0. Use only faces of people who do not exist. MuseTalk qualifies, with the training-data risk noted in the decision log. Real labeled video comes first.

## Test sets

Keep speakers disjoint between training and test, and report how many speakers a test set has. Several of ours are dominated by one person.

The shipping held-out set is no longer empty. Dataset manifest schema 2, version `53aadb21f89ed437`, produced 50 English clips from 25 speakers for `shipping-permissive-v1`. The top eligible speaker share is 6.5% by clip seconds. Every reference is a YouTube uploader subtitle track (`caption_kind` `subs`), which is the manual-caption signal available in this corpus; these are not independently corrected transcripts. Schema 2 force-reserves the whole speaker group of every manual-reference clip for test before hash splitting. In this snapshot those groups contain only the 50 selected clips.
