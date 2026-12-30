# Licence resolution for government and parliamentary video

2026-12-29. Four read-only licensing workers checked the unresolved government and parliamentary rows against primary terms. I spot-checked the controlling sources for the load-bearing claims: House Rule V, the DVIDS copyright notice, the Senado reuse and robots pages, the Congreso access failure, the Câmara use terms and robots files, the Alþingi robots file, the VOA terms, the EC Audiovisual conditions, the Italian legal notice, and YouTube licence metadata for the sampled Casa Rosada and Palazzo Chigi videos.

This note is about internal training input only. No video, audio, crops, aligned clips or reconstruction package is redistributed. Model weights may eventually ship under MIT or Apache-2.0. Attribution can ship in model cards and documentation.

## Verdicts

| Source | Current register decision | Reason |
|---|---|---|
| US House floor video | candidate, training-only measurement, written clarification required | Copyright in the recording is public domain under 17 USC 105. House Rule V clause 2(c) bars campaign use, commercial advertisements and commercially sponsored broadcasts, but no source addresses machine-learning training or trained weights. The Congressional Record text is a government work and is not itself broadcast coverage, although it is only alignment text for this project |
| DVIDS | candidate with named conditions | US Government visual information is generally uncopyrightable, commercial use is expressly authorised, and commercial use is defined narrowly as advertising, marketing, promotion, solicitation or fundraising. Per-asset third-party exceptions, the non-endorsement disclaimer, publicity and privacy rights, military marks, and uncertain caption coverage still need handling |
| Senado de España open data | accepted for metadata and transcript datasets with attribution | The reuse page applies CC BY 4.0 to the open-data subportal, subject to source citation, no distortion, update-date notice and no implied endorsement |
| Senado de España session video and audio | written clarification required | The CC BY page is scoped to the open-data subportal. The video player is outside that subportal, the site-wide legal notice is ambiguous, robots.txt sets a 60 second crawl delay, and stream paths are disallowed |
| Congreso de los Diputados | written clarification required | The site-wide reuse notice covers information on the site, including intervention MP4s, but the condition that information content not be altered is ambiguous for internal cropping, re-encoding and training. There is no AI or commercial-use clause. Interpretation recordings are expressly prohibited for other uses |
| Alþingi | written clarification required | The recorded Article 22 and Article 46 analysis could not be re-verified against the consolidated statute because the official law page is Cloudflare-blocked and no archive was found. The neighbouring-right interaction remains unresolved. The sanctioned XML service covers parliamentary text and metadata, not video |
| Câmara dos Deputados text, transcripts, metadata and API | accepted with attribution | Termo de uso item 29 says portal information is public domain, free and reproducible with attribution. The open-data FAQ says commercial apps and services may use the data without restriction |
| Câmara dos Deputados session video | written clarification or a lawful access path required | Item 29 plausibly covers portal-published video as a matter of copyright, but the clean host `vod.camara.leg.br` disallows every path in robots.txt and the public player path uses YouTube under item 42. Copyright permission and fetch permission diverge |
| Casa Rosada | written clarification required; no longer accepted | The site footer says Casa Rosada contents are CC BY 2.5 AR, but the sampled press-conference video is hosted on YouTube by Vocería Presidencial and has no Creative Commons marker. The evidence does not establish that the site licence covers those YouTube videos |
| Palazzo Chigi | accepted only for per-item CC BY videos | The legal notice expressly includes videos in the site-wide CC BY 3.0 licence, and sampled Palazzo Chigi YouTube uploads carry YouTube's Creative Commons Attribution marker. Item-level exceptions, NC-SA images, third-party inserts and YouTube access terms still apply |
| European Commission Audiovisual Service | accepted only for per-file EU-owned CC BY 4.0 content | The conditions page licenses EU-owned audiovisual content under CC BY 4.0, but per-file conditions control. Third-party material, music, logos, industrial-property material and identifiable private individuals are excluded or require separate rights. Prefer original-language audio over interpretation |
| Voice of America | accepted only for material documented as exclusively VOA-produced | VOA terms place exclusively VOA-produced text, audio and video in the public domain. AFP, AP, Reuters and other licensed material is excluded. VOA trademarks may not be used commercially, and YouTube access terms remain separate |

## Source notes

### US House floor

House Rule V clause 2(c) says coverage made available under the clause, including any recording, may not be used for partisan political campaign purposes, may not be used in commercial advertisements, and may not be broadcast with commercial sponsorship except in bona fide news or public-affairs documentary programming. I verified that wording in the 119th Congress House manual text on GovInfo.

No located source answers whether internal machine-learning training or downstream weight distribution is restricted. CRS R44665 uses broader language than the rule text, so the risk remains unresolved. The Clerk clarification draft already written for this project asks the right question. The Congressional Record itself is a printed government work and is not the same thing as broadcast coverage, but for this project it is useful only as alignment text paired to video.

### DVIDS

The current DVIDS copyright notice says that visual information prepared by US Government employees as part of official duties is generally not eligible for copyright protection, while some assets may carry non-government rights even without a notice. It expressly authorises commercial use and defines commercial use as use in advertisements, marketing, promotion, solicitation or fundraising. It also requires the non-endorsement disclaimer where practicable: "The appearance of U.S. Department of War (DoW) visual information does not imply or constitute DoW endorsement."

DVIDS is therefore legally promising, but not a drop-in corpus. The fetcher must screen every asset for third-party or contractor rights, keep the disclaimer in model documentation, avoid endorsement implications, respect publicity and privacy rights, and treat captions as unconfirmed until DVIDS answers whether they ride with the asset.

### Spain

The Senado CC BY 4.0 page says it governs the open-data subportal. Its catalogue lists structured datasets and official publications, not the video player. The site-wide legal notice says site information is reusable under the reuse conditions, but also claims audio and video as protected Senate or provider content. That does not settle whether session video inherits the open-data licence.

Senado robots.txt sets `Crawl-delay: 60` for all agents and disallows stream paths matching `*senstream*`. Even a positive copyright answer would require a lawful bulk-access path.

The Congreso reuse notice applies to the whole site and has no non-commercial or AI clause. Its condition that information content not be altered can be read as a publication integrity condition or as a broader no-derivatives condition. Internal-only format conversion and frame extraction are defensible under the first reading and unlicensed under the second. Written clarification is needed before training. Simultaneous-interpretation audio is expressly prohibited for other uses and is rejected.

### Iceland and Brazil

Alþingi's robots file points automated collection to the official XML service and sets a five second crawl delay. That service covers parliamentary records and speeches. It does not clear or serve video. Because the current consolidated copyright act page could not be fetched, the Article 22 and Article 46 interaction remains unverified in this pass.

Câmara item 29 is unusually strong for text and structured data: portal information is public domain and reproducible with attribution. The open-data FAQ separately confirms that commercial apps and services may use the data. The video problem is access. `vod.camara.leg.br/robots.txt` disallows everything, the portal uses YouTube for video, and the terms reserve the right to block automated systems that imitate people.

### Accepted government rows

Casa Rosada was over-accepted in the earlier register. The footer licence is real, but the sampled press-conference video is on the Vocería Presidencial YouTube channel and `yt-dlp` metadata reports no Creative Commons licence. Palazzo Chigi is the opposite case: the site notice expressly includes videos, and sampled Palazzo Chigi uploads report YouTube's Creative Commons Attribution licence. The EC and VOA rows remain usable only after their per-file or per-shot provenance filters.

## Written clarification questions

### Senado de España

"Las grabaciones audiovisuales de las sesiones plenarias y de comisión publicadas en la sección 'Vídeo' de www.senado.es ¿están sujetas a la licencia CC-BY 4.0 y a las condiciones de reutilización del subportal de datos abiertos, o a otro régimen? En concreto: ¿se permite su uso interno para entrenar modelos de aprendizaje automático, sin redistribución del contenido, incluyendo la extracción de fotogramas, la conversión de formato y la separación de la pista de audio?"

### Congreso de los Diputados

"La información de www.congreso.es puede reutilizarse conforme al aviso legal, que exige que 'el contenido de la información no sea alterado'. ¿Esta condición se refiere únicamente a las obras derivadas que se difundan o redistribuyan, o también prohíbe transformaciones técnicas internas? En concreto: ¿se permite usar las grabaciones audiovisuales de las intervenciones, vídeo y audio original y no la interpretación simultánea, como entrada interna para entrenar modelos de aprendizaje automático con fines comerciales, sin redistribuir el contenido, incluyendo recorte de fotogramas, cambio de formato y extracción de la pista de audio?"

### Alþingi

"Under Act No. 73/1972 on Copyright, do Articles 22 and 46(3) permit the reproduction of video recordings of parliamentary proceedings for non-published internal machine-learning training, and does the producer right in Article 46(1) require separate consent for such reproductions, or does the parliamentary-proceedings exception displace it?"

### Câmara dos Deputados

"O item 29 do Termo de uso declara 'domínio público' para 'todas as informações publicadas no Portal da Câmara'. Os vídeos das sessões plenárias transmitidos via canal oficial no YouTube estão cobertos por essa declaração para uso interno de treinamento de modelos de aprendizado de máquina, incluindo extração de quadros? Existe algum canal oficial de download ou licença para uso institucional desses vídeos, já que vod.camara.leg.br bloqueia robôs via robots.txt?"

### Casa Rosada

"Do the videos published by Casa Rosada and by Vocería Presidencial on YouTube, including press-conference recordings and their audio, form part of 'los contenidos de Casa Rosada' licensed under Creative Commons Reconocimiento 2.5 Argentina? May those videos be downloaded, cropped, re-encoded and used as internal training input for a commercial machine-learning model, with attribution and without redistributing the videos or crops?"

## Machine-readable reservation metadata

`docs/rights-reservations.json` now records the first source-level pass over robots.txt and related bulk-access evidence. The values are review metadata, not a legal conclusion. A `reserved` value means that machine-readable disallow or access-reservation evidence was found. It does not override a licence or statutory permission.

The important distinction is the use basis. YouTube-Commons rows can still be used under their CC BY licence chain even though YouTube carries bulk-access restrictions. A row whose only basis is the EU Article 4 text-and-data-mining exception cannot use that exception when the rights holder has reserved the rights in machine-readable form. The eval harness therefore records `rights_basis` and `tdm_reservation` by source and blocks only Article 4-dependent rows whose reservation is not explicitly `not-reserved`.

## Contact routes and drafts

The contact-route pass is recorded in [the clarification-contacts note](2026-12-29-clarification-contacts.md). Draft emails exist in the local Drafts mailbox for Casa Rosada, Senado, Congreso, Alþingi, Câmara and the US House. None has been sent. Sending requires owner approval, and any reply has to be recorded in the provenance register before harvest or training.

## Execution consequence

S3 no longer starts with Casa Rosada. The first measurement targets are DVIDS for English and Palazzo Chigi, the EC Audiovisual Service and VOA for non-English or multilingual yield, each under its named per-item or per-file filter. Casa Rosada, Senado video, Congreso video, Alþingi video and Câmara video are written-clarification or lawful-access leads, not harvestable training sources.
