# Contact routes for licensing clarifications

2026-12-29, DVIDS route added 2026-12-30. A read-only research worker checked official contact routes for the five written-clarification cases outside the US House. No email was sent and no form was submitted. The draft emails were then checked in the local Drafts mailbox. They exist, they use these routes, they ask the clarification questions recorded in the licence-resolution note, and they remain unsent.

| Institution | Best route | Address or URL | Language | Draft status |
|---|---|---|---|---|
| Casa Rosada | Email | `casarosada@argentina.gob.ar` | Spanish | Draft exists, subject `Consulta sobre licencia de videos de Casa Rosada y Vocería Presidencial` |
| Senado de España | Email, Departamento de Información | `informacion@senado.es` | Spanish | Draft exists, subject `Consulta sobre licencia de grabaciones audiovisuales de sesiones` |
| Congreso de los Diputados | Email, Atención al Ciudadano | `informacion@congreso.es` | Spanish | Draft exists, subject `Consulta sobre reutilización de grabaciones audiovisuales de intervenciones` |
| Alþingi | Email, office | `althingi@althingi.is` | Icelandic, English acceptable | Draft exists, subject `Use of parliamentary video recordings for machine-learning training` |
| Câmara dos Deputados | Open-data email or ticket system | `dadosabertos.ditec@camara.leg.br` or `https://faleconosco.camara.leg.br/otrs/customer.pl` | Portuguese | Draft exists to the open-data address, subject `Consulta sobre vídeos de sessões e uso em treinamento de modelos` |
| DVIDS | Control Center email, with web support copied | `dma.enterprise-customer-services@mail.mil`, copy `dvidsservicedesk@dvidshub.net` | English | No verified local draft yet; exact questions recorded below |

The House draft also exists in the same mailbox, addressed to `info.clerkweb@mail.house.gov` with the subject `Use of House floor coverage for machine-learning training`.

## Evidence and caveats

Casa Rosada now publishes at `https://www.casarosada.gob.ar/`. The older `www.casa.gob.ar` domain did not resolve during the check. The new homepage still carries the footer statement that Casa Rosada contents are licensed under Creative Commons Reconocimiento 2.5 Argentina, and every page exposes the general contact address `casarosada@argentina.gob.ar`. The separate audiencias address and form are for audience requests, not licensing.

Senado publishes `informacion@senado.es` both on the citizen-contact page and on the open-data reuse page. That makes it the right first route even though it is not a dedicated copyright mailbox.

Congreso publishes `informacion@congreso.es` through Atención al Ciudadano. The live site blocked the worker's automated fetch, so the contact-page text was checked through a reader proxy. It should be checked in a normal browser before sending.

Alþingi publishes `althingi@althingi.is` for office inquiries. The live site was Cloudflare-blocked to the worker, so the page text came from a December 2025 Wayback capture. It should be checked in a normal browser before sending. The IPU Parline profile independently lists the same office through `ritstjori@althingi.is`.

Câmara's general official route is the Fale Conosco ticket system. The open-data team separately publishes `dadosabertos.ditec@camara.leg.br` for questions about Dados Abertos. The existing draft uses the open-data address because the question concerns both the item 29 public-domain declaration and a lawful video access path. If that mailbox redirects the question, the next route is the ticket form.

No institution publishes a dedicated copyright or reuse mailbox. These are general citizen-information or open-data contacts, so the first reply may be a referral rather than an answer.

## DVIDS caption and training-use questions

The DVIDS copyright page itself publishes the Control Center and web-support addresses. The clarification needed after the 2026-12-30 probe is narrower than the parliamentary questions: are player closed captions covered by the same terms as the visual information, does otherwise cleared US Government video and audio permit use as input to train a commercial machine-learning model when no visual information is redistributed and no endorsement is implied, and what disclaimer or attribution is required when only trained weights are distributed. If caption treatment differs for reviewed, unreviewed, machine-generated or unit-supplied captions, the answer needs to say so. If captions are not covered, the fallback question is how to identify their rights holder or provenance per asset.

## Send boundary

The drafts are preparation only. Sending any of them requires owner approval. A reply does not change the provenance register by itself; the answer has to be recorded in the register with its date, wording and scope before harvest or training.
