# Data cards

Every data set that a recipe, a weight or a paper of this project uses, with its source, licence and terms. The terms of the data
also limit what you can do with a weight trained on them, whatever the licence on the weight's card says. The template of a card
is in [cards](../cards.md#data-card).

Research use only. These pages are not legal advice. The terms were read from the official pages, or found through a web search of
them, on 14 December 2026; "to confirm" marks what could not be verified. Terms change: read the current ones before you rely on a page.

| Data set | Content | Licence | Verified | Consequence |
| --- | --- | --- | --- | --- |
| [IXI](ixi.md) | MRI brain | CC BY-SA 3.0 | confirmed | ShareAlike; credit IXI |
| [OASIS-1](oasis1.md) | MRI brain | Custom agreement | partly | No weight trained on it |
| [CHAOS](chaos.md) | MRI abdomen | CC BY-NC-SA 4.0 | confirmed | Non-commercial; one published weight |
| [DS6 7T MRA](ds6-mra.md) | MRI 7T vessels | to confirm | no | Five published weights |
| [fastMRI](fastmri.md) | MRI k-space | NYU agreement | partly | Non-commercial, no redistribution |
| [TCIA CT Lymph Nodes](ct-lymph-nodes.md) | CT | CC BY 3.0 | confirmed | Attribution; DOI to confirm |
| [LungCT-Diagnosis](lungct-diagnosis.md) | CT chest | CC BY 3.0 | confirmed | Attribution; DOI to confirm |
| [Thermometry](thermometry.md) | MRI complex | Private | n/a | Hospital approval |

## Weights and the terms of their data

- Of the 27 published weights, 21 were trained on IXI (CC BY-SA 3.0), 5 on the DS6 data (in-house, no licence known) and 1 on
  CHAOS (CC BY-NC-SA 4.0). Their cards follow the data: see [licensing](../licensing.md).
- Whether a trained network is a derivative of its training data is not settled in law. Do not treat the question as closed in
  either direction.
- Nothing in the repository contains patient data. Keep it that way: no images, audit tables, logs with paths, or weights trained on
  patient data in a public place.
