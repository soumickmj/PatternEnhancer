# Licensing

As of December 2026. This page is not legal advice.

## The decision

| What | Licence | Why |
| --- | --- | --- |
| Code and documentation | Apache-2.0 | Free to use in research and products, with a patent grant. Compatible with the MIT code it contains |
| Weights trained on IXI (21) | CC BY-SA 4.0 | IXI is CC BY-SA 3.0, which lets adaptations use a later version of the same licence |
| Weights trained on CHAOS (1) | CC BY-NC-SA 4.0 | Same licence as the data. **No commercial use** |
| Weights trained on the DS6 angiography data (5) | Apache-2.0 | Described by their authors as in-house data; no third-party licence is known. See the [data card](data/ds6-mra.md) |
| ASTRA in the container images (`cone`) | GPLv3 | Optional, imported only when a cone-beam operator is built |

Nobody has settled whether a trained network is an adaptation of its training data. The project takes the careful side: a weight
carries the terms of its data. The code does not depend on that answer, because no weight is part of the source code or the wheel.

## What follows from it

- The code licence never covers the weights. Each card states its own licence, `patternenhancer list` prints it, and `infer` writes it
  into the JSON next to every result.
- A fine-tuned weight inherits the licence of its parent on its card. Check it against the terms of the new data as well: the
  stricter one counts. A weight trained from scratch has no licence until you write one.
- Name the data set when you share an IXI or CHAOS weight or a model made from one ([IXI](data/ixi.md), [CHAOS](data/chaos.md)).
- The `full` container image is a collection: code, ASTRA, 27 weights and 4 weight files of other projects (DRUNet, RAM, and two
  ImageNet networks of torchvision, all BSD-3-Clause), each under its own licence. Whoever needs an image for
  commercial use takes `slim` and adds only the weights that allow it.
- The Hugging Face repositories of the weights say the same since 15 December 2026. Before that day all of them said `apache-2.0`,
  and copies obtained then came with that licence.
- Weights trained on patient data are not published at all ([patient data](patient-data.md)).

## Contributors

The co-authors of the ported code agree to Apache-2.0. This includes `superres` and
`pd-unet-conebeam`, which have no licence file of their own. `NOTICE` names the copyright holders file by file.
