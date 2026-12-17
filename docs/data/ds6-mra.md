# DS6 7T MRA

Research use only. This page is not legal advice. "To confirm" means that the statement could not be verified from the sources
named here: do not read it as permission.

| | |
| --- | --- |
| Modality | MRI, 7T time-of-flight angiography (MRA-ToF), brain vessels |
| Size | to confirm |
| Access | to confirm |
| Licence | none published; in-house data according to the [model card](https://huggingface.co/soumickmj/DS6_UNet3D_woDeform) |
| Check | not confirmed: no public page found, 14 December 2026 |

## Source

Data of the "DS6" paper (Chatterjee, Prabhu, Pattadkal, Bortsova, Sarasaen, Dubost, Mattern, de Bruijne, Speck, Nuernberger:
"DS6, deformation-aware semi-supervised learning: application to small vessel segmentation with noisy training data", arXiv
2006.10802), acquired at Otto von Guericke University Magdeburg. **To confirm:** whether the images are public, where, and under
which licence. A web search found no page for these data, and the papers in the pack do not state a licence for them.

## Licence and terms

To confirm. Ask the data owners (the Speck group in Magdeburg) before you redistribute anything made from them.

## Used in

Five published ReconResNet weights (`...-ds6mra`: radial 30 spokes, uniform 10, 1D variable density 10, 2D variable density 5
and 10). The perceptual loss of FTDyn, DDoS and Beyond Nyquist uses a vessel-segmentation U-Net trained on these data
(`unet-vseg`, whose weights exist in no repository, see `Engineering/losses/perceptual.py`).

## Preprocessing

Whole volumes; masks inferred from the repository names of the weights (card note).

## Consequences for releasing weights

The authors describe the data as in-house, so no third party's licence is known to bind the five weights. They keep the Apache-2.0
licence their author released them under ([licensing](../licensing.md)). The images themselves are not covered by that.
