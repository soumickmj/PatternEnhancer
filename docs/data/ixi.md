# IXI

Research use only. This page is not legal advice. "To confirm" means that the statement could not be verified from the sources
named here: do not read it as permission.

| | |
| --- | --- |
| Modality | MRI (T1, T2, PD, DWI, MRA), healthy adults |
| Size | about 600 subjects |
| Access | Free download, no application |
| Licence | CC BY-SA 3.0 (confirmed) |
| Check | confirmed on the IXI page, 14 December 2026 |

## Source

Information eXtraction from Images (IXI), Imperial College London, Biomedical Image Analysis Group.
Page: <https://brain-development.org/ixi-dataset/>. Three scanners: Hammersmith Hospital (Philips 3T), Guy's Hospital (Philips
1.5T) and the Institute of Psychiatry (GE 1.5T).

## Licence and terms

The page says: "This data is made available under the Creative Commons CC BY-SA 3.0 license." and "If you use the IXI data
please acknowledge the source of the IXI data, e.g. this website." So: attribute, and share adaptations under the same licence.
Some aggregator sites list IXI as CC0; the IXI page itself says CC BY-SA 3.0, which is what applies here.

## Used in

The 21 published ReconResNet weights trained on IXI T1 (Guy's: 6, Hammersmith: 9, both brain-extracted: 6), the ReconResNet
paper (10.1016/j.compbiomed.2022.105321), PD-UNet (Neural Networks 2023, IXI T1 radial), ShuffleUNet (DWI) and Beyond Nyquist
(T1, T2, PD). Split files: `Cargo/splits/ixi-t1.csv` and `ixi-t2.csv`.

## Preprocessing

Retrospective undersampling or downsampling of magnitude images (single coil, no phase). Slice ranges differ between weights
(for example slices 60 to 90). See the card of each weight for the mask. The simulation of the published weights is noise-free
("legacy"): see [limitations](../limitations.md#inverse-crime-in-legacy-recipes).

## Consequences for releasing weights

CC BY-SA applies to the data and to adaptations of them. Whether the parameters of a trained network are an "adaptation" is not
settled. The project credits IXI on every weight trained on it and releases these weights under CC BY-SA 4.0, which CC BY-SA 3.0
allows for adaptations ([licensing](../licensing.md)).
