# fastMRI

Research use only. This page is not legal advice. "To confirm" means that the statement could not be verified from the sources
named here: do not read it as permission.

| | |
| --- | --- |
| Modality | MRI: knee (multi-coil, single-coil), brain (multi-coil) |
| Size | thousands of raw k-space volumes |
| Access | Sign up and accept the data sharing agreement |
| Licence | NYU data sharing agreement, not open |
| Check | confirmed in summary from the NYU page and the RSNA paper, 14 December 2026; the agreement text itself was not read |

## Source

NYU Langone Health and Facebook AI Research. Page: <https://fastmri.med.nyu.edu/>. Paper: Zbontar et al., arXiv 1811.08839;
Knoll et al., Radiology: Artificial Intelligence 2020 (10.1148/ryai.2020190007).

## Licence and terms

Per the NYU page: access for "internal research or education" only, no redistribution without permission, and the agreement is
subject to updates. The 2020 paper says that commercial use of the dataset itself is not allowed, and that developing and testing
software or algorithms with it is not discouraged. NYU treats benchmark submissions to MLCommons as non-commercial use. The
**code** of fastMRI is MIT licensed; the data are not. **To confirm:** the current text on the download page.

## Used in

Reader: `Engineering/datasets/fastmri.py` (single- and multi-coil HDF5). The earlier NCC1701 repository has training scripts for fastMRI
brain data. No published weight in this project was trained on fastMRI, and the recipe made for it, `reconresnet-2d-fastmri-multicoil`, has only been tested on a small
synthetic file in the same layout. No fastMRI code was copied
(see `NOTICE`).

## Preprocessing

The dataset divides everything by the volume maximum of the reconstruction. From fully sampled files it gives the complex image,
cropped to the size of the reconstruction; several coils are combined with ESPIRiT maps, which the simulation then uses too. From
files with a mask it gives the k-space without the readout oversampling, the mask and the coil maps.

## Consequences for releasing weights

Do not redistribute fastMRI files, crops or derived images. A weight trained on fastMRI: read the agreement for what it says
about models; until you have, keep such weights private. None is published here.
