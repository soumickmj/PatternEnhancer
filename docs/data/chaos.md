# CHAOS

Research use only. This page is not legal advice. "To confirm" means that the statement could not be verified from the sources
named here: do not read it as permission.

| | |
| --- | --- |
| Modality | MRI T1-DUAL (in and opposed phase), abdomen, healthy; also CT |
| Size | 40 MRI subjects with ground truth |
| Access | Free download from Zenodo |
| Licence | CC BY-NC-SA 4.0 (confirmed; non-commercial) |
| Check | confirmed on the Zenodo record, 14 December 2026 |

## Source

CHAOS challenge, "Combined (CT-MR) Healthy Abdominal Organ Segmentation", ISBI 2019. Zenodo record
<https://zenodo.org/records/3431873> (DOI 10.5281/zenodo.3362844 for the concept). Paper: arXiv 2001.06535.

## Licence and terms

The record is licensed "Creative Commons Attribution Non Commercial Share Alike 4.0 International". Use beyond the challenge is
allowed "as long as they give appropriate credit, provide a link to the license, and indicate if changes were made". The ground truth of the
test data is withheld for the challenge and "will never be shared publicly".

## Used in

FTDyn (Artificial Intelligence in Medicine 2021) and DDoS-UNet (IEEE Access 2024), PD-UNet MRI (Neural Networks 2023). The
published weight `unet3d/mri-sr-3d-centre6p25-chaos` (centre 6.25 % of k-space). The recipe `ddos-unet-dynamic-sr` was written for
data like CHAOS.

## Preprocessing

80 volumes (40 subjects, in and opposed phase). The dynamic training data in the papers were made by random elastic
deformation (TorchIO) of these volumes. In-plane k-space undersampling with MRUnder.

## Consequences for releasing weights

The licence forbids commercial use of the data and requires ShareAlike for adaptations. **Do not use the weight
`unet3d/mri-sr-3d-centre6p25-chaos` commercially**, and treat any weight trained on CHAOS as non-commercial and ShareAlike until a
lawyer says otherwise. Its card says `CC-BY-NC-SA-4.0` ([licensing](../licensing.md)).
