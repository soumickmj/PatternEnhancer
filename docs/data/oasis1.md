# OASIS-1

Research use only. This page is not legal advice. "To confirm" means that the statement could not be verified from the sources
named here: do not read it as permission.

| | |
| --- | --- |
| Modality | MRI (T1 MPRAGE), 1.5T, adults with and without dementia |
| Size | 416 subjects (cross-sectional) |
| Access | Application; hosted at NITRC-IR |
| Licence | Custom data use agreement, not Creative Commons |
| Check | partly confirmed, 14 December 2026; the full agreement text was not read here |

## Source

Open Access Series of Imaging Studies, Washington University Knight ADRC. Pages: <https://sites.wustl.edu/oasisbrains/> and
the data use agreement at <https://sites.wustl.edu/oasisbrains/home/access>. The site says the data have moved to NITRC-IR and
that access is granted there after review.

## Licence and terms

Found on the official pages and in the NITRC licence: users must not try to identify participants (that includes facial
recognition and 3D face rendering), must acknowledge OASIS in public presentations, and must cite the OASIS papers. Failure to follow
the terms can end the right of access. The older NITRC text allows redistribution of the original data under the same terms and says
that derived data may carry the terms of whoever made them. **To confirm:** whether the current agreement limits commercial use, and
what it says about trained models. Read the current agreement before you start.

## Used in

The ReconResNet paper (volumes, single slice 50 and slices 51 to 80, 150 training and 100 test subjects). No published weight
was trained on OASIS: the weights for the OASIS rows of the [reproduction](../reproduction.md) table were not found.

## Preprocessing

Not applicable to the published weights. In the paper: first scan only, sagittal MPRAGE 1 x 1 x 1.25 mm, retrospective
undersampling.

## Consequences for releasing weights

No weight in this project is trained on OASIS-1, so none is affected. A weight you train yourself falls under the agreement you
sign. Do not release images or anything from which participants could be recognised.
