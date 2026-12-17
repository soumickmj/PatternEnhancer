# MR thermometry during hyperthermia (private)

Research use only. This page is not legal advice. "To confirm" means that the statement could not be verified from the sources
named here: do not read it as permission.

| | |
| --- | --- |
| Modality | MRI, complex-valued (magnitude and phase), PRFS thermometry |
| Size | 44 sarcoma patients |
| Access | On reasonable request to the senior authors; not public |
| Licence | None: patient data |
| Check | from the Scientific Reports paper |

## Source

Universitätsklinikum Erlangen. Paper: Khatun, Chatterjee et al., Scientific Reports 15:11765 (2025),
10.1038/s41598-025-96071-x. Ethics approval named in the paper: application 24-168-Br of the ethics committee of the Medical Faculty
of Friedrich-Alexander-Universität Erlangen-Nürnberg.

## Licence and terms

Data availability statement: "available from the senior authors (U.O.G. and B.F.) on reasonable request, following the data privacy
policy of Universitätsklinikum Erlangen." The two senior authors are listed in the paper.

## Used in

The recipes `fourier-pdnet-thermometry-varden2d10` and `fourier-pdunet-thermometry-varden2d10` (`reproduces-paper`, "needs private
data"). The tested recipe `fourier-pdnet-2d-cartesian-complex` uses magnitude data with a synthetic phase instead.

## Preprocessing

Each 2D slice reconstructed on its own; 2D variable-density undersampling at 10 % in the paper.

## Consequences for releasing weights

Patient data: the images never leave the hospital. A weight trained on them can in principle memorise training data, so release needs
the approval of the data owner and the data protection officer. No such weight is published.
