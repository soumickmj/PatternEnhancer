# TCIA CT Lymph Nodes

Research use only. This page is not legal advice. "To confirm" means that the statement could not be verified from the sources
named here: do not read it as permission.

| | |
| --- | --- |
| Modality | CT, contrast-enhanced, mediastinum and abdomen |
| Size | 176 patients (90 mediastinal, 86 abdominal) |
| Access | Free download from TCIA |
| Licence | CC BY 3.0 plus the TCIA data usage policy (confirmed) |
| Check | confirmed on the TCIA wiki through a web search, 14 December 2026; DOI to confirm |

## Source

NIH Clinical Center; Roth and Summers. TCIA collection "CT Lymph Nodes". Citation: Roth HR et al., 2015, with the TCIA
citation of Clark et al. (J Digit Imaging 2013). The DOI of the collection appears in two forms on TCIA pages
(10.7937/K9/TCIA.2015.AQIIDCNM and 10.7937/K9/TCIA.2015.FTE8BOOJ). **To confirm:** check the collection page before citing.

## Licence and terms

TCIA wiki: "freely available to browse, download, and use for commercial, scientific and educational purposes as outlined in
the Creative Commons Attribution 3.0 Unported License." Users also agree to the TCIA data usage policy and restrictions (no
attempt to identify patients).

## Used in

PD-UNet CT (Neural Networks 2023): 28 subjects, 16 / 4 / 8 for training, validation and test, the central 200 slices, 256 x 256,
sinc-interpolated. The recipes `pd-unet-ct-fan-*` and `pd-unet-ct-parallel-paper` were written for data of this kind. No weight
was published.

## Preprocessing

HU on disk, converted to attenuation by the dataset (`units: mu`).

## Consequences for releasing weights

CC BY allows commercial use with attribution, so weights trained on it can be released if the TCIA citations are kept. Cite the
data paper and the TCIA paper on the card.
