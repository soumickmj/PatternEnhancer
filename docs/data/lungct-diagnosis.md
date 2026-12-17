# LungCT-Diagnosis

Research use only. This page is not legal advice. "To confirm" means that the statement could not be verified from the sources
named here: do not read it as permission.

| | |
| --- | --- |
| Modality | CT, chest, lung nodules |
| Size | 61 volumes were used in the cone-beam paper |
| Access | Free download from TCIA |
| Licence | CC BY 3.0 plus the TCIA data usage policy (confirmed) |
| Check | confirmed through a web search of the TCIA pages, 14 December 2026; DOI to confirm |

## Source

TCIA collection "LungCT-Diagnosis" (Grove et al., PLoS ONE 2015, 10.1371/journal.pone.0118261, and the TCIA citation of Clark
et al.). The DOI of the collection is given as 10.7937/K9/TCIA.2015.A6V7JIWX on its DOI page and as
10.7937/K9/TCIA.2015.GOJ0ZEJS on a TCIA citation page. **To confirm:** which one is current.

## Licence and terms

CC BY 3.0 Unported ("commercial, scientific and educational purposes") and the TCIA data usage policy.

## Used in

PD-UNet cone-beam (MIDL 2022): 42 / 9 / 10 volumes for training, validation and test, downsampled to 128^3 voxels, with
simulated cone-beam projections. The recipes `pd-unet-ct-cone-sparse-view` and `pd-unet-ct-cone-paper` follow it. No weight was
published.

## Preprocessing

Volumes resampled to 128 mm cubes at 128^3; projections simulated (the paper is simulation only). The paper's note says it has to
be tested on real cone-beam data.

## Consequences for releasing weights

As for CT Lymph Nodes: attribution is required, commercial use is allowed.
