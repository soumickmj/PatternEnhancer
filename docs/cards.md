# Weight cards and data cards

## Weight card

A weight is a folder:

```text
<weight folder>/
    model.safetensors   the parameters
    config.json         the arguments of ReconEngine (architecture, operator, pattern, noise, loss, norm, ...)
    README.md           the card: YAML front matter, then free text
```

The front matter has the Hugging Face keys `license` and `tags`, and the project's own card under the key `patternenhancer`:

```yaml
---
license: other
tags: [patternenhancer, reconresnet, mri, recon]
patternenhancer:
  id: reconresnet/w_reconresnet-2d-varden1d30
  arch: reconresnet
  setting:
    modality: mri
    task: recon
    dim: 2d
    sampling: cartesian
    pattern: varden1d
    domain: image
    dtype: real
    coils: single
    params: {fraction: 0.3, mask_file: 1DVarden30}
  data: phantom(size=[32, 32], length=4)
  metrics: {val_loss: 0.472944}
  recipe: reconresnet-2d-varden1d30
  sha256: d927e412c61793355b744bda48352fd0a29a8005332537cea370318413a005db
  method: scratch
---
```

This is a card written by `patternenhancer train` in the [quick start](quickstart.md). Fields (`Bridge/Registry/cards.py`, class
`WeightCard`). Empty fields are left out of the file.

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | text | `<architecture>/<modality>-<task>-<dim>-<setting>-<dataset>`; unique |
| `arch` | text | A registered architecture name (`patternenhancer list` shows them) |
| `setting` | mapping | What the weight was trained for: see below |
| `data` | text | The training data, as free text |
| `split` | text | Subjects or slices used |
| `metrics` | mapping | Metrics with their definition. `train` writes `val_loss` |
| `licence` | text | Licence of the weight. Check the terms of the training data first |
| `recipe` | text | Name of the recipe it was trained with |
| `commit` | text | Commit of the code that trained it |
| `sha256` | text | Hash of `model.safetensors`; checked every time the weight is resolved |
| `parent` | text | `<id>@<12 characters of the hash>` of the weight it started from |
| `method` | text | `scratch`, `full`, `partial`, `norm`, `lora`, ... |
| `source` | text | Where an imported checkpoint came from |
| `notes` | text | Anything else, for example that a mask was inferred from a repository name |

`path` exists on the object (a local folder or `hf://<repo>@<revision>`) but is never written to a card.

## Setting

A setting is a point on eight independent axes plus free parameters (`Bridge/Registry/setting.py`). An axis left out means "any"
in a query and "not applicable" on a card.

| Axis | Values |
| --- | --- |
| `modality` | `mri`, `ct` |
| `task` | `recon`, `sr`, `denoise`, `moco` |
| `dim` | `2d`, `3d`, `2d+t`, `3d+t` |
| `sampling` | `cartesian`, `radial`, `spiral`, `stack-of-stars`, `parallel`, `fan`, `cone`, `image` (the measurement is itself an image) |
| `pattern` | `varden1d`, `varden2d`, `uniform`, `equispaced`, `random`, `poisson`, `centre`, `highfreq`, `golden-angle`, `equidistant`, `spiral`, `sparse-view`, `limited-angle`, `limited-view`, `truncated`, `full`, `kspace-truncation`, `image-resample`, `slice-thickening`, `mtf-blur`, `motion`, `none` |
| `domain` | `image`, `dual`, `kspace`, `sinogram` |
| `dtype` | `real`, `complex` |
| `coils` | `single`, `multi` |
| `params` | any other key: `fraction`, `accel`, `spokes`, `sparsity`, `factor`, `anatomy`, `scanner`, `mask_file`, ... |

A value outside the list is an error. `infer` refuses a weight whose setting does not match what you ask for, unless you add
`--force`. `list` ranks "fine-tunable" weights by a distance: a different modality costs 16, domain 8, task and dimension 6 each,
data type 4, sampling 3, coils 2, pattern 1, and every different parameter 0.1.

## Lock file

`Cargo/weights.lock.json` is `{"weights": [{"repo": ..., "revision": ..., "sha256": ..., "card": {...}}]}`. `repo` and `revision`
name the original public Hugging Face repository and the commit. See [weights](weights.md).

## Recipe head

Every recipe starts with `recipe:` (`status`, `setting`, `paper`, `notes`). See [recipe reference](recipe-reference.md).

## Data card

Data cards are documentation pages, one per data set, in [docs/data/](data/index.md). The code does not read them. Each one has
the same sections, so that you can compare them and so that nothing is forgotten:

| Section | Content |
| --- | --- |
| Summary table | Modality, size, subjects, access, licence, status of the check ("confirmed" or "to confirm") |
| Source | Where the data come from and the paper to cite |
| Licence and terms | What the owner says, with the page it was read on |
| Used in | Recipes, weights and papers that use the data |
| Preprocessing | What this project does to the data before training |
| Consequences for releasing weights | What the terms mean for a weight trained on the data |

"To confirm" means that the statement could not be verified from the sources named on the page. Do not read it as permission.
