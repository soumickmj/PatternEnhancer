# PatternEnhancer

PatternEnhancer reconstructs images from undersampled MRI and CT measurements, and increases the resolution of MRI and CT images. It is a
command-line tool, a Python package and a pair of containers. Models that were published as separate repositories are behind one
registry, one training engine and one file format for weights.

It is the successor of NCC1701. In Star Trek, pattern enhancers are set up when a transporter signal is too weak, so that the
person can still be rebuilt correctly.

!!! warning "Research use only"
    Not a medical device. Nothing here is cleared for diagnosis or for any clinical decision. See [intended use](intended-use.md).

This site is for researchers and students in MRI and CT. You need to know Python and the basics of deep learning, but not this code.

## Start here

| You want to | Go to |
| --- | --- |
| Run it without installing Python packages | [Containers](containers.md) |
| Install it in a Python environment | [Install](install.md) |
| See each command once, with real output | [Quick start](quickstart.md) |
| Understand the words: setting, recipe, weight, operator | [Concepts](concepts.md) |
| Follow an example for your kind of data | [Tutorials](tutorials/index.md) |

## User guide

Each page explains one feature completely.

| Step | Pages |
| --- | --- |
| Data | [File formats](guide/data-formats.md), [simulate training data](guide/simulate.md), [operators](guide/operators.md) |
| Models and training | [Models](guide/models.md), [train](guide/train.md), [fine-tune](guide/finetune.md), [losses](guide/losses.md), [train without ground truth](guide/self-supervised.md) |
| Use and measure | [Infer](guide/infer.md), [uncertainty](guide/uncertainty.md), [evaluate](guide/evaluate.md), [profile](guide/profile.md), [explain](guide/explain.md) |
| Tools | [Browser interface](guide/gui.md), [clusters](guide/launch.md), [weights](weights.md), [DICOM cohorts](guide/cohort.md), [photon-counting CT](guide/pcct.md) |
| Developers | [Python interface](guide/python-api.md), [extend](guide/extending.md), [developer contract](contract.md) |
| When something is wrong | [Configuration](configuration.md), [troubleshooting](troubleshooting.md), [known limitations](limitations.md) |

## Look something up

- [Commands](cli-reference.md): every option of every command, generated from the code.
- [Model zoo](model-zoo.md), [support matrix](support-matrix.md) and [recipe list](recipes.md), generated from the registry.
- [Recipe reference](recipe-reference.md) and [weight and data cards](cards.md).
- [Reproduction](reproduction.md): published numbers against what this code gives.
- [Data cards](data/index.md): source, licence and terms of each data set.
- [Licensing](licensing.md): the code and the weights have different licences.

`CHANGELOG.md`, `NOTICE` (where code comes from) and `CITATION.cff` are in the root of the repository.
