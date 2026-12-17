# Install

Requirements: Python 3.11 or later, PyTorch 2.7.1 to 2.15 (2.16 does not work yet: `torchkbnufft` uses a function that it removed). A GPU is optional for the small examples and needed for real
training. The cone-beam operator needs a CUDA GPU.

## From PyPI

```bash
python -m venv pe && . pe/bin/activate
pip install patternenhancer
patternenhancer list
```

**Older NVIDIA GPU** (V100, P100, GTX 10 series) **or older driver:** the newest PyTorch no longer runs on it, and the error is `no kernel image is
available for execution on the device`. Install the CUDA 12.6 build first, then this package:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install patternenhancer
```

The package has the recipes, masks and geometries, but not the shrunk examples in `docs/examples/` that the tutorials use: for those, use a
source checkout.

## From a source checkout

```bash
git clone https://github.com/soumickmj/PatternEnhancer.git
cd PatternEnhancer
```

With uv:

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
```

With pip:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
```

Check it:

```bash
patternenhancer --help
python -m pytest -q -m "not gpu and not legacy and not slow"
```

On a machine without a GPU, install the CPU wheels of PyTorch first (`--extra-index-url https://download.pytorch.org/whl/cpu`).
Nothing is fetched from the Hugging Face Hub at install time; weights are fetched when you first use them.

## Extras

| Extra | Command | Adds |
| --- | --- | --- |
| `gui` | `pip install -e ".[gui]"` | Gradio (>= 6) for `patternenhancer gui` |
| `cone` | `pip install -e ".[cone]"` | ASTRA Toolbox (>= 2.5) for cone-beam CT. **GPLv3.** It is imported only when a cone-beam operator is built. If you distribute an environment or image that contains it, the GPLv3 applies to that distribution. The Apache-2.0 code stays Apache-2.0 |
| `raw` | `pip install -e ".[raw]"` | `ismrmrd`, to read raw k-space |
| `xai` | `pip install -e ".[xai]"` | Captum, for `patternenhancer explain` |
| `dev` | `pip install -e ".[dev]"` | pytest and ruff |
| `docs` | `pip install -e ".[docs]"` | MkDocs with the Material theme |

Combine them: `pip install -e ".[gui,xai,raw]"`.

## Build the documentation

The site is published with Read the Docs, which reads `.readthedocs.yaml`. To see it on your computer:

```bash
pip install -r docs/requirements.txt
mkdocs serve
```

Five pages are generated from the code: commands, model zoo, support matrix, recipe list and reproduction. After a change in the
code, run `python docs/generate.py` and commit the result. `tests/test_docs.py` fails when a page is out of date.

## Containers

If you cannot install the environment, use an image: see [containers](containers.md).
