# Fine-tune, chain and trace weights

Research use only. Not a medical device.

This page covers the three commands that make new weights from existing ones: `patternenhancer finetune` (adapt one weight to new
data or a new setting), `patternenhancer chain` (several training stages, each starting from the result of the one before) and
`patternenhancer lineage` (list the ancestors of a weight). It explains every fine-tuning method, what each one trains and when to
choose it, how adapters are stored and merged, how to describe a network that is not exactly the parent's, the chain file, and how
licences pass from parent to child.

Everything below was run on a small ReconResNet (7 959 parameters) with phantoms. The numbers of trainable
parameters are for that network. They show how the methods differ in size, not how well
they work.

## The shortest way

```bash
patternenhancer finetune --weight my-weight --config my-recipe.yaml --trainer.max_epochs=2 \
    --method lora --rank 2 --method-args layers=[resblocks] --output ft_lora --id reconresnet/demo-lora
```

```text
`Trainer.fit` stopped: `max_epochs=2` reached.
lora: trains 640 parameters, the network has 7959
reconresnet/demo-lora: ft_lora
```

`--weight` is the parent (a folder, or an id from `patternenhancer list`). `--config` is the recipe of the **new** setting or data
(a recipe name or a file). The output folder is a normal [weight folder](train.md#output-folder): `infer` can use it at once. Its
card names the parent and the method:

```text
  id: reconresnet/demo-lora
  ...
  parent: reconresnet/my-weight@151d6aff4b4a
  method: lora
```

Most of this page uses `my-weight` and `my-recipe.yaml` of the [worked example](train.md#worked-example-from-nifti-files-to-a-weight).

## What `finetune` does

1. It loads the parent. Its architecture and `arch_args` replace those of the recipe, and so do its `norm`, `window` and
   `representation`, unless you set them on the command line.
2. It builds the new training from the recipe: the operator, pattern, noise, loss, learning rate and data of `--config`, with your
   command-line overrides on top.
3. It copies the parent's weights into the network, and freezes everything the method does not train.
4. It trains, and writes a weight folder with the merged weights, a card, and (with `--keep-adapter`) the adapter alone.

What comes from where:

| Item | Comes from |
| --- | --- |
| `arch`, `arch_args` | The parent. The command line cannot change them: use `--adapt` ([below](#adapt-a-parent-that-is-not-exactly-the-same-network)) |
| `norm`, `window`, `representation` | The parent, because the weights were trained for that view of the data. `--model.norm=...` on the command line wins. When `--adapt` changes `in_channels`, `representation` comes from the recipe |
| `physics`, `pattern`, `noise`, `loss`, `lr`, `scheduler`, `data`, `trainer` | The recipe, and your overrides |
| `setting` of the card | The recipe's `recipe.setting` (the parent's, if the recipe has none) |

Overrides use the same syntax as in [train](train.md#change-any-option): `--trainer.max_epochs=5`, `--model.lr=1e-5`,
`--data.train='{...}'`. A fine-tuning run resumes like a training run if you repeat the command, and refuses an output folder
that holds a finished weight.

## Options of `finetune`

| Option | Default | Meaning |
| --- | --- | --- |
| `--weight` | required | Parent: folder, id, `id@<12 characters of the hash>`, or `hf://repo@revision` |
| `--config` | required | Recipe name or YAML file of the new setting |
| `--method` | `full` | One of `full`, `partial`, `norm`, `lora`, `dora`, `ia3`, `loha`, `lokr`, `oft`, `self-supervised` |
| `--rank` | method's default | Rank of `lora`, `dora`, `loha`, `lokr` (default 8), and `oft` |
| `--method-args` | none | `KEY=VALUE` pairs, values read as YAML: `layers=[resblocks]`, `alpha=16`, `conv_transpose=train`, `share_iterations=true`, `train=[finalconv.1]` |
| `--adapt` | none | YAML file for a parent that is not exactly the network ([below](#adapt-a-parent-that-is-not-exactly-the-same-network)) |
| `--output` | required | Folder of the new weight |
| `--id` | `<arch>/<output folder name>` | Id of the new weight. It must differ from the parent's |
| `--keep-adapter` | off | Also write the adapter alone to `<output>/adapter` |

Any other option goes to LightningCLI. For all options see the [CLI reference](../cli-reference.md).

## The methods

All methods start from the parent's weights: before the first step, the output of the network is the same as the parent's. They
differ in what they are allowed to change.

| Method | What it trains | Trainable parameters in the test network | Options |
| --- | --- | --- | --- |
| `full` | Every parameter | 7 959 of 7 959 | none |
| `partial` | The layers you name | 4 641 (`layers=[resblocks]`) | `layers` (required) |
| `norm` | Normalisation layers, every bias, PReLU slopes, modReLU thresholds and the `diff_weight` step sizes of primal-dual networks | 79 | none |
| `lora` | Low-rank update `B A` added to each convolution kernel | 640 (`rank 2`, `layers=[resblocks]`); 5 616 (default rank 8, all layers) | `rank`, `alpha`, `layers`, `share_iterations`, `conv_transpose`, `train` |
| `dora` | LoRA with the size of each kernel trained as a separate magnitude | 1 465 (`rank 2`, all layers) | as `lora` |
| `ia3` | A learned scale per channel | 61 | `layers`, `conv_transpose`, `train`; no `rank`, no `alpha` |
| `loha` | Hadamard product of two low-rank matrices | 2 808 (`rank 2`) | as `lora` |
| `lokr` | Kronecker product of two small matrices | 748 (`rank 2`) | as `lora` |
| `oft` | An orthogonal transformation of each kernel, in blocks | 10 752 (default) | `rank`; no `alpha` |
| `self-supervised` | Every parameter, with a loss that needs no ground truth | 8 352 (with two-channel in and out) | see [self-supervised](self-supervised.md) |

The `oft` count is larger than the network, because it is the size of the adapter. With `self-supervised` the network itself is larger than
its parent here: the first and last layers were replaced by layers with two channels.

### Which method to choose

This is guidance from what each method can change, not a benchmark: their accuracy has not been compared.

- **Same task, a bit of new data** (another scanner, another contrast of the same anatomy): start with `norm` or `ia3` (a few
  parameters), then `lora` or `dora`. A small number of trainable parameters limits what the network can forget.
- **A larger shift** (another sampling pattern, another acceleration, more data): `lora` with a higher rank, `partial` on the
  blocks you think matter, or `full`.
- **A new task, new input channels, 3D from 2D**: `full`, and an `--adapt` file.
- **No ground truth in the new data**: `self-supervised`.
- **You want to keep several variants of one parent**: `lora`, `dora` or any adapter, with `--keep-adapter`, so that each
  variant is a small file next to the same parent ([below](#adapters-merging-and-storage)).

### Where the adapters go

| Layer type | `lora`, `dora`, `ia3` | `loha`, `lokr`, `oft` |
| --- | --- | --- |
| `Conv2d` | yes | yes |
| `Conv3d` | yes | no |
| Complex convolution (`torch.cfloat` weights) | `lora` only | no |
| Transposed convolution | not covered | not covered |
| Grouped convolution | not for `lora`, `dora` (they cannot be merged) | |

An unsupported combination stops before training, and the message names the layer, for example for DoRA on a complex network:

```text
ValueError: primal_blocks.0.layers.0.conv is a complex convolution: use lora (with rank and alpha only), norm, partial or full
```

Complex convolutions get a low-rank update of their own (`Engineering/peft/complex_lora.py`), because the Hugging Face PEFT library
does not cover them. It works with any stride and padding. Transposed convolutions are kept frozen (`conv_transpose: freeze`, the
default), or trained fully with `conv_transpose=train`. `lora` with rank 2 on a test network:

```text
lora, rank 2, conv_transpose=freeze (default), layers=[resblocks]      640
lora, rank 2, conv_transpose=train, all layers                        2 856
```

### Options of the adapter methods

| Option | Default | Meaning |
| --- | --- | --- |
| `rank` (`--rank`) | `8` | Rank of the update. `oft`: number of blocks |
| `alpha` | the rank | Scale of the update is `alpha / rank`, so the default has scale 1. Not for `ia3` and `oft` |
| `layers` | all convolutions | Names (prefixes) of the layers that get an adapter. A name that does not exist stops with `no layer named x in ReconResNet` |
| `train` | none | Layers (prefixes) that are trained fully, in addition to the adapters. Layers that `--adapt` re-initialises are always trained |
| `conv_transpose` | `freeze` | `freeze` or `train`: what to do with transposed convolutions, which no adapter covers |
| `share_iterations` | `false` | For unrolled networks with `primal_blocks` or `dual_blocks`: one set of adapters for all iterations instead of one per iteration. DoRA magnitudes stay separate |
| other keys | | Passed to the PEFT configuration class of the method |

Layer names are the names of the modules of the network, such as `resblocks`, `intialConv.1` or `finalconv.1` for ReconResNet
(`intialConv` is the real name in the code). `share_iterations` on a network without such blocks stops with
`share_iterations needs several primal_blocks or dual_blocks; ReconResNet has none`. On the complex `fourier-pdnet` (3 iterations)
a rank-2 LoRA trained 8 442 of 75 996 parameters, and 2 814 with `share_iterations`.

Common errors:

```text
ValueError: partial needs `layers`
ValueError: norm has no option layers
ValueError: ia3 has no rank
ValueError: oft has no alpha
ValueError: conv_transpose='oops' is not 'freeze' or 'train'
ValueError: unknown method 'prompt'; known: full, partial, norm, lora, dora, ia3, loha, lokr, oft
```

(`--method` on the command line stops earlier, with `invalid choice`.)

## Adapters, merging and storage

Whatever the method, `--output` holds the **merged** weight: the adapter's update is added to the kernels, and the file is the
state dict of the plain architecture. `infer` needs no adapter code and no PEFT library. The id of the new weight is yours
(`--id`), and the card has `parent` and `method`.

`--keep-adapter` also writes the adapter alone, to `<output>/adapter`. It is a weight folder of its own:

| File | Content |
| --- | --- |
| `model.safetensors` | The trainable parameters and the buffers (running statistics) only |
| `config.json` | The engine's arguments, plus `adapter: {method: ..., adapt: ...}`. For the example: `{'method': {'type': 'lora', 'layers': ['resblocks'], 'rank': 2}, 'adapt': {}}` |
| `README.md` | A card with id `<id>-adapter` and the same parent as the merged weight |

```bash
patternenhancer finetune --weight my-weight --config my-recipe.yaml --method lora --rank 2 \
    --method-args layers=[resblocks] --keep-adapter --id reconresnet/demo-lora --output ft_lora
```

```text
ft_lora/model.safetensors            33 764 bytes   the merged weight
ft_lora/adapter/model.safetensors     3 016 bytes   the adapter alone
```

`infer` and `lineage` accept the adapter folder: `infer` builds the parent, applies the adapter and merges it. The parent must be
findable: next to the adapter's folder (the folder above it, or one level higher), in a folder of
`PATTERNENHANCER_WEIGHTS_PATH`, or in the Hugging Face lock file. The two routes gave the same image on the phantom:

```bash
patternenhancer infer --weight ft_lora --input sim/subj05.h5 --output rec_lora.nii.gz
patternenhancer infer --weight ft_lora/adapter --input sim/subj05.h5 --output rec_adapter.nii.gz
```

```text
maximum absolute difference of the two images: 1.19e-07
```

`--keep-adapter` is refused for `full` and `self-supervised`, which have no adapter:
`ValueError: full fine-tuning has no adapter to keep`.

A fine-tuned weight is not a patch on the parent in the sense that the parent can be deleted: the merged folder is complete.
Only the adapter folder needs its parent.

## Adapt a parent that is not exactly the same network

The recipe's own `arch_args` never replace the parent's. When the new network differs (another number of input channels, a new
output head, 3D instead of 2D), give `--adapt` a YAML file. The key `adapt:` is optional.

```yaml
adapt:
  arch_args: {in_channels: 2, out_channels: 2, out_act: null}   # changes to the parent's arch_args
  reinit: [intialConv.1, finalconv.1]                          # layers that start afresh
  inflate: centre                                              # mean or centre: 2D kernels to 3D
```

| Key | Meaning |
| --- | --- |
| `arch_args` | Merged over the parent's `arch_args`. Only these keys change |
| `reinit` | Layers (prefixes) that keep their fresh initialisation instead of the parent's weights. They are trained fully, whatever the method |
| `inflate` | `mean` or `centre`: where the network has a 3D convolution and the parent a 2D kernel, copy the kernel along the depth axis. `centre` puts it in the middle plane with zeros around, so the 3D network starts as the 2D one applied slice by slice. `mean` divides it by the depth, which is exact away from the borders |

Any other key stops with `unknown key x in the adapt block`.

If the networks differ and you did not say how, the command lists every tensor that does not fit, before training:

```bash
patternenhancer finetune --weight my-weight --config my-recipe.yaml --adapt adapt_bad.yaml --output ft_bad   # in_channels: 2 only
```

```text
ValueError: the parent does not fit; name these layers under `reinit` in the adapt block, or change its arch_args:
  intialConv.1.weight: parent (4, 1, 7, 7), network (4, 2, 7, 7)
```

Two examples.

**Magnitude to complex** (two channels in and out): the file above, with `reinit` of the first and last layer. Used with
`--method self-supervised` on the [self-supervised page](self-supervised.md#example-2-self-supervised-fine-tuning), where the
result was `self-supervised: trains 8352 parameters, the network has 8352`.

**2D to 3D**: the 2D `my-weight` into a small 3D recipe (`docs/examples/reconresnet-3d-cartesian-poisson.yaml`, phantoms).

```yaml
# adapt3d.yaml
adapt:
  arch_args: {is3D: true}
  inflate: centre
```

```bash
patternenhancer finetune --weight my-weight --config docs/examples/reconresnet-3d-cartesian-poisson.yaml \
    --adapt adapt3d.yaml --method full --output ft3d
```

```text
`Trainer.fit` stopped: `max_epochs=6` reached.
full: trains 25287 parameters, the network has 25287
reconresnet/ft3d: ft3d
```

The 3D network has more parameters than the 2D parent (25 287 against 7 959). `inflate` copies 2D kernels. Layers that exist only in 3D need `reinit`.

## Chains

`patternenhancer chain` runs several training stages in order. Every stage after the first starts from the weight of the stage before.
Use it for staged recipes (pretrain, then adapt to a scanner, then adapt to a patient group) that you want to repeat exactly.

```bash
patternenhancer chain --config chain.yaml --output chain1
```

### The chain file

```yaml
# chain.yaml
chain:
  - init: my-weight                       # optional: start from an existing weight
  - stage: finetune
    config: my-recipe.yaml                # recipe name or file
    method: {type: lora, rank: 2, layers: [resblocks]}
    id: reconresnet/chain-lora
  - stage: finetune
    config: my-recipe.yaml
    method: norm
    data: {val: null}                     # data.val=null for this stage
```

The list `chain` has one entry per stage. Keys of a stage:

| Key | Meaning |
| --- | --- |
| `stage` | `train` or `finetune`. With a first entry `init: <weight>`, every stage is `finetune`. Without `init`, the first stage is `train`, from scratch, and the others are `finetune` |
| `config` | Recipe name or file of this stage |
| `setting` | Instead of `config`: the one recipe that fits this setting (for this architecture, if the chain has a parent). With none, or several, it stops: `N recipes fit {...} (names): name one with config` |
| `data` | Replaces entries of `data` for this stage: a mapping such as `{train: {...}, val: {...}}`, or the name of a YAML file with such a mapping, read relative to the chain file |
| `method` | A name or a mapping `{type: ..., rank: ..., ...}`. `norm-tuning` is read as `norm`. Default `full` |
| `adapt` | The adapt block of the stage |
| `overrides` | A list of LightningCLI arguments for this stage, such as `["--trainer.max_epochs=1"]` |
| `id` | The id of the stage's weight. Default `<output folder name>-<NN>-<stage>` |
| `keep_adapter` | `true`: also write `<stage folder>/adapter` |

A stage without `config` or `setting` reuses the recipe of the stage before. Options on the `chain` command line go to every
stage. The whole file is checked before anything runs: an unknown key, an unknown method, a first stage of the wrong kind or
a recipe that cannot be found stops it at once, and the output folder is not created. Messages (two of them run, the others read from the code):

```text
stage 1 is 'finetune': a chain starts with `init: <weight>` or `stage: train`, and goes on with `stage: finetune`
stage 1: unknown key epochs
the first stage needs `config` or `setting`
stage 2: unknown method 'prompt'; known: full, partial, norm, lora, dora, ia3, loha, lokr, oft, self-supervised
```

### What a chain writes

```text
chain1/
  01-finetune/      a weight folder (id reconresnet/chain-lora)
  02-finetune/      a weight folder (id reconresnet/chain1-02-finetune)
```

Each folder has `run/stage.json`, which records what the stage was made of. The chain prints one line per stage:

```text
lora: trains 640 parameters, the network has 7959
`Trainer.fit` stopped: `max_epochs=3` reached.
reconresnet/chain-lora: <full path>/chain1/01-finetune
norm: trains 79 parameters, the network has 7959
`Trainer.fit` stopped: `max_epochs=3` reached.
reconresnet/chain1-02-finetune: <full path>/chain1/02-finetune
```

### A chain that starts from scratch, and a repeat

```yaml
# chain2.yaml
chain:
  - stage: train
    config: my-recipe.yaml
    overrides: ["--trainer.max_epochs=1"]
  - stage: finetune
    config: my-recipe.yaml
    method: {type: lora, rank: 2}
    overrides: ["--trainer.max_epochs=1"]
```

Run the same command a second time:

```bash
patternenhancer chain --config chain2.yaml --output chain2
```

```text
01-train: finished before, skipped
02-finetune: finished before, skipped
```

A stage that has `model.safetensors` is skipped. An interrupted stage continues from its checkpoint. If you change the chain
file or the recipe of a stage that was started (here the rank 2 became 3), the command stops instead of mixing two things:

```text
01-train: finished before, skipped
<full path>/chain2/02-finetune was started with another config or parent (<full path>/chain2/02-finetune/run/stage.json): choose another --output, or remove this stage and the later ones
```

What the check compares: the stage's arguments, the hash of its recipe file and the hash of the parent weight. The data files are
not compared.

## Lineage

`patternenhancer lineage <weight>` prints the weight and its ancestors, newest first, one line each: `id  [method]  data`.

```bash
patternenhancer lineage chain1/02-finetune
```

```text
reconresnet/chain1-02-finetune  [norm]  slices(root=train)
reconresnet/chain-lora  [lora]  slices(root=train)
reconresnet/my-weight  [scratch]  slices(root=train)
```

The same for an adapter folder, and for a self-supervised child:

```text
$ patternenhancer lineage ft_lora/adapter
reconresnet/demo-lora-adapter  [lora]  slices(root=train)
reconresnet/my-weight  [scratch]  slices(root=train)

$ patternenhancer lineage ft_ssl
reconresnet/demo-ssl  [self-supervised]  measurements(root=train)
reconresnet/my-weight  [scratch]  slices(root=train)
```

`[scratch]` marks a weight trained from nothing. A weight that comes from outside (a converted checkpoint) shows its method as
`unknown method` if the card has none.

How the parent is found: the card's `parent` is `<id>@<12 characters of the SHA-256>`. `lineage` looks next to the weight's folder
(the stages of a chain are siblings), then in the folders of `PATTERNENHANCER_WEIGHTS_PATH`, the download cache and the lock file.
If the parent is not there:

```text
KeyError: "unknown weight 'no-such-weight': see `patternenhancer list`, give its folder, or add the folder that holds it to PATTERNENHANCER_WEIGHTS_PATH"
```

and if the id is there with another hash, `ValueError: <id> is here, but not the version with hash <hash>`. If several folders have
the same id with different weights, the command warns and names the hashes. Give `id@<hash>` or the folder to choose. A weight that
would be its own ancestor stops with `is its own ancestor`. `finetune` and `infer` also fail if the folder has been changed after it was written, because every weight they load is
checked against the hash on its card (`model.safetensors has hash ..., expected ...`). `lineage` only reads cards and does not check.

## Licences

The card of a fine-tuned weight copies the `licence` of its parent. Terms such as ShareAlike or non-commercial use therefore pass
on to every child. A weight trained from scratch has no licence on its card until you write one. Example: a weight with
`licence: CC-BY-SA-4.0` on its card, its child and its grandchild:

```text
lic_child/README.md        licence: CC-BY-SA-4.0     parent: reconresnet/my-weight@151d6aff4b4a
lic_grandchild/README.md   licence: CC-BY-SA-4.0     parent: reconresnet/lic_child@9d695979fefb
```

and the first lines of the card carry the same terms for the Hugging Face page (`license: cc-by-sa-4.0`; `license: other` when the
parent had none). `infer` writes the licence into the JSON next to every result.

!!! warning
    The inherited licence is a copy, not a check. If your new data have stricter terms (for example no commercial use), the
    stricter terms count, and you must edit the card yourself. Nobody has settled whether a trained network is an adaptation of its
    training data, and the project takes the careful side: see [licensing](../licensing.md) and [patient data](../patient-data.md).

## Errors and what to do

| Message | Cause and remedy |
| --- | --- |
| `unknown weight 'x': see ...` | The parent is not on disk. Give its folder, or put its folder on `PATTERNENHANCER_WEIGHTS_PATH` |
| `the new weight needs another id than its parent <id>` | `--id` (or the output folder name) equals the parent's id. Choose another |
| `the parent does not fit; name these layers under reinit ...` | The networks differ. Add `--adapt` with `arch_args` and `reinit` |
| `<layer> keeps its real and imaginary weights apart: build the network with complex_weights=True` | A complex network built with separate real and imaginary parts cannot get adapters |
| `no layer named x in <Net>` | A name in `layers`, `train` or `reinit` does not exist. Check `net.named_modules()` |
| `method <kind> leaves nothing to train in <Net>` | The method trains nothing in this network, for example `norm` on a network without normalisation or biases |
| `<output> already holds a finished weight` | Choose a new `--output` |
| `the training diverged, ... is not finite: no weight was written` | Lower `--model.lr` |

## Limits

- The numbers of trainable parameters are for a tiny test network. In larger networks the shares are different.
- The methods have not been compared by accuracy, and the examples use phantoms, not real data.
- No adapter covers transposed convolutions; they are frozen or trained fully.
- A chain stage from a weight that is not on the machine needs it downloaded (`hf://...` or an id of the lock file), and downloads
  are off with `HF_HUB_OFFLINE=1`; see [weights](../weights.md).
- `lora` and the others were run on real-valued 2D networks here and on a complex network only through the method call
  (`apply_method`), not through `finetune`.
