# Profile

`patternenhancer profile` measures the size and speed of one network: the number of parameters, the multiply-accumulate operations
(MACs) of one forward pass, the peak GPU memory and the time. It works on an architecture from the registry (before you train it)
or on a weight that you already have. Use it to compare models, or to check that a model fits your GPU before you start a long job.
Research use only.

```bash
patternenhancer profile --arch reconresnet --shape 1 1 256 256
```

```text
{
  "parameters": 17266452,
  "macs": 72888614912.0,
  "peak_memory_mb": null,
  "seconds": 1.1978982421569526,
  "input_shape": [1, 1, 256, 256],
  "device": "cpu"
}
```

The command prints one JSON object (here shown with the `input_shape` list on one line; the command itself prints one number per
line). The time is from a shared CPU node and is only an example.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--arch NAME` | none | An architecture name or an old `modelID` from the registry. `patternenhancer list` shows the names. |
| `--param KEY=VALUE` | none | A constructor argument of the architecture. Repeat it for several. The value is read as YAML, so `3`, `0.5`, `[8, 16]` and `true` work. Only with `--arch`. |
| `--weight ID_OR_FOLDER` | none | A weight id or the folder of a weight. Its network is loaded with the arguments stored in the weight. |
| `--shape N [N ...]` | `1 1 256 256` | The full input tensor: batch, channels, then the spatial axes. A 3D network needs five numbers, for example `1 1 16 16 16`. |
| `--device` | `cpu` | A torch device, for example `cuda:0`. |
| `--repeats` | `5` | How many timed passes follow the one warm-up pass. |

Give exactly one of `--arch` and `--weight`. With both or neither the command stops with `give exactly one of --arch and --weight`.
`--param` is ignored with `--weight`.

## What the numbers mean

| Key | Definition |
| --- | --- |
| `parameters` | The number of elements of all parameters of the network. |
| `macs` | Half of the floating-point operations that `torch.utils.flop_counter` counts in one forward pass. It counts convolutions and matrix products only. Activations, normalisation and resampling are not counted. |
| `peak_memory_mb` | `torch.cuda.max_memory_allocated`, in MiB, after the peak counter is reset. It includes the weights and the input, which are already on the GPU. `null` on a CPU. |
| `seconds` | The median time of one forward pass over `--repeats` passes, after one warm-up pass. On a GPU the clock waits for the GPU to finish. |
| `input_shape`, `device` | What you asked for. |

The input is a tensor of zeros, so the numbers do not depend on the data. The time does depend on the machine and on what else
runs on it.

A small weight on a GPU, with a weight trained on phantoms, as in the [quick start](../quickstart.md#train):

```bash
patternenhancer profile --weight my-weight --shape 1 1 32 32 --device cuda:0 --repeats 3
```

```text
{
  "parameters": 7959,
  "macs": 991232.0,
  "peak_memory_mb": 0.1201171875,
  "seconds": 0.0009797797538340092,
  "input_shape": [1, 1, 32, 32],
  "device": "cuda:0"
}
```

`my-weight` is a very small network trained for 6 epochs on phantoms. The same network built from the registry gives the same
counts: `profile --arch reconresnet --param res_blocks=1 --param starting_nfeatures=4 --shape 1 1 32 32` reports 7959 parameters and
991232 MACs.

Another example, a 3D network built from the registry (a small U-Net, 16 x 16 x 16 voxels):

```bash
patternenhancer profile --arch unet3d --param wf=2 --param depth=3 --shape 1 1 16 16 16
```

```text
{
  "parameters": 21357,
  "macs": 12378112.0,
  "peak_memory_mb": null,
  "seconds": 0.00441661337390542,
  "input_shape": [1, 1, 16, 16, 16],
  "device": "cpu"
}
```

## Limits

- **Only the network is profiled.** The operator (FFT, NUFFT, projector), data consistency, patching, normalisation and file
  reading are not in the numbers. The cost of a whole `infer` run is larger: see [infer](infer.md) and
  [uncertainty](uncertainty.md) (several runs).
- **The default shape is a 2D image of 256 x 256.** If you do not give `--shape` for a 3D network the command fails. The shape
  must also have the right number of channels. A network with a second input (a prior) takes it as a second channel, so
  `ddos-unet` needs `--shape 1 2 8 16 16`; with `1 1 8 16 16` PyTorch reports that it expected 2 channels.
- **Networks that need measurements cannot be profiled.** The primal-dual and Fourier networks (`pd-net`, `pd-unet`,
  `fourier-pdnet`, ...) take `y` and the operator as extra arguments of `forward`. `profile --weight` of such a weight stops with
  `PrimalDualNetwork.forward() missing 2 required positional arguments: 'y' and 'physics'`. Estimate their size from the parameters
  and compare on speed with a real `infer` run instead.
- **Complex input.** The shape describes a real tensor. A network that wants complex input is not covered.
- **Memory is the allocation peak of PyTorch**, not what `nvidia-smi` shows. The CUDA context and cached blocks are not in it.
  Training needs several times more than a forward pass (gradients, optimiser state, activations).
- **A wrong name** gives a `KeyError` that lists every known architecture. A device that does not exist (`cuda:7` on a node with one
  GPU) gives the CUDA error `invalid device ordinal`.
- The `parameters` of a weight made with `finetune --method lora` (or another adapter) are those of the merged network, because
  `profile --weight` loads the weight the same way as `infer`: the adapter is merged into its parent.

## Combine with other commands

- `patternenhancer list` shows which architectures fit a setting; profile them before you choose a recipe for `train`.
- Profile with the patch size that you will use in `infer --patch`, not with the whole volume, to see the memory of one patch.
- [Architectures](models.md) describes what each network takes as input.
