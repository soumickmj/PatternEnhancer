# Tutorials

One short page per supported setting. A setting is supported when a recipe with status `tested` exists for it (see the
[support matrix](../support-matrix.md)). Recipes that only reproduce a paper are not tutorials: they are in the
[recipe list](../recipes.md).

Every page has the same three parts. First, a shrunk version of the recipe (from `docs/examples/`) that trains in seconds on
phantoms, with the real output. Second, the command for your own data. Third, what is specific to the setting.

| Setting | Page | Recipes |
| --- | --- | --- |
| MRI, Cartesian | [mri-cartesian](mri-cartesian.md) | `reconresnet-2d-varden1d30`, `fourier-pdnet-2d-cartesian-complex`, `reconresnet-2d-cartesian-multicoil`, `reconresnet-2d-fastmri-multicoil`, `reconresnet-3d-cartesian-poisson`, `reconresnet-2d-mri-denoise` |
| MRI, radial | [mri-radial](mri-radial.md) | `reconresnet-2d-radial` |
| MRI, spiral | [mri-spiral](mri-spiral.md) | `reconresnet-2d-spiral` |
| MRI, stack-of-stars 3D | [mri-stack-of-stars](mri-stack-of-stars.md) | `reconresnet-3d-stack-of-stars` |
| CT, fan beam | [ct-fan](ct-fan.md) | `pd-unet-ct-fan-sparse-view`, `pd-unet-ct-fan-limited-angle`, `pd-unet-ct-fan-limited-view`, `pd-unet-ct-fan-truncated` |
| CT, parallel beam | [ct-parallel](ct-parallel.md) | `reconresnet-ct-parallel-lowdose` |
| CT, cone beam | [ct-cone](ct-cone.md) | `pd-unet-ct-cone-sparse-view` |
| MRI super-resolution, 3D | [mri-sr](mri-sr.md) | `unet3d-sr-image-3d`, `unet3d-sr-kspace-3d`, `unet3d-sr-cross-scale` |
| Dynamic MRI super-resolution | [mri-dynamic-sr](mri-dynamic-sr.md) | `ddos-unet-dynamic-sr` |
| Photon-counting CT | [pcct](pcct.md) | the `pcct-*` recipes, `reconresnet-ct-mtf-blur` |

## Before you start

Install the package ([install](../install.md)) and run the commands from the repository root, so that the paths
`docs/examples/...` exist. The commands are explained one by one in the [quick start](../quickstart.md).

"Tested" is a statement about the code, not about the quality of a trained model. No tested recipe has been trained to
convergence on real data by this project.
