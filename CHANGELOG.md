# Changelog

All notable changes to this project are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
The project uses semantic versioning once it reaches 1.0.0; until then, any minor version can change an interface.

## [0.1.0] - 2026-12-17

First release.

### Added

- The `patternenhancer` command with `list`, `lineage`, `train`, `infer`, `evaluate`, `profile`, `finetune`, `chain`, `weights`,
  `simulate`, `launch`, `gui`, `explain`, `cohort` and `pcct`.
- A registry of architectures, weight cards, recipes and settings, found automatically from the folder layout.
- 27 weights from the NCC1701 line (ReconResNet 2D for IXI and the DS6 7T MRA data, and a 3D UNet for CHAOS), locked to their
  original public Hugging Face repositories with SHA-256 hashes and converted to `safetensors` on download.
- Operators for Cartesian, multi-coil, non-uniform (radial, spiral, stack-of-stars) and sinogram-domain MRI; parallel-beam,
  fan-beam and cone-beam CT; and super-resolution degradations.
- Simulation with noise and without the inverse crime, with built-in checks (adjointness, sampling fraction, scaling).
- Training and fine-tuning with full, partial, norm, LoRA, DoRA, IA3, LoHa, LoKr, OFT and self-supervised methods, and training chains with lineage.
- Launchers for SLURM, PBS, LSF and bash; Apptainer and Docker definitions for a `slim` and a `full` image.
- The name PatternEnhancer (successor of NCC1701).
- Documentation site for Read the Docs with a page for every feature and a generated command reference, data cards, a reproduction table (`Cargo/reproduction.yaml`), NOTICE and CITATION.cff.

### Known gaps

See [docs/limitations.md](docs/limitations.md). Not done: FIRE adapter, 3D Slicer extension, metal artefact simulation,
helical CT.

### Changed from the original repositories

- Weights carry the licence of their training data instead of Apache-2.0 for all ([licensing](docs/licensing.md)).
- `dualspace-resnet` normalises its complex layers (`complex_norm: rms`); the original trained to NaN.
- `simulate` makes motion-corrupted pairs.

### Fixed before the release

- Coil maps estimated on a GPU were wrong in some pixels (cuSOLVER); the eigenvectors are now computed on the CPU.
- `infer` on `.h5` samples of cross-scale super-resolution models.
- Two-channel fine-tuning of a magnitude weight, nested names in `--deidentify`, `evaluate --compare` on mixed depths.
