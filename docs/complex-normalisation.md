# Normalisation in the complex k-space networks

Why `dualspace-resnet` differs from the original code, and `ksp-reconresnet` does not. Experiment of 15 December 2026.

## The problem

The real ReconResNet normalises after every convolution (instance normalisation). Its complex version in NCC1701 has `nn.Identity` in
those places, with the note "TODO: complex InstanceNorm": the layer did not exist. With the original layers the k-space network's output
grows without limit, the image network behind it saturates to a constant, and the gradient becomes NaN. No publication and no weight of
`dualspace-resnet` is known, so changing it changes no published result. `complex_norm: none` gives the original back.

## The comparison

Full-size networks (14 blocks, 64 features), 1D variable density 30 %, IXI T1 (3T), slices 60 to 90, batch size 1, 600 steps, 3 seeds. The arms
and the decision rule were written down before the runs. Mean over seeds on 60 validation slices; the zero-filled input has 27.9 dB, SSIM 0.655.

| Normalisation | dualspace-resnet | ksp-reconresnet |
| --- | --- | --- |
| none (original) | NaN in 3 of 3 (steps 18 to 58) | 19.5 dB, 0.27 |
| none, gradient clipping at 1 | NaN in 3 of 3 (steps 25 to 101) | 22.2 dB, 0.35 |
| complex batch normalisation | 20.3 dB, 0.48 | 16.0 dB, 0.33 |
| complex instance normalisation, whitened | 20.3 dB, 0.48 | 16.0 dB, 0.33 |
| division by the RMS magnitude (`rms`) | **26.1 dB, 0.76** | 14.5 dB, 0.28 (an empty image) |

On 10 test subjects `rms` gives `dualspace-resnet` 26.0 dB after 600 steps (batch normalisation 20.2) and 29.9 dB, SSIM 0.858, after 3000 steps
(one seed; input 27.6 dB, 0.656).

## The decision

- `dualspace-resnet` uses `rms`. The layer divides by one real number per sample and channel. It leaves the phase and the relative size of
  the k-space samples alone; the whitened versions also subtract the mean and mix real and imaginary parts. That this is *why* they do worse is
  our reading, not something the experiment shows.
- `ksp-reconresnet` keeps the original layers. The pre-written rule averaged both models and would have picked `rms` here too, where it
  fails. We departed from the rule for that reason.
- Exploratory, after seeing the results: letting `ksp-reconresnet` predict only the missing samples (`under_replace: true`, an option of the
  original) gives 27.8 dB, SSIM 0.632, with the original layers: far better than without, but about the same as the input. It does not rescue the
  normalised versions (14.5 and 17.2 dB), so a missing path for the amplitudes is not the whole explanation.

Limits: one mask, one data set, short training. It compares trainability, not final quality.
