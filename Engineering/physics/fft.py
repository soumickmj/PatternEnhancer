"""The only FFT helpers: centred and orthonormal. `sinc_resize` replaces tricorder/torchcomplex Fourier resampling."""
import torch


def fftc(x, dim=(-2, -1)):
    return torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(x, dim=dim), dim=dim, norm="ortho"), dim=dim)


def ifftc(x, dim=(-2, -1)):
    return torch.fft.fftshift(torch.fft.ifftn(torch.fft.ifftshift(x, dim=dim), dim=dim, norm="ortho"), dim=dim)


def centre_crop(x, size, dim=(-2, -1)):
    """Crop so that the centre sample N//2 stays the centre sample."""
    for d, n in zip(dim, size, strict=True):
        x = x.narrow(d, x.shape[d] // 2 - n // 2, n)
    return x


def centre_pad(x, size, dim=(-2, -1)):
    """Adjoint of `centre_crop`: zero-fill around the centre."""
    shape = list(x.shape)
    for d, n in zip(dim, size, strict=True):
        shape[d] = n
    out = x.new_zeros(shape)
    centre_crop(out, [x.shape[d] for d in dim], dim).copy_(x)
    return out


def sinc_resize(x, size):
    """Fourier resampling of the spatial axes to `size`, keeping intensities (same result as scipy.signal.resample)."""
    for axis, new in enumerate(size, start=2):
        old = x.shape[axis]
        if new == old:
            continue
        spectrum = torch.fft.fft(x, dim=axis)
        n = min(new, old)
        half = n // 2 + 1
        out = spectrum.new_zeros(*x.shape[:axis], new, *x.shape[axis + 1:])
        out.narrow(axis, 0, half).copy_(spectrum.narrow(axis, 0, half))
        if n > 2:
            tail = (n - 1) // 2
            out.narrow(axis, new - tail, tail).copy_(spectrum.narrow(axis, old - tail, tail))
        if n % 2 == 0:  # the unpaired Nyquist bin
            nyquist = out.narrow(axis, n // 2, 1)
            if new < old:
                nyquist += spectrum.narrow(axis, old - n // 2, 1)
            else:
                nyquist *= 0.5
                out.narrow(axis, new - n // 2, 1).copy_(nyquist)
        y = torch.fft.ifft(out, dim=axis) * (new / old)
        x = y if x.is_complex() else y.real
    return x


def resize(x, size, mode):
    """Interpolate to `size`; `mode` is "sinc" or any torch.nn.functional.interpolate mode. Complex is handled per part."""
    size = tuple(size)
    if tuple(x.shape[2:]) == size:
        return x
    if mode == "sinc":
        return sinc_resize(x, size)
    if x.is_complex():
        return torch.complex(resize(x.real, size, mode), resize(x.imag, size, mode))
    return torch.nn.functional.interpolate(x, size=size, mode=mode)
