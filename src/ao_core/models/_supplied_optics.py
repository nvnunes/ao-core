"""Linear modal responses transferred from diffraction optics to supplied spots."""

import numpy as np
from astropy import units as u
from scipy.fft import fft2, fftfreq, fftshift, ifft2
from scipy.ndimage import map_coordinates

from ._centroid import _zero_offset_weights
from ._units import _quantity


class SuppliedImageModalResponse:
    """Prepare a pupil and selected modes for an incident-normalized spot.

    Amplitude has axes (y, x) and modes has axes (y, x, mode). The supplied
    mode shapes use the caller's normalization. phase_per_unit_rad gives the
    phase in radians per unit of mode amplitude at the sensing wavelength.
    Pupil and FFT sampling follow the even-grid, centred optical convention.
    ``field_crop`` is the detector window's physical angular width expressed
    in optical-image pixels; fractional widths are allowed. Detector bins
    return flux in row-major pixel order.
    """

    def __init__(
        self,
        amplitude,
        modes,
        *,
        fft_size,
        field_crop,
        detector_side,
        phase_per_unit_rad,
    ):
        amplitude, modes = np.asarray(amplitude), np.asarray(modes)
        if (
            amplitude.dtype.kind not in "fiu"
            or modes.dtype.kind not in "fiu"
            or amplitude.ndim != 2
            or amplitude.shape[0] != amplitude.shape[1]
            or amplitude.shape[0] % 2
            or not np.isfinite(amplitude).all()
            or np.any(amplitude < 0)
            or not np.any(amplitude > 0)
            or modes.ndim != 3
            or modes.shape[:2] != amplitude.shape
            or modes.shape[-1] < 1
            or not np.isfinite(modes).all()
        ):
            raise ValueError("Require an even square pupil and matching finite modes")
        crop = np.asarray(field_crop)
        if (
            any(type(value) is not int for value in (fft_size, detector_side))
            or fft_size < len(amplitude)
            or fft_size % 2
            or crop.ndim != 0
            or crop.dtype.kind not in "fiu"
            or not np.isfinite(crop)
            or crop <= 0
            or crop > fft_size
            or detector_side < 1
            or not np.isfinite(phase_per_unit_rad)
            or phase_per_unit_rad <= 0
        ):
            raise ValueError("Invalid optical sampling or phase conversion")
        amplitude, modes = (
            amplitude.astype(float, copy=False),
            modes.astype(float, copy=False),
        )
        self.nfft = fft_size
        field_crop = float(field_crop)
        aligned = field_crop % 2 == 0 and field_crop % detector_side == 0
        self.crop = int(field_crop) if aligned else field_crop
        self.detector_side = detector_side
        self.start = (fft_size - self.crop) // 2 if aligned else None
        self.block = (
            self.crop // detector_side if aligned else self.crop / detector_side
        )
        self._detector_weights = (
            None
            if aligned
            else _zero_offset_weights(fft_size, 1.0, self.block, detector_side)
        )
        self.incident_power = np.sum(amplitude**2)
        self.modes = modes.copy()
        self.phase_per_unit_rad = phase_per_unit_rad
        coordinate = np.arange(len(amplitude)) * (1 - fft_size) / fft_size
        self.field = amplitude * np.exp(
            -1j * np.pi * (coordinate[:, None] + coordinate)
        )

    def bin(self, image):
        """Integrate the last two optical image axes over the centred detector.

        Aligned pixel boundaries use exact block sums; fractional boundaries
        use the same cumulative cubic integral as ``PixelSpot``. Signed image
        derivatives are accepted. The output's last axis is detector pixels
        in row-major order; input arrays are not modified.
        """
        image = np.asarray(image)
        if image.shape[-2:] != (self.nfft, self.nfft):
            raise ValueError("Supplied image must match the optical Fourier grid")
        if self._detector_weights is not None:
            weights = self._detector_weights
            return np.einsum(
                "ai,...ij,bj->...ab", weights, image, weights, optimize=True
            ).reshape(*image.shape[:-2], self.detector_side**2)
        start, stop = self.start, self.start + self.crop
        part = image[..., start:stop, start:stop]
        side, block = self.detector_side, self.block
        return (
            part.reshape(*part.shape[:-2], side, block, side, block)
            .sum(axis=(-3, -1))
            .reshape(*part.shape[:-2], side**2)
        )

    def kernel_otfs(self):
        """Return one linear transfer kernel per mode, with zero DC response."""
        size = (self.nfft, self.nfft)
        fourier = fft2(self.field, s=size) / self.nfft
        otf = fft2(abs(fourier) ** 2 / self.incident_power)
        valid = abs(otf) > 1e-10 * abs(otf[0, 0])
        kernels = []
        for mode in np.moveaxis(self.modes, -1, 0):
            derivative = (
                fft2(self.field * (1j * self.phase_per_unit_rad * mode), s=size)
                / self.nfft
            )
            image_derivative = (
                2 * (fourier.conj() * derivative).real / self.incident_power
            )
            response = np.zeros_like(otf)
            response[valid] = fft2(image_derivative)[valid] / otf[valid]
            response[0, 0] = 0
            if abs(response).max() > 4 * self.phase_per_unit_rad * abs(mode).max():
                raise ValueError("Ill-conditioned modal optical transfer")
            kernels.append(response)
        return np.stack(kernels)

    def psf_derivatives(self, image, kernels):
        """Return incident flux and signed flux derivatives integrated by pixel.

        Supply a nonnegative incident-normalized image on the optical FFT grid
        and one transfer kernel per selected mode, as from `kernel_otfs`.
        The result has shapes (detector pixels,) and (detector pixels, modes),
        with row-major detector order.
        """
        image, kernels = np.asarray(image), np.asarray(kernels)
        if (
            image.shape != (self.nfft, self.nfft)
            or image.dtype.kind not in "fiu"
            or not np.isfinite(image).all()
            or np.any(image < 0)
        ):
            raise ValueError(
                "Supplied image must be finite and nonnegative on the optical Fourier grid"
            )
        if (
            kernels.shape != (self.modes.shape[-1], self.nfft, self.nfft)
            or not np.isfinite(kernels).all()
        ):
            raise ValueError("Supply one finite optical Fourier kernel per mode")
        otf = fft2(image)
        values = []
        for kernel in kernels:
            derivative = ifft2(otf * kernel)
            if abs(derivative.imag).max() >= 1e-10:
                raise ValueError("Optical derivative must be real")
            values.append(self.bin(derivative.real))
        return self.bin(image), np.stack(values, axis=-1)

    def image_derivatives(self, image, kernels, *, pixel_scale, optical_pixel_scale):
        """Return signed modal derivatives on the supplied image's own grid.

        Supply an incident-normalized nonnegative image with axes (y,x),
        at least three pixels per axis, and the kernels from ``kernel_otfs``.
        ``pixel_scale`` is the supplied image sampling; ``optical_pixel_scale``
        is the sampling of the diffraction calculation that produced the
        kernels. Both are scalar angular quantities per pixel. Odd, even and
        rectangular images and noninteger sampling ratios are supported.

        Optical kernels are evaluated at the image's physical spatial
        frequencies. Internal zero padding preserves its geometric centre;
        the image is neither rebinned nor renormalized. Kernels use bilinear
        frequency interpolation and zero response outside their frequency
        range. The result has shape (mode,y,x), in incident flux per image
        pixel per unit modal amplitude. Integrate it with the same detector
        geometry as the supplied image. Inputs are not modified. Invalid
        images, kernels or nonpositive scales raise ValueError.
        Floating image precision controls its FFT; integer images use float64.
        Pass float64 images for a float64/complex128 calculation. Promotion by
        float64 optical kernels
        later in the calculation cannot recover float32 FFT precision.
        """
        image, kernels = np.asarray(image), np.asarray(kernels)
        if (
            image.dtype.kind not in "fiu"
            or image.ndim != 2
            or min(image.shape) < 3
            or not np.isfinite(image).all()
            or np.any(image < 0)
        ):
            raise ValueError("Supply a finite nonnegative two-dimensional image")
        if (
            kernels.shape != (self.modes.shape[-1], self.nfft, self.nfft)
            or not np.isfinite(kernels).all()
        ):
            raise ValueError("Supply one finite optical Fourier kernel per mode")
        scales = [
            float(_quantity(value, u.mas / u.pix, name, 0).value)
            for name, value in (
                ("pixel_scale", pixel_scale),
                ("optical_pixel_scale", optical_pixel_scale),
            )
        ]
        if min(scales) <= 0:
            raise ValueError("Image and optical pixel scales must be positive")
        pixel, optical_pixel = scales
        ratio = optical_pixel / pixel
        if abs(ratio - round(ratio)) < 1e-12 * ratio:
            ratio = float(round(ratio))
        minimum = int(np.ceil(self.nfft * ratio))
        shape = np.maximum(image.shape, minimum)
        # Equal padding on each side keeps odd and even image centres intact.
        shape += (shape - image.shape) % 2
        padding = (shape - image.shape) // 2
        padded = np.pad(image, tuple((int(p), int(p)) for p in padding))
        otf = fft2(padded)
        same_grid = tuple(shape) == (self.nfft, self.nfft) and ratio == 1
        if not same_grid:
            y, x = (fftfreq(int(side)) * (self.nfft * ratio) for side in shape)
            x, y = np.meshgrid(x, y)
            coordinates = np.array([y, x]) + self.nfft // 2
            reverse = tuple((-np.arange(side)) % side for side in shape)
        selection = tuple(
            slice(int(p), int(p + side)) for p, side in zip(padding, image.shape)
        )
        derivatives = []
        for kernel in kernels:
            if not same_grid:
                kernel = map_coordinates(
                    fftshift(kernel), coordinates, order=1, mode="constant", cval=0
                )
                # Real optical images require conjugate frequency pairs,
                # including the Nyquist bin when a supplied side is even.
                kernel = (kernel + kernel[np.ix_(*reverse)].conj()) / 2
            derivative = ifft2(otf * kernel)
            if abs(derivative.imag).max() >= 1e-10:
                raise ValueError("Optical derivative must be real")
            derivatives.append(derivative.real[selection].copy())
        return np.stack(derivatives)
