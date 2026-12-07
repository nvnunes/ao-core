"""Square lenslet measurements and least-squares Gaussian mirror commands.

The finite-cell estimator and mirror fit follow the project-authored P3
finiteAperture, finiteActuator and mirrorSurface work (ab39298, 8909b96,
ddfa46b). The calculation takes resolved AO Core geometry and spectra.
"""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import fft, linalg, ndimage, special
from scipy.signal import CZT
from scipy.sparse import csr_matrix

from .._lag_transfer import cubic_stencil
from ..atmosphere import von_karman_spectrum


def fourier_sum(spectrum, spacing, start, step, size):
    """Evaluate a centred spectrum on a translated Cartesian lattice.

    Use P3's rectangular products for small output grids. The products and
    the chirp Z-transform evaluate the same finite Fourier sum.
    See Eqs. (7a)–(7c) for the chirp Z-transform sampling grid.
    [Rabiner et al. (1969)](https://web.ece.ucsb.edu/Faculty/Rabiner/ece259/Reprints/015_czt.pdf)
    """
    count = spectrum.shape[-1]
    modes = np.arange(count) - count // 2
    if count >= 4 * size:
        frequency = modes * spacing
        positions = np.asarray(start)[:, None] + np.arange(size) * step
        transform = np.exp(2j * np.pi * positions[..., None] * frequency)
        return (transform[0] @ spectrum) @ transform[1].T

    output = spectrum * np.exp(2j * np.pi * spacing * start[0] * modes)[:, None]
    output *= np.exp(2j * np.pi * spacing * start[1] * modes)
    transform = CZT(count, m=size, w=np.exp(2j * np.pi * spacing * step))
    output = transform(transform(output, axis=-2), axis=-1)
    phase = np.exp(-2j * np.pi * spacing * step * (count // 2) * np.arange(size))
    return output * phase[:, None] * phase


def fold_spectrum(spectrum, side):
    indices = (np.arange(spectrum.shape[-1]) - spectrum.shape[-1] // 2) % side
    folded = np.zeros((side, side), dtype=spectrum.dtype)
    np.add.at(folded, (indices[:, None], indices[None, :]), spectrum)
    return folded


def covariance_kernel(spectrum, side):
    return (fft.ifft2(fold_spectrum(spectrum, side)) * side**2).real


def cubic_spline_prefilter(modes, side):
    """Undo the periodic cubic spline's sampled [1, 4, 1]/6 response."""
    return 3 / (2 + np.cos(2 * np.pi * modes / side))


def piston_filter(diameter, radial_frequency):
    """Return the piston-rejection power factor for a circular aperture.

    See the single-aperture limit following Eq. (24). [Plantet et al. (2022)](https://arxiv.org/pdf/2209.00931)
    """
    argument = np.pi * diameter * radial_frequency
    amplitude = np.ones_like(argument)
    np.divide(2 * special.j1(argument), argument, out=amplitude, where=argument != 0)
    return 1 - amplitude**2


def footprint_shift(height, cone_scale, direction, offset):
    return height * direction + cone_scale * offset


def lenslet_gradient(fx, fy, pitch, cone_scale):
    """Complex x/y slope of a plane wave averaged over the square lenslet.

    See the spatial gradient and square-cell averaging factors in
    Eq. (10). [Correia & Teixeira (2014)](https://arxiv.org/pdf/1410.6055)
    """
    x, y = cone_scale * fx, cone_scale * fy
    transfer = 2j * np.pi * np.sinc(pitch * x) * np.sinc(pitch * y)
    return np.stack((x * transfer, y * transfer))


def gaussian_basis(points, centres, width):
    separation = (points[:, None, :] - centres[None, :, :]) * width
    return np.exp(-np.sum(separation**2, axis=-1))


def gaussian_slopes(cells, centres, width, pitch, offsets):
    """Square-cell averages of the two derivatives of each Gaussian."""
    blocks = []
    for offset in offsets:
        delta = (cells[:, None] + offset - centres) * width
        left, right = delta - pitch * width / 2, delta + pitch * width / 2
        mean = (
            (special.erf(right) - special.erf(left))
            * np.sqrt(np.pi)
            / (2 * width * pitch)
        )
        edge = (np.exp(-(right**2)) - np.exp(-(left**2))) / pitch
        blocks.extend((edge[..., 0] * mean[..., 1], mean[..., 0] * edge[..., 1]))
    return np.concatenate(blocks)


def pinverse(response, cutoff):
    left, singular, right = linalg.svd(response, full_matrices=False)
    keep = singular > cutoff
    if not keep.any():
        raise ValueError("The mirror phase-fit cutoff removes all actuator modes")
    return (right[keep].T / singular[keep]) @ left[:, keep].T


def _command_tilt(axis, valid, calibration_x, calibration_y, weights, width):
    y, x = np.nonzero(valid)
    response_x = np.exp(-((width * (calibration_x[:, None] - axis)) ** 2))
    response_y = np.exp(-((width * (calibration_y[:, None] - axis)) ** 2))
    pairs_x = (response_x[:, :, None] * response_x[:, None, :]).reshape(
        len(response_x), -1
    )
    pairs_y = (response_y[:, :, None] * response_y[:, None, :]).reshape(
        len(response_y), -1
    )
    separable_gram = (pairs_x.T @ weights.T @ pairs_y).reshape((len(axis),) * 4)
    gram = separable_gram[x[:, None], x, y[:, None], y]
    ramps = np.array(np.meshgrid(calibration_x, calibration_y))
    ramps -= np.einsum("iyx,yx->i", ramps, weights)[:, None, None] / weights.sum()
    cross = np.array(
        [(response_x.T @ (weights * ramp).T @ response_y)[x, y] for ramp in ramps]
    ).T
    tilt_gram = np.einsum("iyx,jyx,yx->ij", ramps, ramps, weights)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", linalg.LinAlgWarning)
            shape = linalg.solve(gram, cross, assume_a="pos")
            tilt_projection = linalg.solve(tilt_gram, cross.T, assume_a="pos")
    except (linalg.LinAlgError, linalg.LinAlgWarning) as exc:
        raise ValueError(
            "The pupil cannot calibrate a stable DM command tilt fit"
        ) from exc
    if np.linalg.norm(gram @ shape - cross) > 1e-9 * np.linalg.norm(cross):
        raise ValueError("Mirror command tilt fit failed its normal equation")
    return np.eye(len(x)) - shape @ tilt_projection


@dataclass(frozen=True)
class MirrorPhaseFit:
    """Sample positions and their phase-to-command projection."""

    points: np.ndarray
    projection: np.ndarray


def mirror_phase_fit(cells, lenslet_pitch, centres, width, tilt_projection, cutoff):
    # The fit uses the union of closed 3 × 3 nodes of every valid lenslet.
    first = cells.min(axis=0) - lenslet_pitch / 2
    cell_indices = np.rint((cells - first) / lenslet_pitch - 0.5).astype(int)
    offsets = np.stack(np.meshgrid(np.arange(3), np.arange(3)), axis=-1).reshape(9, 2)
    nodes = np.unique((2 * cell_indices[:, None] + offsets).reshape(-1, 2), axis=0)
    points = first + nodes * (lenslet_pitch / 2)
    fit = pinverse(gaussian_basis(points, centres, width), cutoff)
    return MirrorPhaseFit(points, tilt_projection @ fit)


def _crop_stencil(matrix, indices):
    """Relabel the existing stencil entries on a subset of the coefficient axis."""
    return csr_matrix(
        (matrix.data, np.searchsorted(indices, matrix.indices), matrix.indptr),
        shape=(matrix.shape[0], len(indices)),
    )


class CovarianceQueries:
    """Sample separable lag kernels from pupil-minus-lenslet coordinates."""

    def __init__(self, points, cells, side, period):
        self.x, x_index = np.unique(points[:, 0], return_inverse=True)
        self.y, y_index = np.unique(points[:, 1], return_inverse=True)
        self.cell_x, cell_x_index = np.unique(cells[:, 0], return_inverse=True)
        self.cell_y, cell_y_index = np.unique(cells[:, 1], return_inverse=True)
        self.side = side
        self.scale = side / period
        width = len(self.x) * len(self.cell_x)
        rows = max(1, (32 * 1024**2) // (8 * len(self.cell_y) * (2 * side + width)))
        self.blocks = []
        for first in range(0, len(self.y), rows):
            last = min(first + rows, len(self.y))
            selected = np.flatnonzero((y_index >= first) & (y_index < last))
            height = (last - first) * len(self.cell_y)
            indices = (
                x_index[selected, None] * len(self.cell_x) + cell_x_index
            ) * height
            indices += (y_index[selected, None] - first) * len(
                self.cell_y
            ) + cell_y_index
            self.blocks.append((self.y[first:last], selected, indices))

    def evaluate(self, kernels, origin, cone_scale, output):
        """Apply the stencils to only the coefficients they reference."""
        points_x = self._x_stencil(origin[0], cone_scale, output.dtype)
        columns = np.unique(points_x.indices)
        points_x = _crop_stencil(points_x, columns)
        for y, selected, indices in self.blocks:
            points_y = self._y_stencil(y, origin[1], cone_scale, output.dtype)
            rows = np.unique(points_y.indices)
            points_y = _crop_stencil(points_y, rows)
            for direction, kernel in enumerate(kernels):
                coefficients = kernel.T[np.ix_(rows, columns)]
                along_y = np.ascontiguousarray((points_y @ coefficients).T)
                values = points_x @ along_y
                output[direction, selected] = values.ravel()[indices]

    def _x_stencil(self, offset, cone_scale, dtype):
        coordinates = self.x[:, None] + offset - cone_scale * self.cell_x
        return cubic_stencil(coordinates * self.scale, self.side).astype(dtype, copy=False)

    def _y_stencil(self, y, offset, cone_scale, dtype):
        coordinates = y[:, None] + offset - cone_scale * self.cell_y
        return cubic_stencil(coordinates * self.scale, self.side).astype(
            dtype, copy=False
        )


def slope_matrix(values, lenslets):
    """Expand lag covariances in guide, slope axis, and valid-cell order."""
    offsets = lenslets.indices[:, None] - lenslets.indices + lenslets.count - 1
    result = values[:, :, offsets[..., 0], offsets[..., 1]].transpose(0, 2, 1, 3)
    return result.reshape(len(values) * len(lenslets.indices), -1)


def lenslet_covariances(grid, layers, lenslets, inversion_floor, regularization):
    """Return the common-loop slope covariance and the optional design prior.

    See [Gendron et al. (2014), §§2–3](https://hdl.handle.net/10754/346823)
    for more detail on assembling covariance across pairs of projected lenslets.
    """
    count = lenslets.count
    span = 2 * count - 1
    channels = 2 * len(lenslets.offsets)
    temporal = np.zeros((channels, channels, span, span))
    prior = None if inversion_floor is None else np.zeros_like(temporal)
    for layer in layers:
        pitch = lenslets.pitch * layer.cone_scale
        for guide, initial in enumerate(layer.footprints):
            for other in range(guide, len(layer.footprints)):
                start = initial - layer.footprints[other] - pitch * (count - 1)
                for i, j in ((0, 0), (0, 1), (1, 1)):
                    cross = layer.power * layer.gradient[i] * layer.gradient[j].conj()
                    if prior is not None:
                        free = fourier_sum(cross, grid.spacing, start, pitch, span).real
                    tracked = fourier_sum(
                        cross * abs(layer.temporal) ** 2,
                        grid.spacing,
                        start,
                        pitch,
                        span,
                    ).real
                    pairs = [(2 * guide + i, 2 * other + j)]
                    if i != j and guide != other:
                        pairs.append((2 * guide + j, 2 * other + i))
                    for row, col in pairs:
                        temporal[row, col] += tracked
                        if prior is not None:
                            prior[row, col] += free
                        if row != col:
                            temporal[col, row] += tracked[::-1, ::-1]
                            if prior is not None:
                                prior[col, row] += free[::-1, ::-1]

    if prior is None:
        return None, slope_matrix(temporal, lenslets)
    regular = slope_matrix(prior, lenslets)
    regular.flat[:: len(regular) + 1] += regularization * np.diag(regular).mean()
    if inversion_floor:
        floor = _slope_floor(grid, layers, lenslets.pitch, inversion_floor)
        for channel in range(channels):
            prior[channel, channel] = floor
        for row in range(channels):
            for col in range(channels):
                if row != col:
                    prior[row, col] = 0
        regular += slope_matrix(prior, lenslets)
    return regular, slope_matrix(temporal, lenslets)


def _slope_floor(grid, layers, pitch, inversion_floor):
    """Build a slope covariance floor from the folded lenslet spectrum.

    See Eq. (17) for the folding of spatial frequency replicas. [Correia & Teixeira (2014)](https://arxiv.org/pdf/1410.6055)
    """
    x, y = grid.fx, grid.fy
    density = np.zeros_like(x)
    limit = 3.5 / pitch
    for layer in layers:
        a = layer.cone_scale
        radius = np.hypot(x, y) / a
        raw = von_karman_spectrum(x / a, y / a, grid.fried, grid.outer_scale)
        raw *= (layer.weight / a**2) * piston_filter(grid.diameter, radius)
        raw *= (abs(x / a) < limit) & (abs(y / a) < limit)
        density += raw
    average = np.sinc(pitch * x) * np.sinc(pitch * y)
    for direction in (x, y):
        modes = np.rint(pitch * direction)
        average[(modes != 0) & (abs(pitch * direction - modes) < 1e-12)] = 0
    side = grid.base_side
    energy = [
        np.sum(
            (density * (2 * np.pi * axis * average) ** 2).reshape(7, side, 7, side),
            axis=(0, 2),
        )
        for axis in (x, y)
    ]
    spectrum = np.maximum(*energy) * inversion_floor / pitch**2
    spectrum[side // 2, side // 2] = 0
    spatial = fft.ifft2(fft.ifftshift(spectrum)).real
    indices = np.arange(-(grid.lenslet_count - 1), grid.lenslet_count) % side
    return spatial[np.ix_(indices, indices)]


def solve_commands(factor, target_covariance):
    return linalg.cho_solve(factor, target_covariance.T, check_finite=False).T


def phase_slope_covariance(grid, layers, lenslets, points, directions, weights, dtype):
    """Return unfiltered phase–slope cross moments for a weighted angular target."""
    queries = CovarianceQueries(points, lenslets.cells, grid.kernel_side, grid.period)
    count = len(lenslets.cells)
    cross = np.zeros((len(points), 2 * len(lenslets.offsets) * count))
    sample = np.empty((2, len(points), count), dtype=dtype)
    for layer in layers:
        field_filter = np.zeros_like(grid.fx, dtype=complex)
        for direction, weight in zip(directions, weights, strict=True):
            field_filter += weight * np.exp(
                2j
                * np.pi
                * layer.height
                * (grid.fx * direction[0] + grid.fy * direction[1])
            )
        kernels = _command_kernels(grid, layer, field_filter, dtype)
        for guide, footprint in enumerate(layer.footprints):
            queries.evaluate(kernels, -footprint, layer.cone_scale, sample)
            cross[:, 2 * guide * count : 2 * (guide + 1) * count] += sample.transpose(
                1, 0, 2
            ).reshape(len(points), -1)
    return cross


def _command_kernels(grid, layer, field_filter, dtype):
    spectra = layer.power * layer.gradient.conj() * field_filter
    return [
        ndimage.spline_filter(
            covariance_kernel(spectrum, grid.kernel_side), mode="grid-wrap"
        ).astype(dtype, copy=False)
        for spectrum in spectra
    ]


@dataclass
class _CroppedFitLayer:
    height: float
    spectra: np.ndarray
    x_indices: np.ndarray
    y_indices: np.ndarray
    x_stencils: tuple[csr_matrix, ...]
    y_groups: tuple
    ground_cross: np.ndarray | None = None


class CroppedDirectionalFit:
    """Fit the science DM with the standard Fourier shift and cropped spline planes."""

    def __init__(self, grid, layers, lenslets, phase_fit, factor, dtype):
        self.phase_fit = phase_fit
        self.factor = factor
        self.dtype = dtype
        self.cells = len(lenslets.cells)
        self.shape = len(phase_fit.points), lenslets.slope_count
        self.queries = CovarianceQueries(phase_fit.points, lenslets.cells, grid.kernel_side, grid.period)
        count = len(grid.fx)
        half = count // 2
        modes = np.arange(1, count) - half
        self.frequency = (2j * np.pi) * grid.fx[1:, 0]
        self.x_bins = modes % grid.kernel_side
        self.positive = slice(half - 1, None)
        prefilter = cubic_spline_prefilter(modes, grid.kernel_side)
        self.layers = tuple(self._prepare_layer(layer, prefilter) for layer in layers)
        self.buffer = np.zeros((half, grid.kernel_side), dtype=np.complex128)

    def _prepare_layer(self, layer, prefilter):
        query = self.queries
        dtype = self.dtype
        origins = -layer.footprints
        x_stencils = [query._x_stencil(x, layer.cone_scale, dtype) for x in origins[:, 0]]
        guides_by_y = {}
        for guide, y in enumerate(origins[:, 1]):
            guides_by_y.setdefault(y, []).append(guide)
        y_groups = [
            [(query._y_stencil(rows, y, layer.cone_scale, dtype), guides)
             for y, guides in guides_by_y.items()]
            for rows, _, _ in query.blocks
        ]
        x_indices = np.unique(np.concatenate([matrix.indices for matrix in x_stencils]))
        y_indices = np.unique(np.concatenate([
            matrix.indices for groups in y_groups for matrix, _ in groups
        ]))

        # The atmospheric grid zeros its outer negative-frequency row and column.
        # Keep the Hermitian part so a real inverse FFT matches the standard real part.
        spectrum = layer.power[1:, 1:] * layer.gradient[:, 1:, 1:].conj()
        positive = self.positive
        spectra = 0.5 * (spectrum[:, :, positive] + spectrum[:, ::-1, ::-1][:, :, positive].conj())
        spectra *= prefilter[:, None] * prefilter[positive]
        return _CroppedFitLayer(
            height=layer.height,
            spectra=spectra,
            x_indices=x_indices,
            y_indices=y_indices,
            x_stencils=tuple(_crop_stencil(matrix, x_indices) for matrix in x_stencils),
            y_groups=tuple(
                tuple((_crop_stencil(matrix, y_indices), guides) for matrix, guides in groups)
                for groups in y_groups
            ),
        )

    def _kernels(self, layer, direction):
        shift = layer.height * direction
        x_phase = np.exp(self.frequency * shift[0])
        y_phase = np.exp(self.frequency[self.positive] * shift[1])
        kernels = []
        for spectrum in layer.spectra:
            self.buffer[:, self.x_bins] = ((spectrum * x_phase[:, None]) * y_phase).T
            # Transform the occupied frequency rows, then only the x samples
            # needed by the sparse stencils. Both transforms use the full grid.
            along_x = fft.ifft(self.buffer, norm="forward", workers=2)
            spatial = fft.irfft(
                along_x[:, layer.x_indices].T, n=self.queries.side, norm="forward", workers=2,
            )
            kernels.append(np.ascontiguousarray(spatial[:, layer.y_indices].T, dtype=self.dtype))
        return kernels

    def _add_cross_moments(self, layer, direction, cross):
        kernels = self._kernels(layer, direction)
        for (_, selected, indices), groups in zip(self.queries.blocks, layer.y_groups, strict=True):
            for points_y, guides in groups:
                for axis, kernel in enumerate(kernels):
                    columns = np.ascontiguousarray((points_y @ kernel).T)
                    for guide in guides:
                        values = layer.x_stencils[guide] @ columns
                        start = (2 * guide + axis) * self.cells
                        cross[selected, start : start + self.cells] += values.ravel()[indices]

    def __call__(self, directions):
        matrices = []
        for direction in directions:
            cross = np.zeros(self.shape)
            for layer in self.layers:
                if layer.height != 0:
                    self._add_cross_moments(layer, direction, cross)
                    continue
                if layer.ground_cross is None:
                    layer.ground_cross = np.zeros(self.shape)
                    self._add_cross_moments(layer, direction, layer.ground_cross)
                cross += layer.ground_cross
            matrices.append(solve_commands(self.factor, self.phase_fit.projection @ cross))
        return matrices
