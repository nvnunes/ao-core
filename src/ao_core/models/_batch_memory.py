"""Size the large AO Core arrays before executing a batch of Full PSF cases."""

from functools import cached_property
from math import prod

import numpy as np
from astropy import units as u

from ._all_order import (
    SOBOL_BLOCK_SIZE,
    SOBOL_INDEX_CACHE_BYTES,
    SOBOL_POWER,
    SOBOL_REPLICATES,
)
from ._centroid import _CENTROID_DRAW_TILE, _centroid_count_bins
from ._compact_optics import _pupil_cells
from ._displacement import _EMPIRICAL_OTF_OVERSAMPLE
from ._exposure import sampled_lag_indices
from ._full_psf import FullPsfOutput
from ._joint_sampling import _METRIC_UNITS
from ._pupil_sampling import _PUPIL_SIDE, _full_sampling_nodes, _temporal_fourier_count
from ._temporal_pupil import _ATMOSPHERIC_LAG_CACHE, _PUPIL_LAG_TILE
from .atmosphere import project_atmosphere
from .ho import _model as ho_model
from .ho._atmosphere import AtmosphericPhaseModel
from .ho._common import (
    _COMA_PROJECTION_TILE,
    _phase_command_batch_size,
    prepare_sensing,
)
from .ho._optics import NATIVE_OPTICAL_SIDE, optical_pupil_width
from .ho._reduced import _reduced_sampling_nodes, has_directional_modal_correction
from .ho._responses import ShackHartmannWfs
from .ho._static import original_map_side
from .lo._analytical import _guide_image_sampling
from .lo._blur import _CENTROID_FFT_SIDE, centroid_noise_frames
from .lo._covariance import _COMA_GRID_SIDE, _TILT_FOURIER_SIDE, _coma_frequency_mask
from .lo._optics import _COMA_ORDERS
from .lo._sensing import _CENTROID_NODES

_REAL = np.dtype(np.float64).itemsize
_COMPLEX = np.dtype(np.complex128).itemsize
_COMA_AXES = 2 * len(_COMA_ORDERS)
_METRICS = len(_METRIC_UNITS)


class BatchBufferPlan:
    """Estimate the peak of known arrays, with geometry bounds for masked axes.

    Allow separate headroom for provider internals, resident input products
    and library scratch.
    """

    def __init__(
        self, model, config, lo_settings, inputs, outputs, frame_counts, grid, dt
    ):
        self.model = model.model
        self.itemsize = np.dtype(model.precision).itemsize
        self.config = config
        self.inputs = inputs
        self.frames = frame_counts
        self.grid = grid
        self.dt = dt
        self.outputs = outputs
        self.keep_distribution = any(
            output in outputs
            for output in (FullPsfOutput.DISPLACEMENT, FullPsfOutput.LO_DIAGNOSTICS)
        )
        self.image_shape = self._image_shape()
        self.pixels = prod(self.image_shape)
        self.noise = (
            inputs.lo.noise_model
            if inputs.lo is not None
            else lo_settings.noise_model
            or ("gaussian" if self.model == "reduced" else "sampled")
        )
        heights = None if config.atmosphere is None else config.atmosphere.layer_heights
        self.layers = 0 if heights is None else len(heights)
        self._illuminated_counts: dict[int, int] = {}

    def _image_shape(self):
        if self.inputs.science_ho_shape is not None:
            return self.inputs.science_ho_shape
        detector = self.config.science_detector
        if detector is None or detector.field_of_view is None:
            raise ValueError(
                "Buffer planning requires science_ho_shape or a science detector field of view"
            )
        side = detector.field_of_view.to_value(u.pix)
        if side < 1 or int(side) != side:
            raise ValueError(
                "Science detector field of view must be a positive integer pixel count"
            )
        return int(side), int(side)

    @cached_property
    def _coma_nodes(self):
        return int(np.count_nonzero(_coma_frequency_mask()[2]))

    @cached_property
    def _lenslets(self):
        return prepare_sensing(self.config, ShackHartmannWfs())._lenslets

    def _finite_ho(self, period, image_side, field_count, *, science):
        """Spectral layers, slope moments and phase/command workspaces."""
        config = self.config
        pupil = config.pupil
        projection_only = image_side is None
        pitch = pupil.pitch.to_value(u.m)
        native = len(pupil.amplitude)
        optical_side = max(ho_model.NATIVE_OPTICAL_SIDE, image_side or 0)
        original_map = False
        if not projection_only:
            opd = pupil.science_path_opd if science else pupil.static_opd
            varying = ho_model._varying_opd(opd.value[pupil.amplitude > 0])
            original_map = varying and config.static_opd_sampling == "original_map"
            if config.atmosphere is None:
                if original_map:
                    side = original_map_side(period, pitch, native, image_side)
                elif varying:
                    side = max(NATIVE_OPTICAL_SIDE, image_side)
                else:
                    side = ho_model._diffraction_fft_side(pitch, period, image_side)
                return side**2 * (_REAL + 2 * _COMPLEX)
            if original_map:
                optical_side = ho_model.NATIVE_OPTICAL_SIDE
        else:
            optical_side = NATIVE_OPTICAL_SIDE
        _, spectral_side, fft_side = AtmosphericPhaseModel.grid_sizes(
            period, self._lenslets.pitch, optical_side
        )
        slopes = self._lenslets.slope_count
        residual = config.residual_high_order_loop
        stages = (
            2
            if science
            and residual is not None
            and residual.gain is not None
            and residual.gain.value != 0
            and len(config.mirrors) > 1
            else 1
        )
        stage_actuators = [
            int(np.count_nonzero(config.mirror_geometries[i].valid_mask))
            if config.mirror_geometries and config.mirror_geometries[i] is not None
            else mirror.actuator_count**2
            for i, mirror in enumerate(config.mirrors[:stages])
        ]
        actuators = sum(stage_actuators)
        # Power, two gradients, temporal transfer, shared frequencies and sensor mean modes.
        channels = 2 * len(self._lenslets.offsets)
        spectra = spectral_side**2 * (
            2 * _REAL + self.layers * (_REAL + (3 + 3 * channels) * _COMPLEX)
        )
        # Slope prior, factorizations, raw lag moments and the two-stage slope blocks.
        slope_matrices = slopes**2 * _REAL * (5 if stages == 1 else 14)
        width = optical_pupil_width(native * pitch, period, optical_side)
        mirror_basis = actuators * (
            _COMA_PROJECTION_TILE * _REAL
            if projection_only
            else width**2 * (3 * _REAL + self.itemsize)
        )
        mirror_basis += actuators * slopes * (2 * _REAL + self.itemsize)
        if stages == 2:
            # The directional reconstructor retains two lag kernels per layer.
            slope_matrices += 2 * self.layers * fft_side**2 * self.itemsize
        fft = fft_side**2 * (_REAL + 2 * _COMPLEX)
        if original_map:
            fine = original_map_side(
                period, pupil.pitch.to_value(u.m), len(pupil.amplitude), image_side
            )
            fft += fine**2 * (_REAL + 2 * _COMPLEX)
        phase_command = 0
        if field_count:
            tile = _phase_command_batch_size(width**2, stage_actuators[0])
            # Two-stage cross terms coexist with the combined array.
            phase_command = (
                min(field_count, tile) * width**2 * actuators * _REAL * stages
            )
        return spectra + slope_matrices + mirror_basis + fft + phase_command

    @cached_property
    def _coma_preparation(self):
        diameter = self.config.telescope.diameter.to_value(u.m)
        # The pupil FFTs and the common-mirror projection are separate stages.
        pupil_fft = _COMA_AXES * (
            _COMA_GRID_SIDE**2 * _REAL
            + _COMA_GRID_SIDE * (_COMA_GRID_SIDE // 2 + 1) * _COMPLEX
        )
        return max(pupil_fft, self._finite_ho(4 * diameter, None, 0, science=False))

    @cached_property
    def _guide_sampling(self):
        config = self.config
        wave = config.low_order_sources.wavelengths[0]
        pixel, side = _guide_image_sampling(
            wave, config.pupil, config.low_order_detector
        )
        return wave.to_value(u.m) / (pixel * u.pix).to_value(u.rad), side

    def _guide_preparation(self, group, stars):
        if (
            self.inputs.lo is not None
            or self.inputs.ngs_ho is not None
            or all(star.ho_psf is not None for star in group.guide)
        ):
            return 0
        period, side = self._guide_sampling
        optics = (
            self._finite_ho(period, side, stars, science=False)
            if self.model == "full"
            else self._modal_layout(full=False)[0]
            + self._reduced_detector(period, side)
        )
        return optics + 2 * stars * side**2 * _REAL

    def _modal_layout(self, *, full):
        settings = self.config.sampling_uncertainty_model
        if full:
            radial, angular = _full_sampling_nodes(settings, self.grid[0])
            order = settings.full_zernike_radial_order or settings.zernike_radial_order
            reference = (
                settings.full_modal_pupil_samples or settings.modal_pupil_samples
            )
            side = _PUPIL_SIDE
            factored = True
        else:
            radial, angular = _reduced_sampling_nodes(settings)
            order = (
                settings.reduced_zernike_radial_order or settings.zernike_radial_order
            )
            reference = (
                settings.reduced_modal_pupil_samples or settings.modal_pupil_samples
            )
            side = (
                settings.reduced_science_pupil_samples or settings.science_pupil_samples
            )
            factored = has_directional_modal_correction(self.config)
        if side not in self._illuminated_counts:
            _, illuminated = _pupil_cells(self.config.pupil.amplitude, side)
            self._illuminated_counts[side] = int(np.count_nonzero(illuminated))
        points = self._illuminated_counts[side]
        # One mode per azimuthal term, with piston omitted.
        modes = (order + 1) * (order + 2) // 2 - 1
        samples = radial * (angular // 2 if factored and angular % 2 == 0 else angular)
        nodes = samples * self.layers
        high_modes = modes - 2
        # Modal correction, beacon amplitudes and phases, weights and frequencies.
        correction = nodes * ((2 * high_modes + 5) * _COMPLEX + 4 * _REAL)
        correction += samples * modes * _COMPLEX
        basis = (reference**2 + points) * modes * _REAL
        pairs = points**2 * (
            _COMPLEX + 3 * _REAL
        )  # optical pairs, offsets and lag indices
        waves = points * samples * _COMPLEX if full else 0
        return correction + basis + pairs + waves, points, modes, samples

    def _reduced_detector(self, period, side):
        pupil = self.config.pupil
        fine = original_map_side(
            period, pupil.pitch.to_value(u.m), len(pupil.amplitude), side
        )
        return fine**2 * (_REAL + 2 * _COMPLEX)

    @cached_property
    def _native_count(self):
        atmosphere, _ = project_atmosphere(
            self.config.atmosphere, self.config.telescope.zenith_angle
        )
        diameter = self.config.telescope.diameter.to_value(u.m)
        count = self.grid[2] if self.grid is not None else max(self.frames.values())
        return _temporal_fourier_count(
            diameter, atmosphere.wind_speeds.to_value(u.m / u.s), self.dt, count
        )

    def _sampling(self, points, modes, samples, groups, field_durations):
        nodes = samples * self.layers
        # At most one response per active asterism plus one field's contraction.
        responses = sum(
            samples * (2 + _COMA_AXES + 2 * self.layers) * _COMPLEX
            for group in groups
            if group
        )
        responses += nodes * (modes + _COMA_AXES) * _COMPLEX
        if self.grid is None:
            frames = max(
                self.frames[time] for times in field_durations for time in times
            )
            spectrum = (self._native_count // 2 + 1) * modes**2 * _COMPLEX
            return responses + spectrum + frames * modes**2 * _REAL
        lags = max(
            len(
                set().union(*(sampled_lag_indices(self.frames[time]) for time in times))
            )
            for times in field_durations
        )
        bins = min(nodes, self._native_count // 2 + 1)
        tile = min(_PUPIL_LAG_TILE, points)
        atmospheric = (
            min(lags, _ATMOSPHERIC_LAG_CACHE) * (2 * _PUPIL_SIDE - 1) ** 2 * _REAL
        )
        # Modal and two cross blocks outlive the stream of dense pupil covariances.
        blocks = lags * (modes**2 + 2 * points * modes) * _REAL
        spectrum = (
            2 * lags * bins + max(bins * modes**2, tile * (nodes + bins * modes))
        ) * _COMPLEX
        # Decoded Sobol quartets persist for all lags of the current field point.
        decoded = (
            SOBOL_REPLICATES * (1 << SOBOL_POWER) * 4 * np.dtype(np.uint16).itemsize
        )
        quadrature = decoded if lags > 1 and decoded <= SOBOL_INDEX_CACHE_BYTES else 0
        quadrature += 4 * SOBOL_BLOCK_SIZE * 4 * _REAL
        metric_matrices = points**2 * (4 * _REAL + (1 + 2 * _METRICS) * _COMPLEX)
        return (
            responses
            + atmospheric
            + blocks
            + max(spectrum, metric_matrices + quadrature)
        )

    def _outputs(self, batch):
        retained = 0
        values = self.pixels * self.itemsize
        if FullPsfOutput.SCIENCE_HO in self.outputs:
            values += self.pixels * _REAL
        if self.keep_distribution:
            values += 2 * 4 * _REAL  # up to two Gaussian components per position
        if FullPsfOutput.LO_COVARIANCE in self.outputs:
            values += 4 * self.itemsize
        if FullPsfOutput.ERROR_BREAKDOWN in self.outputs:
            values += 4 * _REAL
        for case in batch.cases:
            point_bytes = values
            if self.frames:
                point_bytes += _METRICS * (1 + 2 * len(case.exposures)) * _REAL
            if FullPsfOutput.LO_DIAGNOSTICS in self.outputs:
                guide = case.asterism
                stars = len(guide) if self.inputs.lo is None else len(guide.directions)
                point_bytes += (3 * 4 + 2 * stars * (4 + 2 * _COMA_AXES)) * _REAL
            wavelengths = len(set(case.wavelengths.value))
            retained += wavelengths * len(case.science_positions) * point_bytes
            if self.keep_distribution and self.noise == "sampled":
                retained += wavelengths * self._sampled_history_bytes(
                    len(case.asterism)
                )
        if (
            self.keep_distribution
            and self.noise == "fourier"
            and self.inputs.lo is None
        ):
            # The analytical tables are shared by all returned fields in each group.
            retained += (
                sum(len(group.guide) for group in batch.groups)
                * _CENTROID_FFT_SIDE**2
                * _COMPLEX
            )
        return retained

    @staticmethod
    def _sampled_history_bytes(stars):
        return 2 * centroid_noise_frames(stars) * _REAL

    def _guide_image_bytes(self, group):
        if self.inputs.ngs_ho is not None:
            return 0
        if all(star.ho_psf is not None for star in group.guide):
            return sum(star.ho_psf.nbytes for star in group.guide)
        _, side = self._guide_sampling
        return len(group.guide) * side**2 * _REAL

    def _centroid_table_peak(self, batch):
        rate = self.config.low_order_loop.frame_rate
        photons = max(
            (star.flux / rate).to_value(u.photon)
            for group in batch.groups
            for star in group.guide
        )
        # Laplace work planes coexist while tabulating conditional moments.
        return 12 * (_centroid_count_bins(photons) + 1) * _CENTROID_NODES * _REAL

    def _detector_draw_bytes(self):
        side = int(self.config.low_order_detector.field_of_view.to_value(u.pix))
        # Gather the per-frame flux, sample electrons and form thresholded weights.
        return _CENTROID_DRAW_TILE * side**2 * 3 * _REAL

    def peak_bytes(self, batch):
        """Estimate peak buffer bytes, including retained results."""
        fitted = self.inputs.lo is not None
        guide_images = (
            sum(self._guide_image_bytes(group) for group in batch.groups)
            if not fitted and FullPsfOutput.LO_DIAGNOSTICS in self.outputs
            else 0
        )
        output = self._outputs(batch) + guide_images
        star_counts = [
            len(group.guide.directions) if fitted else len(group.guide)
            for group in batch.groups
        ]
        field_counts = [len(group.positions) for group in batch.groups]
        # At most two scalar feedback strengths for each two-axis controller.
        axes = 2 * (2 + _COMA_AXES)
        lo_state = _REAL * sum(
            (axes * stars) ** 2 + 2 * field * (axes * stars + 8)
            for stars, field in zip(star_counts, field_counts, strict=True)
        )
        if fitted:
            # One compatible set can receive the combined field covariance blocks.
            lo_peak = _REAL * (
                (axes * sum(star_counts)) ** 2
                + 2 * sum(field_counts) * axes * sum(star_counts)
            )
        else:
            # Joint tilt includes the unfiltered response and two filtered strengths.
            # The real matrix remains resident when the coma blocks are evaluated.
            lo_peak = 0
            for stars, field in zip(star_counts, field_counts, strict=True):
                tilt = (2 * 3 * (stars + field)) ** 2
                coma = 6 * field + (2 + _COMA_AXES + 2 * axes) * stars
                coma *= self._coma_nodes * _COMPLEX
                lo_peak = max(lo_peak, tilt * _REAL + max(2 * tilt * _COMPLEX, coma))
            lo_peak = max(
                lo_peak,
                max(
                    self._guide_preparation(group, stars)
                    for group, stars in zip(batch.groups, star_counts, strict=True)
                ),
            )
        if not fitted or self.frames:
            lo_state += self._coma_nodes * (
                (2 + 2 * self.layers) * _REAL
                + (2 + _COMA_AXES * (1 + self.layers)) * _COMPLEX
            )
            lo_peak = max(lo_peak, self._coma_preparation)
        if not fitted:
            lo_peak = max(lo_peak, self._centroid_table_peak(batch))
            # Padded two-channel pupil and its conjugated complex FFT.
            tilt_fft = 2 * _TILT_FOURIER_SIDE**2
            lo_peak = max(
                lo_peak + tilt_fft * _COMPLEX, tilt_fft * (_REAL + 2 * _COMPLEX)
            )
            if self.noise == "sampled":
                lo_state += tilt_fft * _COMPLEX
        if self.frames:
            lo_state += sum(
                max(
                    self.frames[t]
                    for requests in group.requests.values()
                    for ts in requests.values()
                    for t in ts
                )
                * 4
                * _REAL
                for group in batch.groups
            )
        if not fitted and self.noise != "gaussian":
            draws = max(centroid_noise_frames(stars) for stars in star_counts)
            if self.noise == "sampled" and self.keep_distribution:
                lo_state += sum(
                    self._sampled_history_bytes(stars) for stars in star_counts
                )
            if self.noise == "fourier" or self.keep_distribution:
                lo_peak = max(
                    lo_peak, self._detector_draw_bytes() + 3 * draws * 2 * _REAL
                )
            if self.noise == "fourier":
                lo_state += sum(star_counts) * _CENTROID_FFT_SIDE**2 * _COMPLEX
                lo_peak = max(
                    lo_peak, _CENTROID_FFT_SIDE**2 * (2 * _REAL + 2 * _COMPLEX)
                )
        wave_peak = max(
            self._wavelength(wave, positions, batch)
            for wave, positions in batch.fields_by_wave.items()
        )
        return lo_state + max(lo_peak + guide_images, wave_peak + output)

    def _wavelength(self, wave, positions, batch):
        fields = [group.requests.get(wave, {}) for group in batch.groups]
        images = len(positions) * self.pixels * _REAL
        blurred = sum(map(len, fields)) * self.pixels * self.itemsize
        # Gathering and padding for blur use either one image or one asterism's field.
        render_science = self.model == "reduced" and self.frames and self.inputs.science_ho is None
        blur_rows = 1 if render_science else max(map(len, fields))
        workspace = blur_rows * self.pixels * _REAL
        workspace += 4 * self.pixels * (4 * _REAL + 4 * _COMPLEX)
        noise_otfs = 0
        if render_science and self.noise != "gaussian":
            # The per-asterism noise OTFs are reused until their last science point.
            noise_otfs = sum(bool(group) for group in fields) * 4 * self.pixels * _COMPLEX
        if self.noise == "sampled":
            fine = 2 * self.image_shape[0] * _EMPIRICAL_OTF_OVERSAMPLE
            draws = max(
                centroid_noise_frames(len(group.guide)) for group in batch.groups
            )
            workspace += max(
                fine**2 * (2 * _REAL + _COMPLEX) + 6 * draws * 2 * _REAL,
                self._detector_draw_bytes() + 3 * draws * 2 * _REAL,
            )
        ho = 0
        if self.inputs.science_ho is None:
            side = self.image_shape[0]
            period = wave / (self.config.science_detector.pixel_scale * u.pix).to_value(
                u.rad
            )
            ho = images  # rendering and transfer to the read-only result
            if self.model == "full" or self.config.atmosphere is None:
                ho += self._finite_ho(period, side, len(positions), science=True)
            else:
                ho += self._reduced_detector(period, side)
        modal = sampling = 0
        if self.frames or (
            self.model == "reduced" and self.inputs.science_ho is None and self.layers
        ):
            modal, points, modes, samples = self._modal_layout(
                full=self.grid is not None
            )
            if self.model == "reduced":
                # Each Reduced science coherence matrix is released after its point.
                modal += points**2 * _COMPLEX
            if self.frames:
                durations = [times for field in fields for times in field.values()]
                sampling = self._sampling(points, modes, samples, fields, durations)
        return images + max(ho + modal, blurred + modal + noise_otfs + max(workspace, sampling))
