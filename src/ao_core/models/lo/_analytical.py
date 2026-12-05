"""Assemble analytical inputs for `LoBlurModel`."""

from dataclasses import dataclass, replace

import numpy as np
from astropy import units as u

from .._physical_config import _asterism_key, _field_point_key
from ..atmosphere import project_atmosphere
from ..control import FixedGainIntegrator, TipTiltControl
from ..ho._model import _lookup_ngs_ho
from ._blur import LoBlurModel, LoSensingDiagnostics, LoSensingSettings
from ._covariance import AtmosphericTiltCovarianceModel, ResidualComaCovarianceModel
from ._optics import _prepare_optical_calibration, prepare_pupil_modes
from ._sensing import NgsSensingModel


@dataclass(frozen=True)
class _AnalyticalLoCovariances:
    """Evaluate LO tilt and coma covariance blocks on a shared field.

    Supply atmospheric tilt and common-mirror coma models prepared for the
    same projected atmosphere and LO controller. Positions use x/y arcsec.
    """

    tilt: AtmosphericTiltCovarianceModel
    coma: ResidualComaCovarianceModel

    def reconstructor_covariances(self, stars, noise_prior):
        """Construct the angular reconstructor inputs in interleaved NGS order."""
        if len(stars) == 1:
            return None
        design = self.tilt.joint_tilt(np.vstack(([0.0, 0.0], stars)), [])
        return LoBlurModel.ReconstructorCovariances(
            ngs_covariance=design[2:, 2:] * u.mas**2,
            centre_ngs_covariance=design[:2, 2:] * u.mas**2,
            noise_prior=noise_prior,
        )

    def filtered_covariances(self, stars, science, strengths, *, error_breakdown=False):
        """Evaluate the covariance blocks used at the solved feedback strengths."""
        points = np.vstack((science, stars))
        joint = self.tilt.joint_tilt(points, strengths)
        indices = np.arange(len(joint)).reshape(len(points), 1 + len(strengths), 2)
        science_indices = indices[: len(science), 0]
        filtered_indices = indices[len(science) :, 1:].ravel()
        coma, science_coma, tilt_coma = self.coma.filtered_covariances(
            stars, science, strengths
        )
        blocks = LoBlurModel.CovarianceBlocks(
            science_tilt=joint[
                science_indices[:, :, None], science_indices[:, None, :]
            ],
            filtered_tilt=joint[np.ix_(filtered_indices, filtered_indices)],
            science_filtered_tilt=joint[
                np.ix_(science_indices.ravel(), filtered_indices)
            ],
            filtered_coma=coma,
            filtered_tilt_coma=tilt_coma,
            science_filtered_coma=science_coma,
        )
        if not error_breakdown:
            return blocks
        ngs_indices = indices[len(science) :, 0].ravel()
        return replace(
            blocks,
            unfiltered_tilt=(
                joint[np.ix_(ngs_indices, ngs_indices)],
                joint[science_indices[:, :, None], ngs_indices],
            ),
        )


def _prepare_lo_atmosphere_and_pupil(config):
    if (
        config.pupil is None
        or config.atmosphere is None
        or config.telescope is None
        or config.telescope.diameter is None
    ):
        raise ValueError("LO temporal response requires an atmosphere, pupil and telescope diameter")
    atmosphere, _ = project_atmosphere(config.atmosphere, config.telescope.zenith_angle)
    pupil = prepare_pupil_modes(
        config.pupil,
        config.telescope.diameter,
        config.atmosphere.reference_wavelength,
    )
    return atmosphere, pupil


def _prepare_residual_coma(config, controller, optical_geometry):
    return _residual_coma_model(config, controller, *optical_geometry())


def prepare_residual_coma(config, controller, optical_geometry, cache, key):
    if cache is None:
        return _prepare_residual_coma(config, controller, optical_geometry)
    return cache.get_or_compute(
        key, _prepare_residual_coma, config, controller, optical_geometry, policy="ram_and_disk",
    )


def _residual_coma_model(config, controller, atmosphere, pupil):
    return ResidualComaCovarianceModel(
        pupil,
        atmosphere,
        config,
        controller,
        ResidualComaCovarianceModel.prepare_response(pupil, config),
        inversion_floor=config.inversion_floor,
        estimator_regularization=config.estimator_regularization,
    )


class _AnalyticalLoGeometry:
    """Prepare the atmosphere, pupil and common correction for `LoBlurModel`."""

    def __init__(self, config):
        if config.atmosphere is None or config.low_order_loop is None:
            raise ValueError(
                "LO prediction requires an atmosphere and a low-order loop"
            )
        sources, detector = config.low_order_sources, config.low_order_detector
        if (
            sources is None
            or sources.wavelengths is None
            or len(sources.wavelengths) != 1
        ):
            raise ValueError("LO prediction requires one guide-star wavelength")
        if (
            detector is None
            or detector.field_of_view is None
            or detector.pixel_scale is None
        ):
            raise ValueError("LO prediction requires a resolved low-order detector")
        loop = config.low_order_loop
        if loop.gain is None or loop.delay_frames is None or loop.frame_rate is None:
            raise ValueError("LO prediction requires gain, frame rate and delay")
        if loop.delay_frames % 1:
            raise ValueError("LO prediction requires an integral loop delay")
        self.controller = FixedGainIntegrator(
            gain=float(loop.gain.value),
            delay=int(loop.delay_frames),
            frame_rate=loop.frame_rate,
            dtype=np.float64,
        )
        atmosphere, pupil = _prepare_lo_atmosphere_and_pupil(config)
        self.covariances = _AnalyticalLoCovariances(
            AtmosphericTiltCovarianceModel(
                atmosphere,
                self.controller,
                AtmosphericTiltCovarianceModel.prepare_response(pupil),
            ),
            _residual_coma_model(config, self.controller, atmosphere, pupil),
        )
        self.guide_wavelength = sources.wavelengths[0]
        self.sensing_optical = _prepare_optical_calibration(
            pupil, self.guide_wavelength, detector.pixel_scale, int(detector.field_of_view.value),
        )

    def bind_sensing(self, detector, settings):
        return NgsSensingModel._from_optical(
            self.sensing_optical, detector,
            settings.one_ngs_displacements, settings.multi_ngs_displacements,
        )


def _prepare_analytical_geometry(config, *, prepare_sensing_kernels):
    result = _AnalyticalLoGeometry(config)
    if prepare_sensing_kernels:
        # Account for these shared buffers before insertion into the RAM cache.
        _ = result.sensing_optical.kernels
    return result


def prepare_analytical_geometry(config, cache, cache_keys):
    if cache is None:
        return _prepare_analytical_geometry(config, prepare_sensing_kernels=False)
    return cache.get_or_compute(
        cache_keys.lo_geometry(), _prepare_analytical_geometry, config,
        prepare_sensing_kernels=True, policy="ram_and_disk",
    )


@dataclass(frozen=True)
class _LoSamplingInputs:
    """Solved LO inputs needed to evaluate the temporal covariance."""

    control: TipTiltControl
    coma: ResidualComaCovarianceModel
    stars: np.ndarray
    variances: u.Quantity
    coma_responses: np.ndarray


def _guide_image_pixel_scale(wavelength, pupil, detector):
    """Sample the guide diffraction pattern and detector on an even pupil FFT."""
    angular_field = (wavelength / pupil.pitch).to(
        u.mas, equivalencies=u.dimensionless_angles()
    )
    detector_pixels = (angular_field / (detector.pixel_scale * u.pix)).to_value(u.one)
    # Unit conversion can put an exact integer just above the rounding boundary.
    detector_samples = 2 * int(np.ceil(np.nextafter(detector_pixels, 0)))
    samples = max(4 * len(pupil.amplitude), detector_samples)
    return angular_field / (samples * u.pix)

def _guide_image_sampling(wavelength, pupil, detector):
    pixel = _guide_image_pixel_scale(wavelength, pupil, detector)
    half_field = detector.field_of_view * detector.pixel_scale / 2 + 70 * u.mas
    side = 2 * (int(np.ceil((half_field / pixel).to_value(u.pix))) + 1)
    return pixel, side


def _render_guide_images(config, geometry, positions, guide_model, cache_keys):
    sources = config.low_order_sources
    detector = config.low_order_detector
    wave = geometry.guide_wavelength
    guide_pupil = config.pupil._for_guiding()
    guide_pixel, side = _guide_image_sampling(wave, guide_pupil, detector)
    guide = replace(
        config,
        pupil=guide_pupil,
        science_sources=replace(
            sources,
            directions=positions * u.arcsec,
            zenith=None,
            azimuth=None,
            magnitudes=None,
        ),
        science_detector=replace(
            detector,
            pixel_scale=guide_pixel,
            field_of_view=side * u.pix,
        ),
        mirrors=config.mirrors[:1],
        mirror_geometries=config.mirror_geometries[:1],
        residual_high_order_loop=None,
        detector_origin="geometric",
    )
    images = guide_model._predict_guide_images(guide, cache_keys)
    return images, guide_pixel.to_value(u.mas / u.pix)


def _solve_guides(
    config, model, backend, precision, geometry, sensing, settings, diagnostics, guide_images,
    cache_keys, ngs_ho,
):
    from ..ho import HoPsfModel

    stars = config.ngs
    if not stars:
        raise ValueError("LO prediction requires at least one resolved NGS")
    positions = u.Quantity([star.position for star in stars]).to_value(u.arcsec)

    if ngs_ho is not None:
        images, pixels = _lookup_ngs_ho(config, ngs_ho)
    else:
        if guide_images is None:
            guide_model = HoPsfModel._for_guides(model, backend, precision)
            images, pixel = _render_guide_images(config, geometry, positions, guide_model, cache_keys)
        else:
            images, pixel = guide_images(positions)
        pixels = np.full(len(images), pixel)
    rate = geometry.controller.frame_rate
    photons = np.array([(star.flux / rate).to_value(u.photon) for star in stars])
    measurements = sensing.measure(images, pixels, photons)
    prior = settings.reconstructor_noise_covariance
    if diagnostics or (len(images) > 1 and prior is None):
        widths, energies = sensing.spot_metrics(images, pixels)
    if prior is None:
        values = (
            sensing.reconstructor_noise_prior(photons, widths, energies)
            if len(images) > 1
            else np.zeros((2, 2))
        )
        prior = (
            values * settings.reconstructor_noise_variance_multiplier
        ) * u.mas**2
    else:
        prior = prior.to(u.mas**2)
        count = 2 * len(images)
        if prior.shape != (count, count):
            raise ValueError(
                "Reconstructor noise covariance shape must match the guide stars"
            )
        LoBlurModel.validate_covariance(
            prior.value, "reconstructor_noise_covariance"
        )
    gains = np.array([m.gain for m in measurements]) * u.one
    if np.any(gains.value <= 0):
        raise ValueError("NGS spots must give positive sensing gains")
    control = LoBlurModel.solve_control(
        reconstructor_covariances=geometry.covariances.reconstructor_covariances(
            positions, prior
        ),
        sensing_gains=gains,
        controller=geometry.controller,
    )
    variances = np.array([m.variance for m in measurements]) * u.mas**2
    coma_responses = np.array([m.coma_response for m in measurements])
    sensing_diagnostics = (
        LoSensingDiagnostics(
            psfs=tuple(images),
            pixel_scale=pixels * u.mas,
            centroid_scale=sensing.centroid_scale * (u.mas / u.pix),
            photons_per_frame=photons * u.photon,
            gains=gains,
            variances=variances,
            coma_responses=coma_responses * (u.mas / u.nm),
            noise_prior=prior,
            fwhm=widths * u.mas,
            ee=energies * u.one,
        )
        if diagnostics
        else None
    )

    return _GuideSolution(positions, control, measurements, variances, coma_responses, sensing_diagnostics)


@dataclass(frozen=True)
class _GuideSolution:
    stars: np.ndarray
    control: TipTiltControl
    measurements: tuple[NgsSensingModel.Measurement, ...]
    variances: u.Quantity
    coma_responses: np.ndarray
    sensing_diagnostics: LoSensingDiagnostics | None


class _PreparedAnalyticalLo:
    """Pair the guide solution with the shared geometry for this request."""

    def __init__(
        self, config, model, backend, precision, *, geometry=None, settings=None,
        diagnostics=False, guide_images=None, ngs_ho=None, cache=None, cache_keys=None, asterism_key=None,
    ):
        if settings is None:
            settings = LoSensingSettings()
        if geometry is None:
            geometry = prepare_analytical_geometry(config, cache, cache_keys)
        sensing = geometry.bind_sensing(config.low_order_detector, settings)

        self._cache = None if diagnostics or settings.reconstructor_noise_covariance is not None else cache
        self._cache_keys = cache_keys
        self._asterism_key = asterism_key

        args = (
            config, model, backend, precision, geometry, sensing, settings, diagnostics,
            guide_images, cache_keys, ngs_ho,
        )
        if self._cache is None:
            solution = _solve_guides(*args)
        else:
            if self._asterism_key is None:
                self._asterism_key = _asterism_key(config.ngs)
            key = cache_keys.guide_solution(
                asterism=self._asterism_key,
                ngs_sensing_offsets=settings._ngs_sensing_offsets_key,
            )
            solution = self._cache.get_or_compute(key, _solve_guides, *args, policy="warmup_only")
        self.geometry = geometry
        self.settings = settings
        self.covariances = geometry.covariances
        self.sensing = sensing
        self.stars = solution.stars
        self.control = solution.control
        self.measurements = solution.measurements
        self.variances = solution.variances
        self.coma_responses = solution.coma_responses
        self.sensing_diagnostics = solution.sensing_diagnostics

    def field_covariances(self, blur, science, *, error_breakdown, points_key=None):
        """Evaluate the assembled covariance for this ordered science field."""
        if self._cache is None or error_breakdown:
            return self._evaluate_field_covariances(blur, science, error_breakdown)
        if points_key is None:
            points_key = tuple(map(_field_point_key, science))
        key = self._cache_keys.field_covariance(
            asterism=self._asterism_key,
            ngs_sensing_offsets=self.settings._ngs_sensing_offsets_key,
            points=points_key,
        )
        return self._cache.get_or_compute(
            key, self._evaluate_field_covariances, blur, science, error_breakdown=False,
            policy="warmup_only",
        )

    def _evaluate_field_covariances(self, blur, science, error_breakdown):
        blocks = self.covariances.filtered_covariances(
            self.stars, science, self.control.scalar_feedback.strengths,
            error_breakdown=error_breakdown,
        )
        return blur._field_covariances(
            self.control, blocks, self.variances, self.coma_responses,
        )

    def sampling_inputs(self):
        """Keep the loop and coma response without retaining sensing buffers."""
        return _LoSamplingInputs(
            control=self.control,
            coma=self.covariances.coma,
            stars=self.stars,
            variances=self.variances,
            coma_responses=self.coma_responses,
        )

    def sample_noise(self, frames):
        """Generate the same deterministic detector draws for a given observation."""
        for index, measurement in enumerate(self.measurements):
            rng = np.random.default_rng(np.random.SeedSequence([20261024, 0, index]))
            yield self.sensing.sample_noise(measurement, rng, frames)
