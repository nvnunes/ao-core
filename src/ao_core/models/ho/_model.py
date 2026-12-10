"""High-order PSF prediction on a configured science detector grid."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import dataclass, field, replace
from functools import cached_property
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np
from astropy import units as u
from astropy.io import fits
from scipy.ndimage import affine_transform

from ao_core.dispatch import (
    Backend,
    Equivalence,
    Precision,
    dispatch,
    equivalence_scope,
)
from ao_core.stats import PsfMetadata

if TYPE_CHECKING:
    from torch import Tensor

    from ..uncertainty import UncertaintyMetricPrediction

from ...io.ini import IniSource, resolve_ini_path
from .._cache_keys import CacheKeys, _ConfigurationKeys
from .._physical_config import (
    _field_point_key,
    _open_fingerprinted_file,
    _read_loop,
    _read_mirrors,
    _scalar,
)
from .._units import _PhysicalRecord, _quantity
from ..cache import _MISS, RamCache
from ..config import Configuration, DetectorConfig, LoopConfig
from . import _optics
from ._atmosphere import AtmosphericPhaseModel, science_azimuths
from ._chromatic import ChromaticPhaseModel
from ._common import (
    _field_batches,
    _phase_command_batch_size,
    _PreparedCorrection,
    default_common_components,
    prepare_correction,
    prepare_dm,
    prepare_sensing,
    read_ho_reconstruction_settings,
)
from ._components import (
    BaseController,
    BaseReconstructor,
    DelayedResidualController,
    PhaseFitReconstructor,
    ProjectedPolcController,
)
from ._covariance import command_moments, layer_footprints, science_command
from ._metal import MpsPupilOptics, require_mps
from ._metal_queries import MpsScienceCommandQueries
from ._optics import (
    InvalidCovarianceOptics,
    OpticalPupil,
    ResidualCovariance,
    diffraction_image,
    image_from_signed_lags,
    phase_pairs_need_float64,
    precision_probe_pairs,
)
from ._reconstruction import covariance_kernel
from ._responses import (
    BaseDm,
    BaseWfs,
    CommandLayout,
    GaussianDm,
    MirrorGeometry,
    tangent_directions,
)
from ._static import (
    OriginalMapOptics,
    original_map_side,
    resampled_field,
    static_diffraction,
)
from ._two_stage import TwoStageCovariance


def _ho_array_summary(array):
    if not isinstance(array, np.ndarray):
        array = array.cpu().numpy()
    amplitude = np.abs(array)
    return np.array([np.sqrt(np.mean(amplitude**2)), np.max(amplitude)])


_HO_IMAGE_CACHE_POLICY = "warmup_only"


@dataclass(frozen=True, kw_only=True, eq=False)
class HoPsfConfiguration(Configuration):
    """Shared physical configuration extended with high-order PSF settings.

    Attributes:
        inversion_floor: Relative numerical floor for the reconstruction solve.
        estimator_regularization: Diagonal regularization as a fraction of
            mean prior slope variance.
        tilt_removal: Policy for removing tilt from the residual optical phase.
        detector_origin: On an even grid, ``fft`` puts zero angle on the
            central pixel with the larger indices. ``geometric`` puts it
            between the central pixels.
        mirror_geometries: Optional calibration records in configured mirror
            order. A missing calibration uses nominal geometry.
        residual_high_order_loop: Gain and command delay for the science DM.
            Delay is measured in frames of the common high-order loop.
        static_opd_sampling: Grid selection for OPD that varies over the illuminated pupil.
        spot_psf_grid: Optional image sampling for calculated NGS spots.
            The physical WFS detector sampling is in low_order_detector.
        air_temperature: Air temperature for refractivity. Defaults to 17.5 °C.
        air_pressure: Air pressure for refractivity. Defaults to 75,000 Pa.
        relative_humidity: Relative humidity for refractivity. Defaults to 10%.
        ciddor_compressibility: Include real-gas density corrections in the
            Ciddor branch. Defaults to true.
    """

    inversion_floor: float
    estimator_regularization: float
    tilt_removal: Literal["none", "pupil_fit"]
    detector_origin: Literal["fft", "geometric"] = "fft"
    mirror_geometries: tuple[MirrorGeometry | None, ...] = ()
    residual_high_order_loop: LoopConfig | None = None
    static_opd_sampling: Literal["resampled", "original_map"] | None = None
    spot_psf_grid: DetectorConfig | None = None
    air_temperature: u.Quantity = field(default_factory=lambda: 290.65 * u.K)
    air_pressure: u.Quantity = field(default_factory=lambda: 75_000 * u.Pa)
    relative_humidity: u.Quantity = field(default_factory=lambda: 10 * u.percent)
    ciddor_compressibility: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("inversion_floor", "estimator_regularization"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.tilt_removal not in ("none", "pupil_fit"):
            raise ValueError("tilt_removal must be 'none' or 'pupil_fit'")
        if self.detector_origin not in ("fft", "geometric"):
            raise ValueError("detector_origin must be 'fft' or 'geometric'")
        if self.static_opd_sampling not in (None, "resampled", "original_map"):
            raise ValueError(
                "static_opd_sampling must be None, 'resampled' or 'original_map'"
            )
        geometries = tuple(self.mirror_geometries)
        if not all(
            item is None or isinstance(item, MirrorGeometry) for item in geometries
        ):
            raise TypeError(
                "mirror_geometries must contain MirrorGeometry records or None"
            )
        if geometries and len(geometries) != len(self.mirrors):
            raise ValueError("mirror_geometries must match the configured mirrors")
        object.__setattr__(self, "mirror_geometries", geometries)
        if self.residual_high_order_loop is not None and not isinstance(
            self.residual_high_order_loop, LoopConfig
        ):
            raise TypeError("residual_high_order_loop must be a LoopConfig")

        grid = self.spot_psf_grid
        if grid is not None:
            if not isinstance(grid, DetectorConfig):
                raise TypeError("spot_psf_grid must be a DetectorConfig")
            if grid.field_of_view is None or grid.pixel_scale is None:
                raise ValueError("Set both SpotPSFSize and SpotPSFPixelScale for a spot PSF grid")
            if grid.field_of_view.value % 2:
                raise ValueError("SpotPSFSize must be even")

        temperature = self.air_temperature
        if isinstance(temperature, u.Quantity):
            temperature = temperature.to(u.K, equivalencies=u.temperature())
        temperature = _quantity(temperature, u.K, "air_temperature", 0)
        pressure = _quantity(self.air_pressure, u.Pa, "air_pressure", 0)
        humidity = _quantity(self.relative_humidity, u.percent, "relative_humidity", 0)
        if temperature.value <= 0 or pressure.value <= 0:
            raise ValueError("air_temperature and air_pressure must be positive")
        if not 0 <= humidity.value <= 100:
            raise ValueError("relative_humidity must be between 0% and 100%")
        if not isinstance(self.ciddor_compressibility, bool):
            raise TypeError("ciddor_compressibility must be a boolean")
        object.__setattr__(self, "air_temperature", temperature)
        object.__setattr__(self, "air_pressure", pressure)
        object.__setattr__(self, "relative_humidity", humidity)

    @cached_property
    def _cache_keys(self):
        return _ConfigurationKeys.from_config(self)

    def _with_prediction_axes(self, **axes):
        """Replace resolved request axes and share the batch's configuration keys."""
        config = replace(self, **axes)
        keys = self.__dict__.get("_cache_keys")
        if keys is not None:
            object.__setattr__(config, "_cache_keys", keys)
        return config


@dataclass(frozen=True, kw_only=True)
class HoPsfRequest:
    """A resolved HO configuration for one science wavelength and field."""

    config: HoPsfConfiguration

    def __post_init__(self) -> None:
        if not isinstance(self.config, HoPsfConfiguration):
            raise TypeError("config must be a HoPsfConfiguration")


@dataclass(frozen=True, kw_only=True, eq=False)
class HoPsfPrediction(_PhysicalRecord):
    """PSFs in request order at the configured detector sampling.

    Attributes:
        positions: Read-only Cartesian field coordinates as angular x/y pairs.
        psfs: Read-only float64 image cube in [field, y, x] order. Columns
            increase toward +x and rows toward +y.
        metadata: Wavelength, pixel scale, telescope diameter and pupil.
        full_flux: Shared positive integral of the uncropped sampled plane
            in native pixel units. Divide `psfs` by this value for unit
            full-plane normalization.
    """

    positions: u.Quantity
    psfs: np.ndarray
    metadata: PsfMetadata
    full_flux: float


class NgsHoLookup(Protocol):
    """Supply guide HO images with `lookup(wavelength=..., ngs_positions=...)`.

    Return a `HoPsfPrediction` in guide-star order at the sensing wavelength.
    When guide-solution caching applies, the callable must expose a
    `cache_identity` revision string or a tuple of strings and numbers.
    The identity includes the source revision and any bound conditions.
    Keep it stable across workers to share a disk entry.
    """

    def __call__(
        self, *, wavelength: u.Quantity, ngs_positions: u.Quantity
    ) -> HoPsfPrediction:
        """Evaluate guide images at the sensing wavelength."""
        ...


class ScienceHoLookup(Protocol):
    """Supply science images with `lookup(wavelength=..., science_positions=...)`.

    Return a `HoPsfPrediction` with tilt removed and in field order.
    """

    def __call__(
        self, *, wavelength: u.Quantity, science_positions: u.Quantity
    ) -> HoPsfPrediction:
        """Evaluate the supplied angular positions at one science wavelength."""
        ...


def _lookup_science_ho(config, lookup):
    sources = config.science_sources
    if (
        sources is None
        or sources.directions is None
        or sources.wavelengths is None
        or len(sources.wavelengths) != 1
    ):
        raise ValueError(
            "Science HO lookup requires one wavelength and field directions"
        )
    wavelength = sources.wavelengths[0]
    result = lookup(wavelength=wavelength, science_positions=sources.directions)
    _validate_ho_lookup(result, sources.directions, wavelength, "Science")
    return result


def _immutable_psf_cube(images):
    """Assemble same-layout rows directly in immutable storage."""
    first = images[0]
    if len(images) == 1:
        return np.frombuffer(first.tobytes(), dtype=first.dtype).reshape(1, *first.shape)
    if all(image.dtype == first.dtype and image.shape == first.shape and image.flags.c_contiguous
           for image in images):
        data = b"".join(memoryview(image).cast("B") for image in images)
        return np.frombuffer(data, dtype=first.dtype).reshape(len(images), *first.shape)
    cube = np.stack(images)
    return np.frombuffer(cube.tobytes(), dtype=cube.dtype).reshape(cube.shape)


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


def _guide_image_sampling(config):
    grid = config.spot_psf_grid
    if grid is not None:
        return grid.pixel_scale, int(grid.field_of_view.to_value(u.pix))
    wavelength = config.low_order_sources.wavelengths[0]
    pupil = config.pupil
    detector = config.low_order_detector
    if detector is None or detector.pixel_scale is None or detector.field_of_view is None:
        raise ValueError("Automatic spot PSF sampling requires a resolved WFS detector")
    pixel = _guide_image_pixel_scale(wavelength, pupil, detector)
    half_field = detector.field_of_view * detector.pixel_scale / 2 + 70 * u.mas
    side = 2 * (int(np.ceil((half_field / pixel).to_value(u.pix))) + 1)
    return pixel, side


def _guide_configuration(config, positions):
    sources = config.low_order_sources
    detector = config.low_order_detector
    if sources is None or sources.wavelengths is None or len(sources.wavelengths) != 1:
        raise ValueError("NGS PSF prediction requires one LO wavelength")
    if detector is None or config.pupil is None:
        raise ValueError("NGS PSF prediction requires a WFS detector and pupil")
    guide_pupil = config.pupil._for_guiding()
    guide_pixel, side = _guide_image_sampling(config)
    return replace(
        config,
        pupil=guide_pupil,
        science_sources=replace(
            sources,
            directions=positions,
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


def _render_guide_images(config, positions, guide_model, cache_keys):
    guide = _guide_configuration(config, positions)
    return guide_model._predict_guide_images(guide, cache_keys)


def _lookup_ngs_ho(config, lookup):
    guide = config.low_order_sources
    if (
        guide is None
        or guide.wavelengths is None
        or len(guide.wavelengths) != 1
        or not config.ngs
    ):
        raise ValueError(
            "NGS HO lookup requires one sensing wavelength and resolved guide stars"
        )
    positions = u.Quantity([star.position for star in config.ngs])
    wavelength = guide.wavelengths[0]
    result = lookup(wavelength=wavelength, ngs_positions=positions)
    _validate_ho_lookup(result, positions, wavelength, "NGS")
    images = result.psfs
    if result.full_flux != 1.0:
        images = images / result.full_flux
    if images.dtype.kind not in "fiu":
        raise ValueError("NGS HO PSF pixels must be real numbers")
    images = np.asarray(images, dtype=np.float64).view()
    incident_fractions = images.sum(axis=(-2, -1))
    if (
        images.shape[1] != images.shape[2]
        or images.shape[1] < 3
        or not np.isfinite(images).all()
        or np.any(images < 0)
        or np.any(incident_fractions <= 0)
        or np.any(incident_fractions > 1 + 1e-6)
    ):
        raise ValueError("NGS HO PSFs must be square and incident-flux normalized")
    scale = _quantity(result.metadata.pixel_scale / u.pix, u.mas / u.pix, "NGS HO PSF pixel scale", 0)
    if scale.value <= 0:
        raise ValueError("NGS HO PSF pixel scale must be positive")
    images.setflags(write=False)
    return images, np.full(len(images), scale.value)


def _validate_ho_lookup(result, positions, wavelength, label):
    if not isinstance(result, HoPsfPrediction):
        raise TypeError(f"{label} HO lookup must return a HoPsfPrediction")
    if (
        result.psfs.ndim != 3
        or len(result.psfs) != len(positions)
        or not np.array_equal(
            result.positions.to_value(u.arcsec), positions.to_value(u.arcsec)
        )
    ):
        raise ValueError(
            f"{label} HO lookup must return PSFs in the requested field order"
        )
    if not np.isfinite(result.full_flux) or result.full_flux <= 0:
        raise ValueError(
            f"{label} HO lookup must return positive finite full-plane flux"
        )
    supplied = result.metadata.wavelength
    if supplied.shape not in ((), (len(positions),)) or not np.all(
        u.isclose(supplied, wavelength, rtol=1e-7)
    ):
        raise ValueError(f"{label} HO lookup wavelength differs from the request")


def _read_mirror_geometry(ini_source, section, mirror_count):
    parser = ini_source.parser
    key = "SurfaceGeometry" if parser.has_option(section, "SurfaceGeometry") else "PathInfGeometry"
    raw_path = parser.get(section, key, fallback="").strip().strip("'\"")
    if not raw_path:
        return (None,) * mirror_count
    if mirror_count != 1:
        raise ValueError(f"[{section}] {key} requires exactly one mirror")
    path = Path(raw_path).expanduser()
    if ini_source.path is None and not path.is_absolute():
        raise ValueError(f"An INI path is required for relative {section}.{key}")
    path = resolve_ini_path(raw_path, source=ini_source.path or path, label=f"{section}.{key}")
    if path.suffix.lower() == ".npz":
        with _open_fingerprinted_file(path) as (stream, fingerprint), np.load(stream) as data:
            geometry = MirrorGeometry(
                actuator_axis=data["axis_m"] * u.m,
                valid_mask=data["valid_actuators"].astype(bool),
                pupil_x=data["pupil_x_m"] * u.m,
                pupil_y=data["pupil_y_m"] * u.m,
                pupil_mask=data["pupil_mask"],
                fit_cutoff=float(data["fit_cutoff"]),
            )
    elif path.suffix.lower() == ".fits":
        with _open_fingerprinted_file(path) as (stream, fingerprint), fits.open(stream) as data:
            axis = data["ACTUATOR_AXIS"].data * u.m
            valid = data["VALID_ACTUATORS"].data.astype(bool)
            x = data["PUPIL_X"].data * u.m
            y = data["PUPIL_Y"].data * u.m
        geometry = MirrorGeometry(
            actuator_axis=axis,
            valid_mask=valid,
            pupil_x=x,
            pupil_y=y,
            _pad_pupil_for_tilt_fit=True,
        )
    else:
        raise ValueError(f"{section}.{key} must reference an NPZ or FITS file")
    object.__setattr__(geometry, "_cache_fingerprint", fingerprint)
    return (geometry,)


def decode_ho_psf(ini_source: IniSource, config: Configuration) -> HoPsfConfiguration:
    """Extend the shared INI configuration with the HO model settings.

    Read the inversion floor, estimator regularization and optical tilt
    policy from [sensor_HO]. The archived ReconstructionNoiseFraction
    spelling is accepted for the estimator setting. The science channel DM
    comes from [DM_science] and the residual high-order loop from [RTC_science].
    When present, [sensor_HO] WfsType must be Shack-Hartmann,
    RemoveMeanSlopes must be true, and NoiseVariance must be zero.
    [telescope] extraErrorNm must also be zero. Read optional mirror geometry,
    static OPD sampling, detector origin and refractivity settings from the INI.
    """
    parser = ini_source.parser
    section = "sensor_HO"
    inversion_floor, regularization = read_ho_reconstruction_settings(ini_source)
    if parser.getfloat("telescope", "extraErrorNm", fallback=0) != 0:
        raise NotImplementedError("HO PSF prediction requires telescope.extraErrorNm=0")
    science_dms = _read_mirrors(parser, "DM_science")
    if science_dms:
        if len(science_dms) != 1 or len(config.mirrors) != 1:
            raise ValueError(
                "The HO model requires one common DM and one science DM when [DM_science] is supplied"
            )
        config = replace(config, mirrors=config.mirrors + science_dms)
    tilt_removal = parser.get(section, "TipTiltRemoval", fallback="none").strip()
    if tilt_removal.startswith(("'", '"')) and tilt_removal.endswith(tilt_removal[0]):
        tilt_removal = tilt_removal[1:-1]
    geometries = _read_mirror_geometry(
        ini_source, "DM", len(config.mirrors) - len(science_dms)
    ) + _read_mirror_geometry(ini_source, "DM_science", len(science_dms))
    options = {}
    for key, name, unit in (
        ("AirTemperature", "air_temperature", u.K),
        ("AirPressure", "air_pressure", u.Pa),
        ("RelativeHumidity", "relative_humidity", u.percent),
    ):
        value = parser.getfloat("atmosphere", key, fallback=None)
        if value is not None:
            options[name] = value * unit
    if parser.has_option("atmosphere", "CiddorCompressibility"):
        options["ciddor_compressibility"] = parser.getboolean("atmosphere", "CiddorCompressibility")
    spot_size = _scalar(parser, "sensor_LO", "SpotPSFSize", u.pix)
    spot_scale = _scalar(parser, "sensor_LO", "SpotPSFPixelScale", u.mas / u.pix)
    if spot_size is not None or spot_scale is not None:
        options["spot_psf_grid"] = DetectorConfig(field_of_view=spot_size, pixel_scale=spot_scale)
    return HoPsfConfiguration.from_config(
        config,
        inversion_floor=inversion_floor,
        estimator_regularization=regularization,
        tilt_removal=tilt_removal,
        mirror_geometries=geometries if any(geometries) else (),
        static_opd_sampling=parser.get(
            "telescope", "StaticOPDSampling", fallback=""
        ).strip().strip("'\"") or None,
        detector_origin=parser.get(
            "sensor_science", "DetectorOrigin", fallback="fft"
        ).strip().strip("'\""),
        residual_high_order_loop=_read_loop(parser, "HO", "RTC_science"),
        **options,
    )


def _diffraction_fft_side(pupil_pitch, period, image_side):
    return max(image_side, 2 * round(period / (2 * pupil_pitch)))


def _varying_opd(illuminated_opd):
    return np.any(illuminated_opd != illuminated_opd[0])


def _diffraction_image(amplitude, pupil_pitch, period, image_side, detector_origin):
    """Sample the squared pupil transform, then crop at the selected origin."""
    pupil_side = len(amplitude)
    if pupil_side * pupil_pitch > period:
        raise ValueError(
            "science detector pixel scale gives a Fourier period smaller than the pupil grid"
        )

    fft_side = _diffraction_fft_side(pupil_pitch, period, image_side)
    pitch_ratio = period / (fft_side * pupil_pitch)
    if not np.isclose(pitch_ratio, 1.0, rtol=0.0, atol=8 * np.finfo(float).eps):
        optical_side = min(fft_side, round(pupil_side / pitch_ratio))
        offset = ((pupil_side - 1) - pitch_ratio * (optical_side - 1)) / 2
        amplitude = affine_transform(
            amplitude,
            np.eye(2) * pitch_ratio,
            offset=offset,
            output_shape=(optical_side, optical_side),
            order=1,
            mode="grid-constant",
        )

    full_flux = float(fft_side**2 * np.sum(amplitude**2))
    if not np.isfinite(full_flux) or full_flux <= 0:
        raise ValueError("The sampled pupil must have finite positive full-plane flux")

    return diffraction_image(
        amplitude, fft_side, image_side, detector_origin
    ), full_flux


@dataclass(frozen=True)
class _PreparedOptics:
    detector_origin: str
    image_side: int
    pupil: OpticalPupil
    field: np.ndarray | None = None
    original_map: OriginalMapOptics | None = None
    high_lags: tuple[np.ndarray, np.ndarray] | None = None


@dataclass(frozen=True)
class _PhaseResidual:
    """Factored covariance on one field point, including device-resident cross terms."""

    source: tuple[np.ndarray, np.ndarray, np.ndarray]
    basis: np.ndarray
    command_covariance: np.ndarray
    phase_command: np.ndarray | Tensor
    dtype: np.dtype


@dataclass(frozen=True)
class _PreparedFullCorrection:
    """Field-independent host optics for Full `HoPsfModel`."""

    optics: _PreparedOptics
    correction: _PreparedCorrection
    joint: TwoStageCovariance | None
    source: tuple[np.ndarray, np.ndarray, np.ndarray]
    auxiliary_modes: np.ndarray
    tilt_modes: np.ndarray
    basis: np.ndarray
    working_basis: np.ndarray
    common_covariance: np.ndarray | None
    modes: object
    command_means: np.ndarray
    science_shape: tuple[int, int] | None
    chromatic_model: ChromaticPhaseModel
    cutoff: float
    batch_size: int
    probe_pairs: np.ndarray | None

    def phase_command_cross(self, footprints, science_weights, *, precision):
        """Evaluate and contract the CPU queries one atmospheric layer at a time."""
        correction = self.correction
        grid, layers = correction.grid, correction.layers
        lenslets = correction.sensing._lenslets
        pupil = self.optics.pupil
        weights = correction.common_rows
        if self.joint is not None:
            return self.joint.field_cross(
                grid, layers, lenslets, pupil, self.tilt_modes, weights,
                science_weights, footprints, correction.gain, dtype=precision,
            )
        return science_command(
            grid, layers, lenslets, pupil, weights, self.tilt_modes, self.modes,
            self.command_means, footprints, dtype=precision,
        )

    def needs_float64(self, residual, cross, *, cross_pairs=None):
        return phase_pairs_need_float64(
            self.optics.pupil, self.probe_pairs, residual.source, self.basis,
            residual.command_covariance, cross, cross_pairs=cross_pairs,
        )


@dataclass(frozen=True)
class _MpsFullWorkspace:
    """Buffers and directional fits owned by one Full MPS request."""

    optics: MpsPupilOptics
    queries: MpsScienceCommandQueries
    probe_rows: Tensor
    probe_cross_pairs: np.ndarray
    science_fit: Callable | None


class HoPsfModel:
    """Predict high-order PSFs from a resolved optical configuration.

    Supply a caller-owned cache to retain calculated images and compatible optical preparation.
    """

    @dataclass(frozen=True, kw_only=True)
    class Stage:
        """DM response, reconstruction and control for one HO correction stage."""

        dm: BaseDm
        reconstructor: BaseReconstructor
        control: BaseController

    @dataclass(frozen=True, kw_only=True)
    class Components:
        """WFS, common DM stage and optional science DM stage.

        The common stage uses `ProjectedPolcController`. The science stage
        uses `DelayedResidualController` on the common loop clock.
        """

        wfs: BaseWfs
        common_stage: HoPsfModel.Stage
        science_stage: HoPsfModel.Stage | None = None

        def __post_init__(self):
            if not isinstance(self.common_stage.control, ProjectedPolcController):
                raise TypeError("The common stage requires a ProjectedPolcController")
            if self.science_stage is not None and not isinstance(
                self.science_stage.control, DelayedResidualController
            ):
                raise TypeError(
                    "The science stage requires a DelayedResidualController"
                )

    def __init__(
        self,
        *,
        model: Literal["full", "reduced"] = "full",
        components: HoPsfModel.Components | None = None,
        cache: RamCache | None = None,
        backend: str = Backend.CPU,
        precision: str | None = None,
    ):
        """Select scientific components, execution backend and precision.

        Full uses finite Shack–Hartmann sensing, Gaussian DMs, phase
        fitting and closed-loop projected POLC by default. A configured
        science DM adds delayed residual control. Reduced uses modal
        sensing and correction on a compact pupil. Explicit components
        apply only to Full.

        Supply a shared `cache` to reuse calculated images and default
        optical preparation across requests. Full host optics and rendered
        images can be shared between backends at matching precision. Reduced
        host optics can also be shared across precisions. Custom components
        prepare their own state and render their own images.

        CPU defaults to float64. MPS defaults to and requires float32.
        Reduced uses the selected backend and precision for pupil coherence.
        For Full, Metal evaluates the phase–command slope queries and spectral products,
        assembles residual covariance blocks, and integrates pupil pairs.
        Mixed precision uses float32 for science DM spline sampling,
        phase–command slope products, residual covariance blocks and
        pupil-pair integration. Phase–sensor-mean spectral products and
        inverse FFTs use complex64.
        Coordinates, reconstruction solves, command covariance assembly,
        static diffraction and detector transforms stay float64. The CPU
        path sums cross moments in float64. On Metal the slope and mean
        streams are accumulated in float32 and pass directly to pupil
        integration. Returned PSFs have dtype float64. Mixed-precision
        execution screens a sample of pupil pairs on the CPU before image
        formation. If the probe flags a point or its
        float32 render fails a physical check, the model recomputes its
        cross moments and renders once in float64 on the CPU. A failed
        float64 check raises an error.
        """
        if model not in ("full", "reduced"):
            raise ValueError("HO PSF model must be 'full' or 'reduced'")
        if model == "reduced" and components is not None:
            raise ValueError("Custom components require the Full HO PSF model")
        if components is not None and not isinstance(components, self.Components):
            raise TypeError("components must be HoPsfModel.Components")
        if backend not in (Backend.CPU, Backend.MPS):
            raise ValueError("HO PSF backend must be 'cpu' or 'mps'")
        if precision is None:
            precision = Precision.F32 if backend == Backend.MPS else Precision.F64
        if precision not in Precision:
            raise ValueError("HO PSF precision must be 'float64' or 'float32'")
        if backend == Backend.MPS:
            if precision != Precision.F32:
                raise ValueError("HO PSF backend='mps' requires precision='float32'")
            require_mps()
        self._model = model
        self._backend = backend
        self._precision = Precision(precision)
        self._components = components
        if cache is not None and not isinstance(cache, RamCache):
            raise TypeError("cache must be a RamCache")
        self._cache = cache
        self._request_preparation = None
        self._guide_images = False

    @classmethod
    def _for_guides(cls, model, backend, precision, cache=None, *, components=None):
        guide_model = cls(
            model=model, backend=backend, precision=precision, cache=cache, components=components,
        )
        guide_model._guide_images = True
        return guide_model

    @property
    def model(self) -> Literal["full", "reduced"]:
        """The selected high-order correction model."""
        return self._model

    @property
    def backend(self) -> str:
        """The resolved execution backend."""
        return self._backend

    @property
    def precision(self) -> Precision:
        """The resolved numerical precision policy."""
        return self._precision

    def _correction_components(self, config):
        mirrors = len(config.mirrors)
        if mirrors not in (1, 2):
            raise NotImplementedError(
                "HO turbulence currently requires one common DM and accepts at most one science DM"
            )
        if self._components is not None:
            if (self._components.science_stage is not None) != (mirrors == 2):
                raise ValueError(
                    "The science stage must match the configured science DM"
                )
            return self._components
        wfs, dm, reconstructor, control = default_common_components()
        return self.Components(
            wfs=wfs,
            common_stage=self.Stage(
                dm=dm, reconstructor=reconstructor, control=control
            ),
            science_stage=self.Stage(
                dm=GaussianDm(),
                reconstructor=PhaseFitReconstructor(),
                control=DelayedResidualController(),
            )
            if mirrors == 2
            else None,
        )

    def command_layout(
        self, request: HoPsfRequest, *, stage: Literal["common", "science"]
    ) -> CommandLayout:
        """Return the ordered axes of a stage's actuator-by-slope matrix.

        Available with the Full model. Resolve pupil, sensing and mirror
        geometry without preparing the atmospheric prior or running a
        prediction. Raises if the requested stage or required geometry is missing.
        """
        if not isinstance(request, HoPsfRequest):
            raise TypeError("request must be a HoPsfRequest")
        if stage not in ("common", "science"):
            raise ValueError("stage must be 'common' or 'science'")
        if self.model == "reduced":
            raise ValueError("A physical command layout requires the Full HO PSF model")
        config = request.config
        if config.pupil is None:
            raise ValueError("HO command layout requires a resolved pupil")
        if config.telescope is None or config.telescope.diameter is None:
            raise ValueError("HO command layout requires a telescope diameter")
        components = self._correction_components(config)
        selected = (
            components.common_stage if stage == "common" else components.science_stage
        )
        if selected is None:
            raise ValueError("The configuration has no science DM")
        sensing = prepare_sensing(config, components.wfs)
        dm = prepare_dm(config, selected, int(stage == "science"))
        return CommandLayout(
            actuator_positions=dm.actuator_positions, slopes=sensing.layout
        )

    def predict(self, request: HoPsfRequest) -> HoPsfPrediction:
        """Evaluate the field at one wavelength on the configured detector.

        The diffraction calculation requires a resolved pupil and telescope
        diameter, science directions and wavelength, and a pixel scale and
        positive even FieldOfView. With atmosphere present, the calculation
        in Full also requires a common DM, guiding inputs, and the common
        high-order loop. A fitted common reconstructor requires fitting directions and
        weights. The nominal square lenslet grid must span the
        telescope diameter. The Fourier period, wavelength divided by pixel
        angle in radians, must span a positive even number of lenslet pitches.
        A map with varying static OPD across the illuminated pupil requires
        a static sampling policy. The residual high-order loop supplies the
        science DM gain and its delay in common-loop frames. Zero residual-loop
        gain disables the science DM correction.

        With atmosphere present, Reduced uses the configured laser beacons,
        a common HO loop, a fitting field and the Reduced grid settings. Its optional
        science loop uses unit gain and a one-frame delay on the common HO
        clock. It uses the original sampled pupil and static OPD map, with an
        even Fourier period in pupil
        samples. With ``tilt_removal="pupil_fit"``, Reduced fits tilt with
        equal sample weights. Full weights the fit by pupil intensity.
        Both models share the diffraction-only calculation.
        """
        return self._predict(request)

    def predict_sampling_uncertainty(
        self, request: HoPsfRequest, prediction: HoPsfPrediction, *, exposures: u.Quantity,
    ) -> Mapping[str, UncertaintyMetricPrediction]:
        """Predict sampling uncertainty of the Full, tilt-removed HO images.

        Supply the mean prediction for the same configured field, wavelength,
        and geometrically centred detector. Exposure durations are a vector
        of whole HO frames. The returned metric variances have shape
        (exposure, field) and use the supplied images for their metric means.
        """
        if self.model != "full":
            raise ValueError("HO sampling uncertainty requires model='full'")
        if not isinstance(request, HoPsfRequest) or not isinstance(prediction, HoPsfPrediction):
            raise TypeError("Supply a HoPsfRequest and its HoPsfPrediction")
        config = request.config
        if config.tilt_removal != "pupil_fit" or config.detector_origin != "geometric":
            raise ValueError("HO sampling requires geometrically centred, tilt-removed PSFs")
        side, _, metadata = self._science_layout(config)
        if (prediction.psfs.shape != (len(config.science_sources.directions), side, side)
                or not u.allclose(prediction.positions, config.science_sources.directions, atol=1e-8 * u.arcsec)
                or not u.allclose(prediction.metadata.wavelength, metadata.wavelength, rtol=1e-9)
                or not u.isclose(prediction.metadata.pixel_scale, metadata.pixel_scale, rtol=1e-9)
                or not u.isclose(prediction.metadata.tel_diameter, metadata.tel_diameter, rtol=1e-9)):
            raise ValueError("HO prediction does not match the requested field and detector")
        exposures = _quantity(exposures, u.s, "exposures", 1)
        if not len(exposures):
            raise ValueError("HO sampling requires at least one exposure")
        from .._joint_sampling import ho_uncertainty

        return ho_uncertainty(config, prediction, exposures, backend=self.backend)

    def predict_ngs(
        self, config: HoPsfConfiguration, *, positions: u.Quantity,
    ) -> HoPsfPrediction:
        """Render incident-normalized NGS spots at the configured guide sampling.

        Positions are Cartesian angular pairs at the LO wavelength. The
        guide path uses the common pupil OPD and common mirror correction.
        A supplied cache stores the same guide images and optics used by LO.
        """
        if not isinstance(config, HoPsfConfiguration):
            raise TypeError("config must be a HoPsfConfiguration")
        positions = _quantity(positions, u.arcsec, "positions", 2)
        if positions.shape[1] != 2 or not len(positions):
            raise ValueError("positions must contain at least one angular x/y pair")
        guide = self._for_guides(
            self.model, self.backend, self.precision, self._cache, components=self._components,
        )
        keys = None
        if self._cache is not None and self._components is None:
            keys = CacheKeys(config._cache_keys, self.model, self.precision)
        images, metadata = _render_guide_images(config, positions, guide, keys)
        return HoPsfPrediction(
            positions=positions, psfs=_immutable_psf_cube(images), metadata=metadata, full_flux=1.0,
        )


    def predict_ngs_sampling_uncertainty(
        self, config: HoPsfConfiguration, prediction: HoPsfPrediction, *, exposures: u.Quantity,
    ) -> Mapping[str, UncertaintyMetricPrediction]:
        """Predict Full sampling uncertainty for the tilt-removed guide images.

        Supply the configuration and prediction from `predict_ngs()`. The
        calculation uses the common mirror and the resolved NGS detector.
        """
        guide = _guide_configuration(config, prediction.positions)
        request = HoPsfRequest(config=guide)
        return self.predict_sampling_uncertainty(request, prediction, exposures=exposures)

    def _predict(
        self, request: HoPsfRequest, *, provider: ScienceHoLookup | None = None, cache_keys=None,
    ):
        if not isinstance(request, HoPsfRequest):
            raise TypeError("request must be a HoPsfRequest")
        if provider is None:
            config = request.config
            if (
                cache_keys is None and self._components is None
                and (self._cache is not None or self._request_preparation is not None)
            ):
                cache_keys = CacheKeys(config._cache_keys, self.model, self.precision)
            return self._predict_analytical(request, cache_keys)
        return _lookup_science_ho(request.config, provider)

    @staticmethod
    def _science_layout(config):
        if config.pupil is None:
            raise ValueError("HO PSF prediction requires a resolved pupil")
        if config.telescope is None or config.telescope.diameter is None:
            raise ValueError("HO PSF prediction requires a telescope diameter")
        sources = config.science_sources
        if sources is None or sources.directions is None:
            raise ValueError("HO PSF prediction requires science field directions")
        if sources.wavelengths is None or len(sources.wavelengths) != 1:
            raise ValueError("HO PSF prediction requires one science wavelength")
        detector = config.science_detector
        if (
            detector is None
            or detector.pixel_scale is None
            or detector.field_of_view is None
        ):
            raise ValueError(
                "HO PSF prediction requires science detector PixelScale and FieldOfView"
            )
        image_side = detector.field_of_view.to_value(u.pix)
        if image_side % 2 != 0:
            raise ValueError(
                "Science detector FieldOfView must be a positive even pixel count"
            )

        if config.atmosphere is None and (
            config.mirrors or config.residual_high_order_loop is not None
        ):
            raise NotImplementedError(
                "Diffraction-only prediction requires no mirror correction"
            )
        wavelength = sources.wavelengths[0]
        pixel_scale = detector.pixel_scale * u.pix
        period = wavelength.to_value(u.m) / pixel_scale.to_value(u.rad)
        metadata = PsfMetadata(
            wavelength=wavelength,
            pixel_scale=pixel_scale,
            tel_diameter=config.telescope.diameter,
            tel_pupil=u.Quantity(config.pupil.amplitude, u.one, copy=False),
        )
        return int(image_side), period, metadata

    def _prepare_reduced(self, config, period, wave, image_side, cache_keys):
        from ._reduced import prepare_reduced

        return self._optical_preparation(
            prepare_reduced, cache_keys, config, period, wave, image_side,
        )

    def _optical_preparation(self, prepare, cache_keys, config, period, wave, image_side, *args):
        cache = self._cache
        local = self._request_preparation
        if cache_keys is None or self._components is not None or (cache is None and local is None):
            return prepare(config, period, wave, image_side, *args)

        if self._guide_images:
            entry_name = "ngs_optics"
            key = cache_keys.ngs_optics()
            policy = "ram_and_disk"
        else:
            policy = "warmup_only"
            self._validate_science_loop(config)
            if period is None:
                entry_name = "sampling_optics"
                key = cache_keys.sampling_optics(wavelength=wave)
            else:
                entry_name = "science_optics"
                key = cache_keys.science_optics(wavelength=wave)

        local_key = (entry_name, *key)
        if local is not None and local_key in local:
            return local[local_key]
        if cache is None:
            value = prepare(config, period, wave, image_side, *args)
        else:
            value = cache.get_or_compute(
                entry_name, key, prepare, config, period, wave, image_side, *args, policy=policy,
            )
        if local is not None:
            local[local_key] = value
        return value

    def _predict_analytical(self, request, cache_keys):
        config = request.config
        image_side, period, metadata = self._science_layout(config)
        positions = config.science_sources.directions
        wave = metadata.wavelength.to_value(u.m)
        if self._cache is None or self._components is not None or not len(positions):
            images, full_flux = self._render_images(config, period, wave, image_side, cache_keys)
            psfs = np.frombuffer(images.tobytes(), dtype=images.dtype).reshape(images.shape)
        else:
            entries = self._cached_image_entries(config, period, wave, image_side, cache_keys)
            image, full_flux = entries[0]
            if config.atmosphere is None:
                psfs = np.frombuffer(image.tobytes(), dtype=image.dtype).reshape(image.shape)
            else:
                psfs = _immutable_psf_cube([pixels for pixels, _ in entries])
        if psfs.ndim == 2:
            psfs = np.broadcast_to(psfs, (len(positions), *psfs.shape))
        return HoPsfPrediction(
            positions=positions, psfs=psfs, metadata=metadata, full_flux=full_flux
        )

    def _predict_guide_images(self, config, cache_keys):
        """Return incident-normalized images by reference for LO sensing."""
        image_side, period, metadata = self._science_layout(config)
        wave = metadata.wavelength.to_value(u.m)
        if self._cache is not None and self._components is None:
            entries = self._cached_image_entries(config, period, wave, image_side, cache_keys)
            return tuple(image for image, _ in entries), metadata

        images, full_flux = self._render_images(config, period, wave, image_side, cache_keys)
        if full_flux != 1.0:
            images /= full_flux
        images.setflags(write=False)
        if images.ndim == 2:
            return (images,) * len(config.science_sources.directions), metadata
        return tuple(images), metadata

    def _render_images(self, config, period, wavelength, image_side, cache_keys):
        if config.atmosphere is not None and self.model == "reduced":
            prepared = self._prepare_reduced(config, period, wavelength, image_side, cache_keys)
            return prepared.predict(
                config.science_sources.directions, image_side, precision=self.precision,
            )
        return self._predict_full(config, period, wavelength, image_side, cache_keys)

    def _cache_image(self, image, full_flux):
        if self._guide_images:
            # Sensing consumes incident-normalized images on every use.
            value = image / full_flux if full_flux != 1.0 else image.copy()
            full_flux = 1.0
        else:
            value = image.copy()
        value.setflags(write=False)
        return value, full_flux

    def _cached_image_entries(self, config, period, wavelength, image_side, cache_keys):
        cache = self._cache
        science = config.science_sources
        points = (
            (None,) if config.atmosphere is None
            else tuple(map(_field_point_key, science.directions.to_value(u.arcsec)))
        )
        if self._guide_images:
            entry_name = "ngs_ho_psf"
            keys = [cache_keys.ngs_ho_psf(ngs=point) for point in points]
        else:
            entry_name = "science_ho_psf"
            self._validate_science_loop(config)
            keys = [cache_keys.science_ho_psf(wavelength=wavelength, point=point) for point in points]

        if config.atmosphere is None:
            # Diffraction is common to the entire field.
            entry = cache.get_or_compute(
                entry_name, keys[0],
                lambda *args: self._cache_image(*self._render_images(*args)),
                config, period, wavelength, image_side, cache_keys,
                policy=_HO_IMAGE_CACHE_POLICY,
            )
            return (entry,) * len(science.directions)

        entries = [(_HO_IMAGE_CACHE_POLICY, (entry_name, *key)) for key in keys]
        rows = {entry: row for row, entry in enumerate(entries)}
        images = {key: cache._get(key) for key in rows}
        missing = [key for key, image in images.items() if image is _MISS]
        if missing:
            # Render the misses together. Cache standalone rows so retaining
            # one image does not retain the entire rendered cube.
            positions = science.directions[[rows[key] for key in missing]]
            subset = replace(
                science, directions=positions, zenith=None, azimuth=None, magnitudes=None,
            )
            rendered, full_flux = self._render_images(
                config._with_prediction_axes(science_sources=subset), period, wavelength, image_side, cache_keys,
            )
            for key, image in zip(missing, rendered, strict=True):
                images[key] = self._cache_image(image, full_flux)
                cache._store(key, images[key])
        return tuple(images[entry] for entry in entries)

    def _render_reduced_field(self, prepared, field, image_side, key):
        """Render a point with the field response already needed for uncertainty."""
        if key is None:
            return prepared.render(field, image_side)

        image, _ = self._cache.get_or_compute(
            "science_ho_psf", key,
            lambda: self._cache_image(prepared.render(field, image_side), prepared.full_flux),
            policy=_HO_IMAGE_CACHE_POLICY,
        )
        return image

    def _predict_full(self, config, period, wavelength, image_side, cache_keys):
        opd = config.pupil.science_path_opd.to_value(u.m)
        amplitude = config.pupil.amplitude
        illuminated = amplitude > 0
        illuminated_opd = opd[illuminated]
        phase = None
        if _varying_opd(illuminated_opd):
            if config.static_opd_sampling is None:
                raise ValueError("Varying static OPD requires static_opd_sampling")
            illuminated_opd -= illuminated_opd[0]
            illuminated_opd -= np.average(
                illuminated_opd, weights=amplitude[illuminated] ** 2
            )
            phase = np.zeros_like(opd)
            phase[illuminated] = 2 * np.pi * illuminated_opd / wavelength
        if config.atmosphere is not None:
            return self._predict_corrected(
                config,
                period,
                wavelength,
                image_side,
                phase,
                cache_keys,
            )
        if phase is None:
            return _diffraction_image(
                amplitude, config.pupil.pitch.to_value(u.m), period, image_side,
                config.detector_origin,
            )
        return static_diffraction(config, phase, period, image_side)

    def _validate_science_loop(self, config):
        # An explicitly supplied rate must match the common clock, including on a cache hit.
        command = config.residual_high_order_loop
        if command is None or command.frame_rate is None:
            return

        if self.model == "reduced":
            from ._reduced import has_directional_modal_correction

            has_directional_modal_correction(config)
        else:
            DelayedResidualController().prepare(
                loop=command,
                common_frame_interval=getattr(config.high_order_loop, "frame_interval", None),
            )

    def _prepare_full(self, config, period, wavelength, image_side, phase):
        """Prepare the field-independent Full correction for one optical grid."""
        dtype = np.dtype(self.precision)
        components = self._correction_components(config)
        # Keep the pupil quadrature fixed for detector crops of the native image.
        original_map = (
            phase is not None and config.static_opd_sampling == "original_map"
        )
        fft_side = (
            config.full_optical_grid_size
            if original_map
            else max(config.full_optical_grid_size, image_side)
        )
        correction = prepare_correction(
            config, period, wavelength, fft_side, components, dtype=dtype
        )
        grid, layers = correction.grid, correction.layers
        lenslets = correction.sensing._lenslets
        weights = correction.common_rows
        temporal_covariance = correction.prior._temporal_covariance
        interaction = correction.common_dm.slope_response(correction.sensing)
        pupil = OpticalPupil(
            config.pupil.amplitude,
            config.pupil.pitch.to_value(u.m) * len(config.pupil.amplitude),
            period,
            fft_side,
            config.tilt_removal,
        )
        basis = correction.common_dm._projected_phase(pupil)
        tilt_modes = pupil.fit_modes(len(grid.fx))
        auxiliary_modes = pupil.fit_modes(fft_side)
        atmospheric = pupil.stationary_moments(
            sum(layer.power for layer in layers), tilt_modes
        )
        completion = AtmosphericPhaseModel.tail(grid, pupil)
        source = tuple(a + b for a, b in zip(atmospheric, completion, strict=True))
        cutoff = 1 / (2 * config.mirrors[0].pitch.to_value(u.m))
        optics = field = high_lags = None
        if original_map:
            pitch = config.pupil.pitch.to_value(u.m)
            fine_side = original_map_side(
                period, pitch, len(config.pupil.amplitude), image_side
            )
            optics = OriginalMapOptics(
                pupil, config.pupil.amplitude, phase, pitch, fine_side
            )
            high = sum(layer.power for layer in layers) * (
                np.hypot(grid.fx, grid.fy) > cutoff
            )
            high_lags = (
                covariance_kernel(high, fft_side) + completion[0],
                covariance_kernel(high, fine_side)
                + AtmosphericPhaseModel.tail_lags(grid, fine_side),
            )
        elif phase is not None:
            field = resampled_field(pupil, config.pupil.amplitude, phase)
        gain = correction.gain
        joint = covariance = None
        modes = None
        if gain:
            joint = TwoStageCovariance.prepare(
                grid,
                layers,
                lenslets,
                interaction,
                weights,
                temporal_covariance,
                correction.residual_control,
                correction.common_control,
            )
            basis = np.column_stack(
                (basis, correction.science_dm._projected_phase(pupil))
            )
            command_means = joint.common_means
        else:
            covariance, modes, command_means = command_moments(
                grid,
                layers,
                lenslets,
                interaction,
                weights,
                temporal_covariance,
                correction.common_control,
            )
        working_basis = basis.astype(dtype, copy=False)
        probe_pairs = precision_probe_pairs(pupil) if dtype == np.float32 else None
        prepared = _PreparedOptics(
            config.detector_origin, image_side, pupil, field, optics, high_lags
        )
        science_shape = None
        if gain:
            science_shape = (
                len(correction.science_dm.actuator_positions),
                lenslets.slope_count,
            )
        return _PreparedFullCorrection(
            optics=prepared,
            correction=correction,
            joint=joint,
            source=source,
            auxiliary_modes=auxiliary_modes,
            tilt_modes=tilt_modes,
            basis=basis,
            working_basis=working_basis,
            common_covariance=covariance,
            modes=modes,
            command_means=command_means,
            science_shape=science_shape,
            chromatic_model=ChromaticPhaseModel(config, wavelength),
            cutoff=cutoff,
            batch_size=_phase_command_batch_size(len(basis), len(weights)),
            probe_pairs=probe_pairs,
        )

    def _mps_workspace(self, state):
        local = self._request_preparation
        if local is None or self._components is not None:
            return self._prepare_mps_workspace(state)
        # The same request owns both the host state and the workspace.
        key = ("full-ho-metal", id(state))
        if key not in local:
            local[key] = self._prepare_mps_workspace(state)
        return local[key]

    def _prepare_mps_workspace(self, state):
        correction = state.correction
        prepared = state.optics
        pupil = prepared.pupil
        queries = MpsScienceCommandQueries(
            correction.grid, correction.layers, correction.sensing._lenslets,
            pupil, state.tilt_modes, correction.common_rows, state.command_means,
            state.joint, correction.gain,
        )
        field = prepared.field if prepared.original_map is None else prepared.original_map.field
        metal = MpsPupilOptics(pupil, state.working_basis, field)
        rows, cross_pairs = np.unique(state.probe_pairs, return_inverse=True)
        science_fit = None
        if state.science_shape is not None:
            science_fit = correction.science_reconstructor._bind_directional_fit(state.science_shape)
        return _MpsFullWorkspace(
            optics=metal,
            queries=queries,
            probe_rows=metal.x.new_tensor(rows),
            probe_cross_pairs=cross_pairs.reshape(state.probe_pairs.shape),
            science_fit=science_fit,
        )

    @staticmethod
    def _cpu_field_covariances(state, sky_directions, directions, *, precision):
        """Fit and contract each group of directions serially on CPU."""
        reconstructor = state.correction.science_reconstructor
        science_fit = None
        if state.science_shape is not None:
            science_fit = reconstructor._bind_directional_fit(state.science_shape)
        for start in range(0, len(directions), state.batch_size):
            batch = slice(start, start + state.batch_size)
            weights = science_fit(sky_directions[batch]) if science_fit is not None else None
            footprints = layer_footprints(state.correction.layers, directions[batch])
            cross = state.phase_command_cross(footprints, weights, precision=precision)
            yield batch, weights, cross, state.optics, Backend.CPU

    def _mps_field_covariances(self, state, sky_directions, directions):
        """Fit the science commands ahead on CPU while Metal evaluates the field."""
        workspace = self._mps_workspace(state)
        queries = workspace.queries
        batch_size = min(state.batch_size, queries.direction_batch_size)
        with _field_batches(sky_directions, batch_size, workspace.science_fit) as batches:
            for batch, take_weights in batches:
                terms = queries.field_terms(directions[batch], modes=state.modes, joint=state.joint)
                weights = take_weights() if take_weights is not None else None
                cross = queries.phase_command_cross(terms, weights)
                del terms
                yield batch, weights, cross, workspace, Backend.MPS

    def _predict_corrected(self, config, period, wavelength, image_side, phase, cache_keys):
        """Evaluate the field with compatible Full optical preparation."""
        state = self._optical_preparation(
            self._prepare_full, cache_keys, config, period, wavelength, image_side, phase,
        )
        prepared, correction, joint = state.optics, state.correction, state.joint
        pupil, optics = prepared.pupil, prepared.original_map
        grid, layers = correction.grid, correction.layers
        dtype = np.dtype(self.precision)
        sky_directions = config.science_sources.directions.to(u.rad)
        azimuths = science_azimuths(config.science_sources)
        directions = tangent_directions(sky_directions.value)
        images = np.empty((len(directions), image_side, image_side))
        with equivalence_scope("field_phase_command_covariance") as field_scope:
            groups = dispatch(
                "ho_field_covariances",
                self.backend,
                self.precision,
                {
                    (Backend.CPU, Precision.F32): self._cpu_field_covariances,
                    (Backend.CPU, Precision.F64): self._cpu_field_covariances,
                    (Backend.MPS, Precision.F32): self._mps_field_covariances,
                },
                state,
                sky_directions,
                directions,
                equivalence=Equivalence(skip="Backends yield differently partitioned groups and optics"),
            )
            with closing(groups):
                for batch, science_weights, cross, pupil_optics, backend in groups:
                    for index, (image, azimuth, phase_command) in enumerate(
                        zip(images[batch], azimuths[batch], cross, strict=True)
                    ):
                        field_scope.result(
                            phase_command,
                            equivalence=Equivalence(summarize=_ho_array_summary, rtol=1e-5, atol=1e-12),
                        )
                        command_covariance = (
                            state.common_covariance if science_weights is None
                            else joint.command_covariance(science_weights[index])
                        )
                        chromatic = state.chromatic_model.power(
                            grid, layers, pupil.side, state.cutoff, azimuth
                        )
                        phase_residual = self._calculate_phase_residual(
                            pupil,
                            state.source,
                            chromatic,
                            state.auxiliary_modes,
                            state.working_basis,
                            command_covariance,
                            phase_command,
                            dtype,
                        )
                        with equivalence_scope(
                            "pupil_coherence", key=batch.start + index,
                        ) as coherence_scope:
                            try:
                                lags = dispatch(
                                    "ho_pupil_coherence_lags",
                                    backend,
                                    self.precision,
                                    {
                                        (Backend.CPU, Precision.F32): self._cpu_coherence_lags,
                                        (Backend.CPU, Precision.F64): self._cpu_coherence_lags,
                                        (Backend.MPS, Precision.F32): self._mps_coherence_lags,
                                    },
                                    state,
                                    pupil_optics,
                                    phase_residual,
                                    # Match the backend that prepared the pupil optics.
                                    fallbacks={Backend.MPS: None},
                                    equivalence=Equivalence(skip="Backends use different prepared optics and retry paths"),
                                )
                                if lags is not None:
                                    image[:] = self._image_from_lags(prepared, lags)
                            except InvalidCovarianceOptics:
                                if state.probe_pairs is None:
                                    raise
                                lags = None
                            if lags is None:
                                # Rebuild the cross moments for this point before rendering in
                                # float64. The fitted commands and joint covariance can be reused.
                                point = slice(index, index + 1)
                                point_weights = (
                                    None if science_weights is None else science_weights[point]
                                )
                                precise_cross = state.phase_command_cross(
                                    layer_footprints(layers, directions[batch][point]),
                                    point_weights, precision=Precision.F64
                                )[0]
                                phase_residual = replace(
                                    phase_residual,
                                    basis=state.basis,
                                    phase_command=precise_cross,
                                    dtype=np.dtype(np.float64),
                                )
                                lags = self._cpu_coherence_lags(state, prepared, phase_residual)
                                image[:] = self._image_from_lags(prepared, lags)
                            coherence_scope.result(
                                lags,
                                equivalence=Equivalence(summarize=_ho_array_summary, rtol=1e-5, atol=1e-12),
                            )
        flux = pupil.full_flux if optics is None else optics.full_flux
        return images, flux

    @staticmethod
    def _calculate_phase_residual(
        pupil,
        source,
        chromatic,
        auxiliary_modes,
        basis,
        command_covariance,
        phase_command,
        dtype,
    ):
        """Combine the atmospheric and command moments for one science direction."""
        extra = pupil.stationary_moments(chromatic.sum(axis=0), auxiliary_modes)
        field_source = tuple(a + b for a, b in zip(source, extra, strict=True))
        return _PhaseResidual(
            field_source, basis, command_covariance, phase_command, dtype
        )

    @staticmethod
    def _cpu_coherence_lags(state, prepared, phase_residual):
        """Return signed lags, or None when the point needs float64 cross moments."""
        if phase_residual.dtype == np.float32 and state.needs_float64(
            phase_residual, phase_residual.phase_command
        ):
            return None
        residual = ResidualCovariance(
            prepared.pupil, phase_residual.source, phase_residual.basis,
            phase_residual.command_covariance, phase_residual.phase_command,
            dtype=phase_residual.dtype,
        )
        field = prepared.field if prepared.original_map is None else prepared.original_map.field
        return _optics.coherence_lags(prepared.pupil, residual, field)

    @staticmethod
    def _mps_coherence_lags(state, workspace, phase_residual):
        """Probe the sampled rows on CPU and integrate the full cross moments on Metal."""
        cross = phase_residual.phase_command[workspace.probe_rows].cpu().numpy()
        if state.needs_float64(phase_residual, cross, cross_pairs=workspace.probe_cross_pairs):
            return None
        return workspace.optics.coherence_lags(
            phase_residual.source, phase_residual.command_covariance, phase_residual.phase_command,
        )

    @staticmethod
    def _image_from_lags(prepared, lags):
        if prepared.original_map is None:
            return image_from_signed_lags(
                lags, prepared.pupil.side, prepared.image_side, prepared.detector_origin,
            )
        return prepared.original_map.image_from_lags(
            lags, prepared.image_side, prepared.detector_origin, prepared.high_lags,
        )
