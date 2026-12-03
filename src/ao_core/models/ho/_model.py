"""High-order PSF prediction on a configured science detector grid."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from functools import partial
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np
from astropy import units as u
from astropy.io import fits
from scipy.ndimage import affine_transform

from ao_core.stats import PsfMetadata

if TYPE_CHECKING:
    from torch import Tensor

from ...io.ini import IniSource, resolve_ini_path
from .._physical_config import _read_loop, _read_mirrors
from .._units import _PhysicalRecord, _quantity
from ..config import Configuration, LoopConfig
from ._atmosphere import AtmosphericPhaseModel, science_azimuths
from ._chromatic import ChromaticPhaseModel
from ._common import (
    _field_batches,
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
from ._covariance import command_moments, science_command
from ._metal import MpsPupilOptics, require_mps
from ._metal_queries import MpsScienceCommandQueries
from ._optics import (
    NATIVE_OPTICAL_SIDE,
    InvalidCovarianceOptics,
    OpticalPupil,
    ResidualCovariance,
    coherence_image,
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
    stars = tuple(
        replace(
            star,
            ho_psf=image / result.full_flux,
            ho_pixel_scale=result.metadata.pixel_scale / u.pix,
        )
        for star, image in zip(config.ngs, result.psfs, strict=True)
    )
    return replace(config, ngs=stars)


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


def _read_mirror_geometry(ini_source, section, mirror_count, pupil):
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
        with np.load(path) as data:
            geometry = MirrorGeometry(
                actuator_axis=data["axis_m"] * u.m,
                valid_mask=data["valid_actuators"].astype(bool),
                pupil_x=data["pupil_x_m"] * u.m,
                pupil_y=data["pupil_y_m"] * u.m,
                pupil_mask=data["pupil_mask"],
                fit_cutoff=float(data["fit_cutoff"]),
            )
    elif path.suffix.lower() == ".fits":
        if pupil is None:
            raise ValueError(f"{section}.{key} requires a resolved pupil")
        with fits.open(path) as data:
            axis = data["ACTUATOR_AXIS"].data * u.m
            valid = data["VALID_ACTUATORS"].data.astype(bool)
            x = data["PUPIL_X"].data * u.m
            y = data["PUPIL_Y"].data * u.m
        padding = (np.array([len(y), len(x)]) - pupil.amplitude.shape) // 2
        geometry = MirrorGeometry(
            actuator_axis=axis,
            valid_mask=valid,
            pupil_x=x,
            pupil_y=y,
            pupil_mask=np.pad(pupil.amplitude, [(int(p), int(p)) for p in padding]),
        )
    else:
        raise ValueError(f"{section}.{key} must reference an NPZ or FITS file")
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
        ini_source, "DM", len(config.mirrors) - len(science_dms), config.pupil
    ) + _read_mirror_geometry(ini_source, "DM_science", len(science_dms), config.pupil)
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


def _diffraction_image(amplitude, pupil_pitch, period, image_side, detector_origin):
    """Sample the squared pupil transform, then crop at the selected origin."""
    pupil_side = len(amplitude)
    if pupil_side * pupil_pitch > period:
        raise ValueError(
            "science detector pixel scale gives a Fourier period smaller than the pupil grid"
        )

    fft_side = max(image_side, 2 * round(period / (2 * pupil_pitch)))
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
    config: HoPsfConfiguration
    period: float
    image_side: int
    phase: np.ndarray | None
    pupil: OpticalPupil | None = None
    field: np.ndarray | None = None
    original_map: OriginalMapOptics | None = None
    high_lags: tuple[np.ndarray, np.ndarray] | None = None
    metal: MpsPupilOptics | None = None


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
    """Field-independent correction and render state for Full `HoPsfModel`."""

    optics: _PreparedOptics
    correction: _PreparedCorrection
    joint: TwoStageCovariance | None
    source: tuple[np.ndarray, np.ndarray, np.ndarray]
    auxiliary_modes: np.ndarray
    tilt_modes: np.ndarray
    basis: np.ndarray
    working_basis: np.ndarray
    common_covariance: np.ndarray | None
    phase_command_cross: Callable
    science_matrices: Callable | None
    chromatic_model: ChromaticPhaseModel
    cutoff: float
    batch_size: int
    metal_queries: MpsScienceCommandQueries | None
    probe_pairs: np.ndarray | None
    probe_rows: Tensor | None
    probe_cross_pairs: np.ndarray | None


class _HoOutput(Enum):
    REDUCED_FIELDS = auto()


class HoPsfModel:
    """Predict high-order PSFs from a resolved optical configuration.

    Reuse a model sequentially to retain its most recent default Full correction.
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
        backend: Literal["cpu", "mps"] = "cpu",
        precision: Literal["float64", "float32"] | None = None,
    ):
        """Select scientific components, execution backend and precision.

        Full uses finite Shack–Hartmann sensing, Gaussian DMs, phase
        fitting and closed-loop projected POLC by default. A configured
        science DM adds delayed residual control. Reduced uses modal
        sensing and correction on a compact pupil. Explicit components
        apply only to Full.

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
        if backend not in ("cpu", "mps"):
            raise ValueError("HO PSF backend must be 'cpu' or 'mps'")
        if precision is None:
            precision = "float32" if backend == "mps" else "float64"
        if precision not in ("float64", "float32"):
            raise ValueError("HO PSF precision must be 'float64' or 'float32'")
        if backend == "mps":
            if precision != "float32":
                raise ValueError("HO PSF backend='mps' requires precision='float32'")
            require_mps()
        self._model = model
        self._backend = backend
        self._precision = precision
        self._components = components
        self._full_correction = None
        self._reduced_correction = None

    @property
    def model(self) -> Literal["full", "reduced"]:
        """The selected high-order correction model."""
        return self._model

    @property
    def backend(self) -> Literal["cpu", "mps"]:
        """The resolved execution backend."""
        return self._backend

    @property
    def precision(self) -> Literal["float64", "float32"]:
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

        With atmosphere present, Reduced uses four laser beacons, a common
        HO loop, a fitting field and the Reduced grid settings. Its optional
        science loop uses unit gain and a one-frame delay on the common HO
        clock. It uses the original sampled pupil and static OPD map, with an
        even Fourier period in pupil
        samples. With ``tilt_removal="pupil_fit"``, Reduced fits tilt with
        equal sample weights. Full weights the fit by pupil intensity.
        Both models share the diffraction-only calculation.
        """
        prediction, _, _ = self._predict(request)
        return prediction

    def _predict(
        self,
        request: HoPsfRequest,
        *,
        provider: ScienceHoLookup | None = None,
        requested_outputs: tuple[_HoOutput, ...] = (),
    ):
        if not isinstance(request, HoPsfRequest):
            raise TypeError("request must be a HoPsfRequest")
        if provider is None:
            return self._predict_analytical(request, requested_outputs=requested_outputs)

        prediction = _lookup_science_ho(request.config, provider)
        if _HoOutput.REDUCED_FIELDS in requested_outputs:
            prepared, fields = self._prepare_reduced_fields(request.config, prediction)
            return prediction, prepared, fields
        return prediction, None, ()

    def _predict_analytical(self, request, *, requested_outputs):
        config = request.config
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
        wave = wavelength.to_value(u.m)
        retain_fields = _HoOutput.REDUCED_FIELDS in requested_outputs
        prepared, fields = None, ()
        if config.atmosphere is not None and self.model == "reduced":
            from ._reduced import prepare_reduced

            key = self._full_correction_key(config, period, wave, image_side) + (
                config.sampling_uncertainty_model,
            )
            cached = self._reduced_correction
            if cached is not None and cached[0] == key:
                prepared = cached[1]
            else:
                self._reduced_correction = None
                del cached
                prepared = prepare_reduced(config, period, wave, int(image_side))
                self._reduced_correction = key, prepared
            images, full_flux, fields = prepared.predict(
                config,
                int(image_side),
                backend=self.backend,
                precision=self.precision,
                retain_fields=retain_fields,
            )
        else:
            images, full_flux = self._predict_full(
                config, period, wave, int(image_side)
            )
        psfs = np.frombuffer(images.tobytes(), dtype=images.dtype).reshape(images.shape)
        if psfs.ndim == 2:
            psfs = np.broadcast_to(psfs, (len(sources.directions), *psfs.shape))
        prediction = HoPsfPrediction(
            positions=sources.directions,
            psfs=psfs,
            metadata=PsfMetadata(
                wavelength=wavelength,
                pixel_scale=pixel_scale,
                tel_diameter=config.telescope.diameter,
                tel_pupil=u.Quantity(config.pupil.amplitude, u.one, copy=False),
            ),
            full_flux=full_flux,
        )
        return prediction, prepared if retain_fields else None, fields

    def _prepare_reduced_fields(self, config, images):
        from ._reduced import prepare_reduced

        wave = config.science_sources.wavelengths[0].to_value(u.m)
        prepared = prepare_reduced(config, None, wave, None)
        fields = tuple(
            prepared.field(xy, backend=self.backend, dtype=np.dtype(self.precision))
            for xy in images.positions.to_value(u.arcsec)
        )
        return prepared, fields

    def _predict_full(self, config, period, wavelength, image_side):
        opd = config.pupil.static_opd.to_value(u.m)
        amplitude = config.pupil.amplitude
        illuminated = amplitude > 0
        illuminated_opd = opd[illuminated]
        phase = None
        if np.any(illuminated_opd != illuminated_opd[0]):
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
            )
        prepared = _PreparedOptics(config, period, image_side, phase)
        images, full_flux = self._form_psf(prepared, phase_residual=None)
        return images, full_flux

    @staticmethod
    def _full_correction_key(config, period, wavelength, image_side):
        # These immutable physical inputs retain their identity when field positions
        # change. The cached state keeps the resolved inputs alive.
        return (
            id(config.telescope),
            id(config.atmosphere),
            id(config.high_order_sources),
            id(config.high_order_lenslets),
            id(config.pupil),
            id(config.fitting),
            id(config.high_order_loop),
            id(config.residual_high_order_loop),
            tuple(map(id, config.mirrors)),
            tuple(map(id, config.mirror_geometries)),
            config.inversion_floor,
            config.estimator_regularization,
            config.tilt_removal,
            config.detector_origin,
            config.static_opd_sampling,
            config.air_temperature.value,
            config.air_pressure.value,
            config.relative_humidity.value,
            config.ciddor_compressibility,
            period,
            wavelength,
            image_side,
        )

    def _prepare_full(self, config, period, wavelength, image_side, phase):
        """Prepare the field-independent Full correction for one optical grid."""
        dtype = np.dtype(self.precision)
        backend = self.backend
        components = self._correction_components(config)
        # Keep the pupil quadrature fixed for detector crops of the native image.
        original_map = (
            phase is not None and config.static_opd_sampling == "original_map"
        )
        fft_side = (
            NATIVE_OPTICAL_SIDE
            if original_map
            else max(NATIVE_OPTICAL_SIDE, image_side)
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
        metal_queries = None
        if backend == "mps":
            metal_queries = MpsScienceCommandQueries(
                grid,
                layers,
                lenslets,
                pupil,
                tilt_modes,
                weights,
                command_means,
                joint,
                gain,
            )

        def phase_command_cross(field_directions, science_weights, precision):
            if gain:
                return joint.field_cross(
                    grid,
                    layers,
                    lenslets,
                    pupil,
                    tilt_modes,
                    weights,
                    science_weights,
                    field_directions,
                    gain,
                    dtype=precision,
                )
            query_options = {}
            if metal_queries is not None and precision == np.float32:
                query_options["queries"] = metal_queries
            return science_command(
                grid,
                layers,
                lenslets,
                pupil,
                weights,
                tilt_modes,
                modes,
                command_means,
                field_directions,
                dtype=precision,
                **query_options,
            )

        metal = probe_rows = probe_cross_pairs = None
        if backend == "mps":
            metal = MpsPupilOptics(
                pupil, working_basis, field if optics is None else optics.field
            )
            probe_rows, probe_cross_pairs = np.unique(probe_pairs, return_inverse=True)
            probe_cross_pairs = probe_cross_pairs.reshape(probe_pairs.shape)
            probe_rows = metal.x.new_tensor(probe_rows)

        prepared = _PreparedOptics(
            config, period, image_side, phase, pupil, field, optics, high_lags, metal
        )
        # Bound the intermediate phase/command arrays for larger fields.
        batch_size = max(1, (256 * 1024**2) // (8 * len(basis) * len(weights)))
        if metal_queries is not None:
            batch_size = min(batch_size, metal_queries.direction_batch_size)
        science_matrices = None
        if gain:
            science_shape = (
                len(correction.science_dm.actuator_positions),
                lenslets.slope_count,
            )
            science_matrices = partial(
                correction.science_reconstructor._directional_matrices,
                shape=science_shape,
                backend=backend,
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
            phase_command_cross=phase_command_cross,
            science_matrices=science_matrices,
            chromatic_model=ChromaticPhaseModel(config, wavelength),
            cutoff=cutoff,
            batch_size=batch_size,
            metal_queries=metal_queries,
            probe_pairs=probe_pairs,
            probe_rows=probe_rows,
            probe_cross_pairs=probe_cross_pairs,
        )

    def _predict_corrected(self, config, period, wavelength, image_side, phase):
        """Evaluate the field with the latest compatible Full preparation."""
        if self._components is not None:
            state = self._prepare_full(config, period, wavelength, image_side, phase)
        else:
            key = self._full_correction_key(config, period, wavelength, image_side)
            cached = self._full_correction
            if cached is not None and cached[0] == key:
                state = cached[1]
            else:
                self._full_correction = None
                del cached
                state = self._prepare_full(
                    config, period, wavelength, image_side, phase
                )
                self._full_correction = key, state
        prepared, correction, joint = state.optics, state.correction, state.joint
        pupil, optics, metal = prepared.pupil, prepared.original_map, prepared.metal
        grid, layers, gain = correction.grid, correction.layers, correction.gain
        dtype = np.dtype(self.precision)
        sky_directions = config.science_sources.directions.to(u.rad)
        azimuths = science_azimuths(config.science_sources)
        directions = tangent_directions(sky_directions.value)
        images = np.empty((len(directions), image_side, image_side))
        fit_ahead = state.science_matrices if metal is not None else None
        with _field_batches(sky_directions, state.batch_size, fit_ahead) as batches:
            for batch, take_science_weights in batches:
                batch_directions = directions[batch]
                if take_science_weights is not None:
                    streams = state.metal_queries.two_stage_streams(
                        batch_directions, joint
                    )
                    science_weights = take_science_weights()
                    cross = state.metal_queries.contract_two_stage_cross(
                        streams, science_weights
                    )
                    del streams
                else:
                    science_weights = None
                    if gain:
                        science_weights = state.science_matrices(sky_directions[batch])
                    cross = state.phase_command_cross(
                        batch_directions, science_weights, dtype
                    )
                if gain:
                    covariances = [
                        joint.command_covariance(command_weights)
                        for command_weights in science_weights
                    ]
                else:
                    covariances = [state.common_covariance] * len(batch_directions)
                for index, (
                    image,
                    azimuth,
                    phase_command,
                    command_covariance,
                ) in enumerate(
                    zip(images[batch], azimuths[batch], cross, covariances, strict=True)
                ):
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
                    use_float64 = False
                    if state.probe_pairs is not None:
                        probe_cross = phase_command
                        probe_options = {}
                        if metal is not None:
                            probe_cross = phase_command[state.probe_rows].cpu().numpy()
                            probe_options["cross_pairs"] = state.probe_cross_pairs
                        use_float64 = phase_pairs_need_float64(
                            pupil,
                            state.probe_pairs,
                            phase_residual.source,
                            state.basis,
                            command_covariance,
                            probe_cross,
                            **probe_options,
                        )
                    if not use_float64:
                        try:
                            image[:], _ = self._form_psf(prepared, phase_residual)
                        except InvalidCovarianceOptics:
                            if state.probe_pairs is None:
                                raise
                        else:
                            continue

                    # Rebuild the cross moments for this point before rendering in
                    # float64. The fitted commands and joint covariance can be reused.
                    point = slice(index, index + 1)
                    point_weights = (
                        None if science_weights is None else science_weights[point]
                    )
                    precise_cross = state.phase_command_cross(
                        batch_directions[point], point_weights, np.float64
                    )[0]
                    phase_residual = replace(
                        phase_residual,
                        basis=state.basis,
                        phase_command=precise_cross,
                        dtype=np.dtype(np.float64),
                    )
                    image[:], _ = self._form_psf(
                        prepared, phase_residual, use_metal=False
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
    def _form_psf(prepared, phase_residual, *, use_metal=True):
        """Form the detector image and return its full-plane flux."""
        config, image_side = prepared.config, prepared.image_side
        origin = config.detector_origin
        if phase_residual is None:
            if prepared.phase is None:
                return _diffraction_image(
                    config.pupil.amplitude,
                    config.pupil.pitch.to_value(u.m),
                    prepared.period,
                    image_side,
                    origin,
                )
            return static_diffraction(
                config, prepared.phase, prepared.period, image_side
            )

        pupil = prepared.pupil
        optics = prepared.original_map
        if use_metal and prepared.metal is not None:
            lags = prepared.metal.coherence_lags(
                phase_residual.source,
                phase_residual.command_covariance,
                phase_residual.phase_command,
            )
            if optics is None:
                image = image_from_signed_lags(lags, pupil.side, image_side, origin)
            else:
                image = optics.image_from_lags(
                    lags, image_side, origin, prepared.high_lags
                )
        else:
            residual = ResidualCovariance(
                pupil,
                phase_residual.source,
                phase_residual.basis,
                phase_residual.command_covariance,
                phase_residual.phase_command,
                dtype=phase_residual.dtype,
            )
            if optics is None:
                image = coherence_image(
                    pupil, residual, image_side, origin, prepared.field
                )
            else:
                image = optics.image(residual, image_side, origin, prepared.high_lags)
        return image, pupil.full_flux if optics is None else optics.full_flux
