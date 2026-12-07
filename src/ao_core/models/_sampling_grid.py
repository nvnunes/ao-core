"""Numerical grids for modal HO prediction and sampling uncertainty."""

from configparser import ConfigParser
from dataclasses import dataclass, fields

from ._units import _count

_OPTICAL_GRID_INI_FIELDS = {
    "FullOpticalGridSize": ("full_optical_grid_size", int),
    "ComaGridWidth": ("coma_grid_width", float),
    "ComaGridPitch": ("coma_grid_pitch", float),
    "ComaFrequencyCutoff": ("coma_frequency_cutoff", float),
    "TiltFFTSize": ("tilt_fft_size", int),
}

_DEFAULT_SCIENCE_NODES = (
    (0.002, 80, 96),
    (3.0, 80, 144),
    (10.0, 240, 384),
    (20.0, 320, 384),
)


@dataclass(frozen=True, kw_only=True)
class SamplingSettings:
    """Numerical grids for Reduced HO and sampling uncertainty.

    Pupil sizes are counts per side. Reduced uses a fixed spatial grid.
    Full uses a schedule indexed by exposure, with configurable lower
    bounds. Mode-specific fields left at None use the corresponding
    shared values.

    Attributes:
        modal_pupil_samples: Pupil samples for projecting the phase into modes.
        science_pupil_samples: Pupil samples for the science calculation.
        sensing_pupil_samples: Pupil samples for guide-star optics.
        zernike_radial_order: Maximum retained Zernike radial order.
        sensing_radial_nodes: Radial quadrature nodes for guide-star sensing.
        sensing_angular_nodes: Angular quadrature nodes for guide-star sensing.
        science_min_radial_nodes: Minimum science radial quadrature nodes.
        science_min_angular_nodes: Minimum science angular quadrature nodes.
        reduced_modal_pupil_samples: Reduced pupil samples for modal projection.
        reduced_science_pupil_samples: Reduced optical pupil samples per side.
        reduced_zernike_radial_order: Maximum Zernike radial order in Reduced.
        reduced_radial_nodes: Exact Reduced radial quadrature size.
        reduced_angular_nodes: Exact Reduced angular quadrature size.
        full_modal_pupil_samples: Full uncertainty pupil samples for modal projection.
        full_zernike_radial_order: Maximum Zernike radial order in Full uncertainty.
        full_min_radial_nodes: Lower bound on Full uncertainty radial quadrature.
        full_min_angular_nodes: Lower bound on Full uncertainty angular quadrature.
    """

    modal_pupil_samples: int = 64
    science_pupil_samples: int = 64
    sensing_pupil_samples: int = 96
    zernike_radial_order: int = 11
    sensing_radial_nodes: int = 40
    sensing_angular_nodes: int = 48
    science_min_radial_nodes: int = 80
    science_min_angular_nodes: int = 96

    reduced_modal_pupil_samples: int | None = None
    reduced_science_pupil_samples: int | None = None
    reduced_zernike_radial_order: int | None = None
    reduced_radial_nodes: int | None = None
    reduced_angular_nodes: int | None = None
    full_modal_pupil_samples: int | None = None
    full_zernike_radial_order: int | None = None
    full_min_radial_nodes: int | None = None
    full_min_angular_nodes: int | None = None

    def __post_init__(self):
        for field in fields(self):
            name = field.name
            value = getattr(self, name)
            if value is None and field.default is None:
                continue
            minimum = 3 if name.endswith("pupil_samples") else 1
            _count(value, name, minimum)
            if name.endswith("modal_pupil_samples") and value > 512:
                raise ValueError(f"{name} exceeds the 512-sample projection FFT")
            if name.endswith("zernike_radial_order") and value not in (5, 7, 9, 11):
                raise ValueError(f"{name} must be 5, 7, 9 or 11")

    @classmethod
    def _from_ini(cls, ini_parser: ConfigParser):
        if ini_parser.has_section("ao_core"):
            if ini_parser.has_section("sampling_uncertainty_model"):
                raise ValueError("Use either [ao_core] or [sampling_uncertainty_model]")
            section = ini_parser["ao_core"]
            fields_by_key = {
                "ReducedModalPupilSamples": "reduced_modal_pupil_samples",
                "ReducedSciencePupilSamples": "reduced_science_pupil_samples",
                "ReducedZernikeRadialOrder": "reduced_zernike_radial_order",
                "ReducedRadialNodes": "reduced_radial_nodes",
                "ReducedAngularNodes": "reduced_angular_nodes",
                "FullModalPupilSamples": "full_modal_pupil_samples",
                "FullZernikeRadialOrder": "full_zernike_radial_order",
                "FullMinRadialNodes": "full_min_radial_nodes",
                "FullMinAngularNodes": "full_min_angular_nodes",
            }
        elif ini_parser.has_section("sampling_uncertainty_model"):
            section = ini_parser["sampling_uncertainty_model"]
            fields_by_key = {
                "ModalPupilSamples": "modal_pupil_samples",
                "SciencePupilSamples": "science_pupil_samples",
                "ZernikeRadialOrder": "zernike_radial_order",
                "ScienceMinRadialNodes": "science_min_radial_nodes",
                "ScienceMinAngularNodes": "science_min_angular_nodes",
                "SensingPupilSamples": "sensing_pupil_samples",
                "SensingRadialNodes": "sensing_radial_nodes",
                "SensingAngularNodes": "sensing_angular_nodes",
            }
        else:
            return cls()
        unknown = section.keys() - fields_by_key.keys() - ini_parser.defaults().keys()
        if section.name == "ao_core":
            unknown -= _OPTICAL_GRID_INI_FIELDS.keys()
        if unknown:
            keys = ", ".join(sorted(unknown))
            raise ValueError(f"Unknown [{section.name}] keys: {keys}")
        values = {}
        for key in sorted(fields_by_key.keys() & section.keys()):
            try:
                values[fields_by_key[key]] = section.getint(key)
            except ValueError as exc:
                raise ValueError(
                    f"{section.name}.{key} must be an integer"
                ) from exc
        return cls(**values)

    def _science_nodes(
        self, exposure: float, *, minimum: tuple[int, int] | None = None
    ) -> tuple[int, int]:
        if minimum is None:
            minimum = self.science_min_radial_nodes, self.science_min_angular_nodes
        for limit, radial, angular in _DEFAULT_SCIENCE_NODES:
            if exposure <= limit:
                return max(radial, minimum[0]), max(angular, minimum[1])
        raise ValueError("The science spatial grid schedule covers exposures through 20 s")
