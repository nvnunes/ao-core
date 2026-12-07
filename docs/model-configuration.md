# AO Model Configuration

## Physical Inputs

`ao_core.models.config` provides unit-aware physical records for adaptive
optics calculations. Load the shared fields from an existing AO INI or
construct the records from quantities in memory.

```python
from astropy import units as u

from ao_core.models.config import load_ao_configuration

system = load_ao_configuration("system.ini")
phase_wavelength = system.atmosphere.reference_wavelength.to(u.nm)
layer_heights = system.atmosphere.layer_heights.to(u.km)
```

Construct the same records directly when the physical inputs are already in
memory. For example, an adapter can pass its supplied layer heights and Fried
parameter with their original units.

```python
from astropy import units as u

from ao_core.models.config import Configuration, AtmosphereConfig, SourceConfig

system = Configuration(
    atmosphere=AtmosphereConfig(
        reference_wavelength=500 * u.nm,
        fried_parameter=18 * u.cm,
        outer_scale=30 * u.m,
        layer_weights=[0.4, 0.6] * u.one,
        layer_heights=[0, 12.5] * u.km,
        wind_speeds=[5, 15] * u.m / u.s,
        wind_directions=[0, 90] * u.deg,
    ),
    high_order_sources=SourceConfig(
        directions=[[30, 0], [0, 30]] * u.arcsec,
        wavelengths=[589] * u.nm,
        height=90 * u.km,
    ),
)
```

Both paths store supplied quantities in the calculation units listed in the
[Python reference](reference/api.md). Omitted optional records and fields are
`None`. The mirror tuple is empty when there are no mirror inputs. Callers
determine the inputs and defaults required by their model.

- `[atmosphere] Wavelength` defines the phase reference. Source wavelengths
  remain separate. Layer heights, wind directions and turbulence weights
  retain their supplied geometry and order. Seeing and the explicit Fried
  parameter are exposed separately so models can apply their own conversion
  and precedence. An INI with positive seeing and a zero Fried parameter
  leaves the Fried parameter unspecified. If both existing Fried parameter
  spellings occur, the shared reader uses `r0_value` before `r0_Value`. Both
  keys stay available to native readers.
- Source positions and DM fitting directions use sky-plane `[x, y]` pairs
  in arcseconds. INI azimuth increases from positive x toward positive y.
  Source records also retain the supplied zenith offsets and azimuths.
  Callers apply any projection their calculations require.
- `[sources_LO] Magnitude` supplies one magnitude per guide star in the same
  order as `Zenith` and `Azimuth`. `MagnitudeZeropoint` is an optional positive
  scalar in photons per square metre per second before the aperture.
  To specify detected photons per frame directly, use `[sensor_LO] NumberPhotons`
  in place of `Magnitude`. The reader leaves conversion to the caller.
- `[sensor_HO] GridOffsets` uses lenslet-pitch units in the INI. The reader
  returns physical `[x, y]` offsets in metres using `SizeLenslets` or the
  telescope diameter divided by `NumberLenslets`. Add the offsets to the
  nominal lenslet positions.
- Detector inputs include sampling and noise. The low-order detector also
  exposes `NumberLenslets` per sensor. Loop inputs include scalar
  gain and frame rate, delay in frames, and the corresponding frame interval.
  A native low-order gain policy such as `optimize` leaves the numeric gain
  unspecified. The original policy stays available in the INI parser.
- `[telescope] PathStaticOn` loads the science-arm aberration into
  `Pupil.science_ncpa`. Set `Pupil.static_opd` when constructing a pupil
  with common-path aberration. Science optics use both maps. Calculated
  guide-star optics use the common-path map.
- `[sensor_LO]` `SpotPSFSize` and `SpotPSFPixelScale` specify the fine image
  used to calculate NGS spots. Set both to specify an even side length in
  pixels and a pixel scale in mas per pixel. The HO decoder stores the pair
  as `HoPsfConfiguration.spot_psf_grid`. The WFS integrates this fine image
  using its physical detector grid from `FieldOfView` and `PixelScale`.
- `[sensor_science] PixelScale` and `FieldOfView` give the science sampling
  in mas per pixel and the image side length in pixels.
- `[DM]` supplies `NumberActuators`, `DmPitchs`, `DmHeights`, `InfModel`,
  and `InfCoupling` to `Configuration.mirrors` in INI order. The reader
  applies one influence model name to the listed mirrors. Supplied numeric
  vectors have one value per mirror. The existing `[DM] Optimization*`
  fields supply the fitting directions and weights for the common correction.
- The HO PSF decoder reads a science channel DM from `[DM_science]` using
  the same DM keys. It appends the science DM to `mirrors`. The common
  high-order loop (`high_order_loop`) comes from `[RTC]`. The residual
  high-order loop (`residual_high_order_loop`) comes from `[RTC_science]`.
  Both use `LoopGain_HO` and `LoopDelaySteps_HO`. The frame rate comes from
  `[RTC] SensorFrameRate_HO`. If supplied in `[RTC_science]`, the rate must
  match the common high-order loop for an active science DM.
  The decoder checks for Shack–Hartmann sensing, mean-slope removal, and
  zero injected HO noise. It accepts `[telescope] extraErrorNm` only at zero.
  See the [high-order PSF guide](scientific-models.md#high-order-psfs).
- `[DM] PathInfGeometry` and `[DM_science] PathInfGeometry` each specify an
  optional calibrated mirror geometry in an NPZ or FITS file. Resolve relative
  paths from the INI directory. A mirror with no file uses nominal geometry.
  The `SurfaceGeometry` spelling is also accepted.
- `[telescope] StaticOPDSampling` selects `resampled` or `original_map` for
  spatially varying aberration. `[sensor_science] DetectorOrigin` selects
  `fft` (the default) or `geometric`. Optional `[atmosphere]` refractivity
  inputs are `AirTemperature` in K, `AirPressure` in Pa, `RelativeHumidity`
  in percent, and the Boolean `CiddorCompressibility`.

## Optical and Covariance Grids

Set the internal Full HO and analytical LO grid settings in `[ao_core]`.
The same values are available on the Python `Configuration`.

| INI setting | Python field | Default | Meaning |
| --- | --- | ---: | --- |
| `FullOpticalGridSize` | `full_optical_grid_size` | 512 | Base FFT side for Full HO optics and the shared common-mirror projection. |
| `ComaGridWidth` | `coma_grid_width` | 128 m | Spatial extent of the coma covariance FFT. |
| `ComaGridPitch` | `coma_grid_pitch` | 0.125 m | Spatial sampling of that FFT. |
| `ComaFrequencyCutoff` | `coma_frequency_cutoff` | 1.6 cycles/m | Upper spatial-frequency limit for the coma covariance. |
| `TiltFFTSize` | `tilt_fft_size` | 4096 | Zero-padded FFT side for the pupil tilt response. |

The FFT sides are even. Coma grid width divided by pitch gives the side
length in samples and must be an even integer. The coma cutoff must fit
within the Nyquist frequency, `1 / (2 × pitch)`. The tilt FFT must
fit the sampled pupil. Change and validate these numerical grids for the
model you run. Use the detector settings to choose the output image size.

## Extending Configuration

Pass a decoder to `load_ao_configuration()` when a model or application
needs additional fields from the same INI. The loader decodes the shared
`Configuration` once, then passes it and the parsed source to the decoder.

```python
from dataclasses import dataclass

from ao_core.io.ini import IniSource, read_ini_scalar
from ao_core.models.config import Configuration, load_ao_configuration


@dataclass(frozen=True, kw_only=True, eq=False)
class ReconstructionConfig(Configuration):
    regularization: float


def decode_reconstruction(source: IniSource, config: Configuration) -> ReconstructionConfig:
    regularization = read_ini_scalar(
        source.parser["sensor_HO"],
        "ReconstructionRegularization",
        label="sensor_HO.ReconstructionRegularization",
    )
    return ReconstructionConfig.from_config(config, regularization=regularization)


config = load_ao_configuration("system.ini", decode=decode_reconstruction)
```

`config.telescope` and `config.regularization` are both available on the
returned object. A further decoder can extend `ReconstructionConfig` using
its own subtype's `from_config()` method. Each extension supplies its added
fields and carries forward the resolved values from the preceding config.

Pass `prepare=...` to update the parser before shared decoding, for example
to bind an archived pupil path to its retained file. The callback receives
the parsed source. File references are resolved relative to `source.path`.
The original INI text remains in `source.text` for provenance.

Set `load_pupil=False` when another provider supplies the pupil. The loader
still decodes the shared INI metadata and passes it to the extension.

## Reusing a Parsed INI

Use a record decoder such as `TelescopeConfig.from_ini(parser)` or
`SourceConfig.from_ini(parser, "sources_science")` when a consumer needs
one group of shared fields from an already parsed INI.

Call `read_ini` once when a consumer needs physical and application fields
from the same file. It returns the resolved source path and the
case-sensitive parser.

```python
from ao_core.io.ini import read_ini
from ao_core.models.config import Configuration

ini_path, ini_parser = read_ini("system.ini")
system = Configuration.from_ini(ini_parser, ini_path=ini_path)
```

`parse_ini` reads INI text. `read_ini_scalar` and `read_ini_array` read finite
numeric values. `resolve_ini_path` resolves a file path relative to the
source INI. `ini_to_mapping` builds an owned mapping for a downstream
consumer using a decoder supplied by the caller.

Use `read_ini_source()` when a caller also needs the original text. For an
already parsed effective INI, pass its parser and source path to
`Configuration.from_ini()`. An `IniSource` built from those values can be
passed directly to an extension decoder with the resulting configuration.
