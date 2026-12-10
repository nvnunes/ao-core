# AO Scientific Models

[Model configuration](model-configuration.md) supplies unit-aware physical
inputs to these calculations. Import each component from its module.
See the [Python reference](reference/api.md) for their public APIs.

## Scientific Components

`project_atmosphere` in `ao_core.models.atmosphere` projects a nominal zenith
profile once to the observing angle. It scales layer heights by airmass and
the Fried parameter by airmass**(-3/5), retaining configured transverse winds.
Supply either zenith Fried parameter or seeing at the reference wavelength.
It returns the projected immutable profile and airmass.

`PixelSpot` integrates an incident-normalized optical image over a centred
square detector at supplied angular offsets. The integral leaves flux in
incident-photon units, preserving cropping losses. `DirectCentroid` calculates
thresholded centroid means and covariances using the conditional Poisson
and read-noise moments. Its optional photon Jacobian uses the same
denominator integral. For an incident-normalized supplied spot,
`SuppliedImageModalResponse` transfers selected pupil-mode derivatives to
the image. Its `image_derivatives` method evaluates kernels at the supplied
image's physical spatial frequencies, supporting odd/even dimensions and
noninteger angular pixel-scale ratios. It returns signed image-grid derivatives
without rebinning or renormalizing the supplied spot. Use `PixelSpot.flux` and
`PixelSpot.derivative_flux` for the same detector integration of the spot and its
derivatives. The `psf_derivatives` method combines transfer and detector
integration when the image already uses the prepared optical Fourier grid.
Aligned boundaries use exact block sums; fractional boundaries use the same
cumulative-image integration. `psf_derivatives` returns incident-normalized
fractions: multiply those values by photons per frame once. `PixelSpot.flux`
and `PixelSpot.derivative_flux` already return photon counts for the photon
expectation supplied to the spot; pass those counts directly.
Evaluate `DirectCentroid.calculate(..., jacobian=True)` at those expected
counts and contract its Jacobian with the photon-count derivatives.

```python
import numpy as np
from astropy import units as u

from ao_core.models.sensing import DirectCentroid, PixelSpot

y, x = np.indices((31, 31)) - 15
image = np.exp(-(x**2 + y**2) / 24)
image *= 0.82 / image.sum()
spot = PixelSpot(image, 10 * u.mas / u.pix, 200 * u.photon, 50 * u.mas / u.pix)
flux = spot.flux(np.array([[0, 0], [20, -10]]) * u.mas)
calibration = np.eye(2) * 50 * u.mas / u.pix
moments = DirectCentroid(200 * u.photon, calibration).calculate(flux, jacobian=True)
```

CLTC and Sampling Uncertainty share the measurement of two-axis centroid
gain, conditional detector noise, and the response to supplied optical
modes. CLTC reduces these results to scalar gain and noise and three coma
responses. Sampling Uncertainty retains both axes and its full modal
response. It uses the bright-pixel approximation at 1,000 or more expected
detector photons with 0.5-electron read noise and threshold. For a
bright custom detector, direct integration can use the detected-flux
interval when the half-line quadrature fails. The retry checks the
integrated nonempty-read probability.

`FixedGainIntegrator` evaluates delayed command propagation using the
actual two-axis feedback matrix. `solve_lo_reconstructor` accepts
atmospheric and design-noise covariances as angular-squared quantities. Single-star
reconstruction returns the identity. Multistar reconstruction supports a
direct solve or an explicit SVD cutoff. These operations default to
float64 and support explicit float32.

`TipTiltControl` combines the solved reconstructor and NGS sensing gains
with a `FixedGainIntegrator`. Its scalar feedback describes signal filtering.
The shared `tip_tilt_feedback` function forms the actual matrix from scalar
or two-axis gains. CLTC uses it for stationary command-noise covariance,
and Sampling Uncertainty uses the same stationary solve and propagates
the covariance through positive frame lags.
`assemble_tilt_residual_covariances` combines the supplied angular command
and cross-covariance terms with that command noise. Applications evaluate
those inputs and use the resulting residual covariances.
`wind_aligned_tilt_covariance` integrates unfiltered and filtered channels
over the continuous frozen-flow spectrum. `sample_centroid_errors` draws
conditional detector errors for loop replay. `covariance_matched_displacement_otfs`
converts a command-displacement record to an OTF at the supplied covariance.

`prepare_modal_pupil` builds piston-free modes on the sampled aperture.
`FieldCovariance` uses the supplied atmospheric layers, projected beacon
height, fitting weights and controller settings. It retains the shared
pupil sampling and phase reference when evaluating a different science band.
Supply the laser guide-star directions and their common finite, positive
beacon height projected for the observing geometry.

For custom metric covariance, use `phase_responses` to combine the modal
basis, zero-lag covariance, metric influence kernels and pupil coherence.
Pass those responses and the modal lag covariance to `metric_covariance`.

Set `detector_pixels` from
`configuration.low_order_detector.field_of_view.to_value(u.pix)`, converted
to an integer, and pass the same value to `PixelSpot`, `DirectCentroid` and
`centered_measurement_noise`. The shared configuration reads it from
`[sensor_LO] FieldOfView`. All three default to five pixels per side.
Pixel coordinates are centred for odd and even windows; flux and Jacobian
pixel axes use row-major order. The Gaussian prior normalizes over the
whole plane and integrates the flux within each configured detector pixel.

The lower-level controller kernels operate on numerical arrays.
`integrator_transition` and `integrator_noise_covariance` assemble the
command-history transition and stationary noise covariance. `state_matrix`
and `settling_cut` cover scalar feedback and its settling window.
`scalar_filter` and `filter_input` apply scalar and coupled delayed feedback.
`lo_reconstructor` accepts numerical covariance arrays in mas². Use
`solve_lo_reconstructor` for the equivalent quantity-based API.

## High-Order PSFs

`HoPsfModel.predict()` takes a `HoPsfRequest` with resolved science
directions, one wavelength, and detector sampling. Both models share the
diffraction-only calculation. Supply the pupil with `atmosphere=None`,
no mirrors and no residual HO loop to use it.

Select `HoPsfModel(model="full")` for finite-aperture correction or
`HoPsfModel(model="reduced")` for modal correction. Full is the default.

`HoPsfModel.predict_ngs(config, positions=...)` renders incident-normalized
guide spots with the common optical path and the LO wavelength. Use the
same resolved configuration and cache as an analytical LO prediction to
prepare its guide optics and spot images.

For tilt-removed Full HO images, use
`HoPsfModel.predict_sampling_uncertainty(request, prediction, exposures=...)`.
For guide images from `predict_ngs()`, use
`predict_ngs_sampling_uncertainty(config, prediction, exposures=...)`.
These methods apply sampling covariance to the same images used for the mean
metrics and use the common HO loop cadence. Exposures are a vector of whole
frames, and the returned metric variances are ordered by exposure and field
point.

### Full high-order PSFs

For corrected PSFs, supply the atmosphere, guide stars, square lenslets,
a ground-conjugate Gaussian
common DM, and the common high-order loop (`high_order_loop`). The default
phase-fit reconstructor also uses a fitting field. The calculation uses
instantaneous noise-free slope measurements and projected
pseudo-open-loop control. It includes differential refraction and correction
chromatism.

Use square lenslets of equal pitch whose nominal grid spans the telescope
diameter. The Fourier period, given by wavelength divided by angular pixel
scale in radians, must span a positive even number of lenslet pitches.

The common high-order loop requires a gain in [0, 1], a positive frame rate,
and a whole-frame delay. If the guide and science wavelengths differ, both
must be in the 0.3–2.5 µm refractivity range. The predictor derives the
refraction direction from the Cartesian science offset and uses zero
azimuth at the field centre.

For two-stage correction, supply a ground-conjugate Gaussian science channel
DM and set the residual high-order loop (`residual_high_order_loop`). The
science DM applies an open-loop command computed for each science direction.
Its gain must be nonnegative. With positive gain, give the delay in whole
common-loop frames. Any residual high-order loop frame rate supplied for
this case must match the common high-order loop. The model retains the
cross-covariance between the DM commands. Zero gain disables the science
DM correction.

For an OPD map that varies across the illuminated pupil, use
`static_opd_sampling="resampled"` to sample the map on the native optical
pupil with RMS compensation. Set
`"original_map"` to retain the original static diffraction and transfer the
coarse atmospheric coherence onto that grid. The latter requires the Fourier
period to span an even integer number of original pupil samples and to
cover both the original pupil and the output detector grid. The model uses
a chirp-Z transform for crops. `full_flux` refers to the complete original-map
plane.

Use `detector_origin="fft"` to sample at integer offsets from the native
FFT origin. Use `"geometric"` to sample at half-integer offsets around the
centre of an even detector window. The model samples directly on either
grid and returns `float64` images. Divide `prediction.psfs` by the shared
`prediction.full_flux` to express intensities as fractions of the total
uncropped flux.

Import `Backend` and `Precision` from `ao_core.dispatch`.
Use `HoPsfModel(backend=Backend.CPU, precision=Precision.F32)` for mixed-precision
execution. It uses float32 for science DM spline sampling, phase–command
slope products, residual covariance blocks and atmospheric pupil-pair
integration. The phase–sensor-mean spectral products and inverse FFTs use
complex64.
CPU defaults to `precision=Precision.F64`. Physical coordinates, spline
preparation, reconstruction solves, and two-stage command covariance
assembly use float64. CPU execution also sums cross moments in float64.
Static diffraction, original-map transfer and detector transforms also use
float64. Before image formation in mixed precision, the model evaluates up
to 64 pupil-pair phase variances in float64. If a variance falls within
eight times the estimated float32 roundoff, or if a float32 render fails
a phase-variance or intensity check, the model recomputes that point's
cross moments and renders it once in float64. A failed float64 check
raises an error.

Select `backend=Backend.MPS` to run phase–command slope queries and spectral
products, residual covariance assembly, and pupil-pair integration on
Metal. MPS defaults to and requires `precision=Precision.F32`. It requires the
`metal` extra, an available MPS device, and a PyTorch build with Metal
shader compilation. Metal queries two field points at a time and retains
phase spline planes within a 512 MiB device cache. Cross moments stay on
Metal through pupil integration, with only the sampled rows copied for
the CPU precision check. The CPU also handles spline preparation,
reconstruction, float64 recomputation, and the final detector transform.

Import the high-order model and its components from `ao_core.models.ho`.
`HoPsfModel` calculates the corrected residual phase covariance and forms
the detector image from it. `AtmosphericPhaseModel` supplies the uncorrected
layer spectra and the high-frequency atmospheric tail. `ChromaticPhaseModel`
supplies differential refraction and correction chromatism.

### Reduced high-order PSFs

Reduced represents LGS measurements and the common-mirror response in a
pupil mode basis. Supply the LGS directions and their common finite,
positive beacon height, the fitting field, and the common HO loop. Set the residual HO loop to
unit gain with one frame of delay to apply the directional modal correction.
The common loop sets the frame cadence.

Reduced uses the pupil sizes and modal order from
[Sampling Settings](#sampling-settings), with a fixed spatial Fourier grid.
It restores pupil coherence on the CPU using the native static OPD map.
The Fourier period must cover the pupil and output window with an even integer
number of native pupil samples. Both detector origins and the full-plane flux convention
are the same as for Full. With `tilt_removal="pupil_fit"`, Reduced uses
equal weights on illuminated native samples for static OPD and on occupied
compact samples for atmospheric phase. Full weights the fit by pupil
intensity. The distinction matters for pupils with nonuniform transmission.

The modal correction and detector transform use float64. With
`precision=Precision.F32`, the atmospheric exponential for each pupil pair
uses float32 on the selected backend. See [Sampling Uncertainty](#sampling-uncertainty)
for the joint HO and LO covariance calculation.

### Assemble the High-Order Components

For Full, pass `HoPsfModel.Components` to select the WFS and correction stages.
Each `HoPsfModel.Stage` groups a DM, reconstructor, and controller. The
request supplies the physical inputs, including the atmosphere, loop timing,
and mirror calibration. This example selects the defaults for a common DM and
a science DM. For common-only correction, omit `science_stage` and configure
one DM.

The common stage uses `ProjectedPolcController`. The science stage uses
`DelayedResidualController` on the common loop clock. The component base
classes each bind the selected calculation to the request through `prepare()`.

| Component | Prepared response |
| --- | --- |
| `BaseWfs` | `PreparedWfs` defines the slope layout and layer response. |
| `BaseDm` | `PreparedDm` defines the actuator layout and response. |
| `BaseReconstructor` | `PreparedReconstructor` supplies the actuator-by-slope mapping. |
| `BaseController` | `PreparedController` supplies the temporal transfer. |

```python
from dataclasses import replace

from ao_core.models.ho import (
    DelayedResidualController,
    GaussianDm,
    HoPsfModel,
    HoPsfRequest,
    MatrixReconstructor,
    PhaseFitReconstructor,
    ProjectedPolcController,
    ShackHartmannWfs,
)

components = HoPsfModel.Components(
    wfs=ShackHartmannWfs(),
    common_stage=HoPsfModel.Stage(
        dm=GaussianDm(),
        reconstructor=PhaseFitReconstructor(),
        control=ProjectedPolcController(),
    ),
    science_stage=HoPsfModel.Stage(
        dm=GaussianDm(),
        reconstructor=PhaseFitReconstructor(),
        control=DelayedResidualController(),
    ),
)
request = HoPsfRequest(config=config)
model = HoPsfModel(components=components)
prediction = model.predict(request)

layout = model.command_layout(request, stage="common")
calibrated = replace(
    components,
    common_stage=replace(
        components.common_stage,
        reconstructor=MatrixReconstructor(matrix=matrix, layout=layout),
    ),
)
prediction = HoPsfModel(components=calibrated).predict(request)
```

Arrange the supplied `matrix` with one row per active actuator and columns
ordered by guide, then x or y slope block, then valid lenslet. Use
`command_layout()` to get those orders from the resolved geometry. The
operator maps phase gradients in radians per metre to actuator phase in
radians at the same wavelength. Pass numerical matrix values in metres.
A fixed common reconstructor can omit the fitting field. Include any
command-space tilt projection in the supplied matrix. Sensor-mean removal,
loop gain and delay, and the
configured optical tilt policy apply during prediction. When the common
reconstructor changes, the model also updates the residual slopes driving
the science DM and propagates both mirrors' correlations with the atmosphere.

This example uses a resolved INI with nominal DM geometry and no varying
static OPD. For a configuration with calibrated DM geometry, supply
`mirror_geometries` before prediction. [Model configuration](model-configuration.md)

```python
from ao_core.models.config import load_ao_configuration
from ao_core.models.ho import HoPsfModel, HoPsfRequest, decode_ho_psf

config = load_ao_configuration("system.ini", decode=decode_ho_psf)
prediction = HoPsfModel().predict(HoPsfRequest(config=config))
psfs = prediction.psfs / prediction.full_flux
```

## Sampling Uncertainty

Use [Full PSF Prediction](#full-psf-prediction) for finite-exposure
uncertainty in metrics of the combined HO and LO PSF. Use
`exposure_variance` to average a supplied lag covariance over independent realizations.

### Sampling Settings

The optional `[ao_core]` INI section configures Reduced HO and sampling
uncertainty. The Python API reads the equivalent `SamplingSettings` fields
from `config.sampling_uncertainty_model`. Pupil sample counts are per side.
Omitted keys use the defaults shown below.

```ini
[ao_core]
ReducedModalPupilSamples = 64
ReducedSciencePupilSamples = 64
ReducedZernikeRadialOrder = 11
ReducedRadialNodes = 80
ReducedAngularNodes = 96
FullModalPupilSamples = 64
FullZernikeRadialOrder = 11
FullMinRadialNodes = 80
FullMinAngularNodes = 96
```

Reduced uses the exact node counts for the mean PSF and shares the same
spatial grid for uncertainty. Full uses the configured modal pupil and
Zernike order for uncertainty, with a 32 × 32 optical pupil. Its minimum
node counts set lower bounds on the exposure-dependent spatial grid.
Full selects the first row that covers the longest requested exposure.
The configured minima can raise either axis.

| Exposure up to | Full radial × angular nodes |
| ---: | ---: |
| 2 ms | 80 × 96 |
| 3 s | 80 × 144 |
| 10 s | 240 × 384 |
| 20 s | 320 × 384 |

Existing INIs with `[sampling_uncertainty_model]` retain their shared
settings. Use one section per INI.

The science Fourier period is the larger of twice the exposure and four
pupil crossing times at the slowest nonzero wind speed. It is rounded up to whole native frames.
For an entirely stationary atmosphere, the period is twice the exposure.
The model derives the occupied frequency bins and evaluates the lags at
the native frame cadence.

## Closed-Loop Low-Order Blur

The Closed-Loop Tilt Covariance (CLTC) model predicts angular displacement.
Call `LoBlurModel.predict()` with a `LoBlurRequest` carrying the resolved
physical configuration, guide stars and science directions. Guide stars carry
incident photon rates. Pass an `ngs_ho` lookup in the request to supply
geometrically centred guide images and their pixel scale. AO Core calculates
the guide images with HOPC when the lookup is omitted. Reduced uses a single
Gaussian. Full uses sampled centroid errors propagated through the LO
controller. Use the resolved configuration shown under [Full PSF Prediction](#full-psf-prediction). For Direct Fourier, set
`LoSensingSettings(noise_model="fourier", fourier_frequency_band=...)`.
The normalized band gives the requested coverage per frequency axis.
AO Core divides it by each guide star’s centroid-error SD and retains
the part covered by the centroid FFT, allowing for interpolation padding.

```python
from ao_core.models.lo import LoBlurModel, LoBlurRequest

lo_blur = LoBlurModel(model="reduced").predict(LoBlurRequest(config=config))
```

The individual blur models in `ao_core.models.lo` share the tip–tilt
reconstructor, feedback and residual covariance calculation. Use them
when an application supplies the covariance blocks and guides' sensor
responses.

- `GaussianBlurModel` uses the total covariance.
- `SampledCentroidErrorBlurModel` takes a sampler for the per-star centroid errors and a
  retained frame count.
- `FourierCentroidErrorBlurModel` takes one `CentroidErrorFourierTable` per
  guide star, in reconstructor order. It propagates the joint centroid-error
  distributions through the solved loop and matches the command-noise
  covariance. `FullPsfModel.apply_blur()` evaluates the resulting noise OTF
  on the science FFT grid. Build a table from paired angular errors with
  `CentroidErrorFourierTable.from_samples()`.

Call `solve_control()` with the controller, sensing gains and reconstructor
covariance record. For one NGS, supply `reconstructor_covariances=None`.
Use the returned scalar feedback strengths to obtain the six covariance
blocks from the selected source. AO Core provides
`AtmosphericTiltCovarianceModel` and `ResidualComaCovarianceModel` for direct
calculation, and `NgsSensingModel` for the response to supplied spot images.
Applications can also supply covariance blocks and sensing responses from
fitted products.

The caller's `evaluate_covariance_blocks()` supplies a
`LoBlurModel.CovarianceBlocks` record at the solved strengths.

```python
from ao_core.models.lo import GaussianBlurModel

blur_model = GaussianBlurModel()
control = blur_model.solve_control(
    controller=controller,
    reconstructor_covariances=reconstructor_covariances,
    sensing_gains=sensing_gains,
)
blocks = evaluate_covariance_blocks(control.scalar_feedback.strengths)
lo_blur = blur_model.compute_blur(
    control=control,
    covariance_blocks=blocks,
    sensing_variances=sensing_variances,
    coma_responses=coma_responses,
)
```

The result contains the command terms, the residual covariance, and the
angular displacement distribution.
Supply the unfiltered NGS–NGS and science–NGS tilt covariances in
`CovarianceBlocks.unfiltered_tilt` to also obtain `lo_blur.error_breakdown`.
It gives tilt anisoplanatism, temporal tilt, the HO effect on tilt and WFS
noise as radial variance contributions in mas² at each science position.
The temporal and HO terms can be negative.

## Full PSF Prediction

`FullPsfModel` combines the HO PSF and LO blur on the science detector grid.
Select `model="full"` (the default) or `model="reduced"` for both parts.
On CPU, PSF and uncertainty prediction default to float64 and also
support float32.
Full PSF prediction requires pupil-fit tilt removal. Sampling uncertainty
supports calculated and fitted LO inputs. Use a geometrically centred detector
grid and whole-frame exposures up to 20 s at the shared HO and LO cadence.
The modal correction used for Reduced prediction and both uncertainty
paths uses the configured laser beacon directions. An active modal science DM loop
requires unit gain and a one-frame delay. Full mean prediction uses its
finite-aperture controller.

Reduced combines a modal HO PSF with a single-Gaussian LO blur by default
for calculated CLTC. Its
uncertainty calculation reuses the modal correction and evaluates metric
covariance in modes. Full combines a finite-aperture HO PSF with sampled
centroid-error blur by default for calculated CLTC. It prepares a modal HO correction for uncertainty and
restores the joint phase covariance on a 32 × 32 grid over the supplied
cropped physical pupil before FFT padding. Full evaluates metric
covariance on that grid.

Load a resolved `HoPsfConfiguration` with the HO decoder. Set the guide
stars in that configuration. The example assumes a 500 Hz HO and LO
cadence and science directions and wavelength in `[sources_science]`.

```python
from dataclasses import replace

from astropy import units as u

from ao_core.models import FullPsfModel, FullPsfRequest
from ao_core.models.config import NaturalGuideStar, load_ao_configuration
from ao_core.models.ho import decode_ho_psf

config = load_ao_configuration("system.ini", decode=decode_ho_psf)
config = replace(
    config,
    ngs=(
        NaturalGuideStar(
            position=[15, -5] * u.arcsec,
            flux=150_000 * u.photon / u.s,
        ),
    ),
    tilt_removal="pupil_fit",
    detector_origin="geometric",
)
model = FullPsfModel(model="reduced")
request = FullPsfRequest(config=config, exposures=[0.002, 3.0] * u.s)
result = model.predict(request, include_uncertainty=True)
fwhm_sd = result.uncertainty.metrics["fwhm_mas"].variance**0.5
```

`predict(request)` returns the convolved PSFs and sets `uncertainty`
to `None`. This path ends after convolution. Both request modes return the
same PSFs in the selected precision, with the HO flux scale and corresponding
`full_flux`. With uncertainty enabled, the predictor divides each convolved
image by that flux for the Strehl (`sr`), FWHM (`fwhm_mas`) and
source-centred EE100 (`ee100`) responses. It evaluates atmospheric HO and LO responses on
shared modes to retain their cross-covariance across frame lags.

Each metric's variance describes one realization of the requested
exposure. Metric means follow science position order. Variances and
coefficients have `(exposure, point)` axes. For duration `T`, the
coefficient is `sqrt(T * variance) / mean` in square-root seconds.

### Batching compatible observations

A request for one configured observation uses the same scheduler and
returns one prediction. Pass a nonempty sequence of `FullPsfCase` records to vary the asterism,
science positions, wavelengths and exposures within one AO configuration.
For calculated LO, supply a tuple of `NaturalGuideStar` records as the
asterism. For fitted LO, supply a `SourceConfig` with guide directions and
magnitudes. With `include_uncertainty=True`, give each case a duration
vector. Each duration applies at every position and wavelength in its case.

```python
from ao_core.models import FullPsfCase

cases = (
    FullPsfCase(
        asterism=config.ngs,
        science_positions=[[0, 0], [10, -5]] * u.arcsec,
        wavelengths=[2.179] * u.um,
        exposures=[0.002, 3.0] * u.s,
    ),
    FullPsfCase(
        asterism=config.ngs,
        science_positions=[[0, 0]] * u.arcsec,
        wavelengths=[1.654, 2.179] * u.um,
        exposures=[3.0] * u.s,
    ),
)
results = model.predict(
    FullPsfRequest(config=config, cases=cases),
    include_uncertainty=True,
)
first_case_at_k = results[0][0]
```

The batch result is always a tuple of cases, each containing a tuple of
predictions in wavelength order. Within each prediction,
the PSF cube follows science position order and sampling variance follows
exposure and science position order. Each wavelength retains its own
metadata and full-plane flux.

Within a batch, the model solves LO once per distinct asterism.
It processes the union of science positions at each wavelength and shares the HO images
across cases. Sampling uncertainty prepares the common LO temporal response
once per asterism and wavelength and evaluates its position-dependent
contribution at each science point. Compatible exposures share metric covariance lags
and apply their own weights. Reduced reuses a science point's pupil coherence
for every matching asterism and exposure, then releases it before the next point.
Full uses the grid and Fourier period for the longest exposure in the
original request. A shorter exposure can therefore have a different variance
than in a standalone request. Request-local preparation is released at the end of each call.

Explicit batches have a default budget of 4 GB (4,000,000,000 bytes) for
estimated peak AO Core execution buffers and results. Set a positive integer
`max_buffer_bytes` to override the default or to check a configured
observation. An oversized batch raises `MemoryError` before prediction and
reports the estimate and limit. Callers choose how to group their requests.

For supplied science images, use `FullPsfInputs.science_ho_shape` to bound
rows and columns across wavelengths if images can exceed the resolved
detector dimensions or its field of view is unavailable. An oversized
returned image raises `ValueError`. Allow headroom for loaded products,
provider-sized inputs and numeric library overhead.

### Reusing preparation across requests

Create a caller-owned `RamCache` and pass it to the models that should
share preparation.

```python
from ao_core.models import FullPsfModel, RamCache

cache = RamCache(max_bytes=4_000_000_000)
model = FullPsfModel(model="full", cache=cache)
```

`RamCache()` defaults to 4 GB. It evicts least recently used entries.
`cache.size_bytes` reports estimated retained bytes and `cache.clear()`
releases its entries. Provide a cache to reuse optical preparation,
calculated guide-star solutions and shared covariance preparation.
The cache also retains calculated HO images by science position so a later
request can render only the missing points. Supplied HO lookups manage
their own image reuse.
Configured requests and explicit batches share work during each call.
Full MPS optical workspaces stay within the request.
The batch buffer budget applies to execution arrays and outputs. The
RAM cache has its own byte budget.

When caching a guide solution from an NGS HO lookup, the callable must
expose a `cache_identity` revision string or a tuple of strings and numbers.
Include the source revision and any bound conditions. Use the same identity
across workers to share a disk entry. Use a new identity when the callable
can return different images for an identical query. Requests for sensing
diagnostics calculate a fresh guide solution.
A science HO lookup remains independent of the guide
and covariance preparation.

### Sharing preparations across workers

```python
from ao_core.models import DiskCache, FullPsfModel

cache = DiskCache(path="prepared-cache", max_disk_bytes=20_000_000_000)
model = FullPsfModel(model="full", cache=cache)
```

Concurrent workers sharing a directory use the same disk limit. You can
reopen the same directory with a different limit between runs. If the
saved entries exceed the new budget, opening the cache evicts the least
recently used entries until they fit. Each worker's RAM tier
uses `max_bytes`, which defaults to 4 GB. Set it to zero for disk-only
retention of eligible entries. Use an owner-controlled directory on a filesystem with POSIX file locks.
The directory stores serialized Python data. Use a trusted directory and
share it only with workers you trust. Entries are keyed by resolved inputs
and the preparation code and array-library versions.

Retain reusable preparations in RAM when the time saved justifies their
memory footprint. Keep an entry RAM-only when rebuilding it is faster
than reading and deserializing it from the intended storage. Allow disk
spill when reload is faster and expected reuse repays the initial
serialization and write cost.

NGS optics and selected shared covariance preparations use `ram_and_disk`.
In regular operation, they can spill on RAM eviction, and a disk hit is
promoted when it fits.
Calculated HO images share cache entries across CPU and MPS for matching
optical inputs, field positions, HO model and precision. Reduced HO optics
can also be shared across render precisions. Shared analytical LO geometry
holds the optical calibration and covariance models. Guide measurements
supply detector noise, thresholds and sensing offsets when used.
Science optics, calculated science and NGS HO images, analytical guide
solutions, analytical field covariances, precomputed Fourier noise OTFs,
Full uncertainty pupil preparations and Reduced sampling optics use
`warmup_only`. A disk hit enters RAM if it fits.
An ordinary miss is computed for the current request and discarded.
Eviction discards the RAM copy.
The writer publishes complete entries, and workers skip a spill when
another writer or cleaner owns the lock. An entry that fits the total disk
budget can request background cleanup when available space is short. A
cleaner that acquires the lock evicts entries by last disk access. Later
spills can use that space while predictions continue. The disk budget covers serialized
entries and pending writes. `cache.disk_size_bytes` reports the published
entries. `cache.clear()` releases this instance's RAM entries.
Call [`cache.clear_disk_cache()`](reference/api.md#ao_core.models.DiskCache.clear_disk_cache)
after workers finish to delete the dedicated cache directory and its contents. Existing instances keep their RAM entries.
Create a new cache instance to use the disk path again.

### Configuring multiple disk paths

The cache looks in RAM, then searches the disk paths in order. A readonly
path reads entries from an existing directory and leaves its files untouched.
The cache accepts at most one writable path. Use `lru` for working
storage that evicts older entries when space is needed. Use `warmup` to
write disk-eligible entries directly and keep them until explicit removal.

```python
from ao_core.models import DiskCache, DiskCachePath

shared = DiskCachePath(path="shared-optics", retention="readonly")
local = DiskCachePath(
    path="local-cache", max_disk_bytes=20_000_000_000, retention="lru",
)
cache = DiskCache(paths=(shared, local))
```

To seed a path, open it with `warmup` retention and run normal predictions.
The path stores both `ram_and_disk` and `warmup_only` entries as
they are computed. A calculated science HO prediction seeds the requested
images and the optics shared with other points at the same wavelength and
configuration. Analytical LO predictions with calculated guide images seed
those images for each selected guide-star position. To seed guide solutions and
field covariances, use the calculated reconstructor noise prior and leave LO
diagnostics and error breakdown off. Use the same asterisms and science
positions in subsequent requests. Precomputed Fourier predictions seed the
noise OTF for each asterism and science image grid. The same entry can
serve different science positions. Full predictions with sampling uncertainty
seed the pupil preparation for the matching configuration, wavelength and
longest exposure in the batch. Reduced predictions with supplied science HO
images and sampling uncertainty seed the modal optics for the matching
configuration and wavelength. They can be reused across exposure durations.
Open the seeded path as `readonly` in production. A worker reads a warmed
entry from disk on its first hit
and can reuse it from RAM on subsequent calls. Call `clear_disk_cache()`
after workers finish to clear the writable path.

### Supplying prediction inputs

Pass a `FullPsfInputs` record to `predict(inputs=...)`. The optional
`science_ho` lookup returns images in the order of the positions in each
query, with their native metadata and full-plane flux. For one configured
observation, AO Core passes every requested position in order, including
repeats. For explicit batches, it queries all distinct positions once per
wavelength within the batch. Each returned cube shares detector
sampling, pupil, telescope diameter and full-plane flux.
AO Core selects the science source independently of CLTC. If omitted,
HOPC generates the images.

For CLTC, the complete `lo` provider selects fitted inputs and skips
the `ngs_ho` callback. Its lookups supply sensing and covariance
values, normalized Fourier tables for Fourier blur, and NGS metrics and
a noise prior lookup for multi-NGS reconstruction. AO Core evaluates
the prior with the measured EE and FWHM and incident photons per frame.
The fitted lookup uses the guide positions and magnitudes from each
batch case or the configured low-order sources for a single request. Fitted CLTC supports Gaussian and Fourier blur. When sampling
uncertainty is requested, AO Core reuses fitted sensing values and the solved
control. It computes the temporal response from the resolved pupil and
atmosphere, and matches the zero-lag noiseless tilt covariance to the fitted
prediction. Use the same physical AO configuration for the temporal response
and the fitted inputs, including the LO frame rate. Science PSFs must match
the configured telescope diameter. Fitted coma responses
follow the leading radial orders 3, 5 and 7.

For calculated CLTC, supply `ngs_ho` to look up guide images at the
sensing wavelength. AO Core calls HOPC to calculate guide images when
the lookup is omitted. Use `LoSensingSettings` to select
the sensing displacement grid, design noise prior and blur.

### Applying a supplied LO blur

Use `FullPsfModel.apply_blur()` to apply an angular displacement distribution
to supplied high-order images. Pass the images in science, row, column order
with their angular pixel scale. The result keeps the input grid and the flux
that falls within its footprint.

```python
from ao_core.models import FullPsfModel

psfs = FullPsfModel.apply_blur(
    ho_psfs=science_ho_psfs,
    pixel_scale=science_pixel_scale,
    displacement_distribution=lo_blur.displacement_distribution,
)
```
