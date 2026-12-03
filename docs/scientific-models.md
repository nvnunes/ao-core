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
Supply exactly four laser guide stars and a finite, positive beacon height
that already includes the projection for the observing geometry.

For custom metric covariance, use `phase_responses` to combine the modal
basis, zero-lag covariance, metric influence kernels and pupil coherence.
Pass those responses and the modal lag covariance to `metric_covariance`.

Set `detector_pixels` from
`configuration.low_order_detector.field_of_view.to_value(u.pix)`, converted
to an integer, and pass the same value to `PixelSpot`, `DirectCentroid` and
`centered_measurement_noise`. The shared configuration reads it from
`[sensor_LO] FieldOfView`. All three default to five pixels per side.
Pixel coordinates are centred for odd and even windows; flux and Jacobian
pixel axes use row-major order. The Gaussian prior retains its wide reference
field and supports windows up to 51 pixels per side.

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
refraction direction from the Cartesian science offset. For an on-axis
point, it uses the supplied polar azimuth, or zero if the input was purely
Cartesian.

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

Use `HoPsfModel(backend="cpu", precision="float32")` for mixed-precision
execution. It uses float32 for science DM spline sampling, phase–command
slope products, residual covariance blocks and atmospheric pupil-pair
integration. The phase–sensor-mean spectral products and inverse FFTs use
complex64.
CPU defaults to `precision="float64"`. Physical coordinates, spline
preparation, reconstruction solves, and two-stage command covariance
assembly use float64. CPU execution also sums cross moments in float64.
Static diffraction, original-map transfer and detector transforms also use
float64. Before image formation in mixed precision, the model evaluates up
to 64 pupil-pair phase variances in float64. If a variance falls within
eight times the estimated float32 roundoff, or if a float32 render fails
a phase-variance or intensity check, the model recomputes that point's
cross moments and renders it once in float64. A failed float64 check
raises an error.

Select `backend="mps"` to run phase–command slope queries and spectral
products, residual covariance assembly, and pupil-pair integration on
Metal. MPS defaults to and requires `precision="float32"`. It requires the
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
pupil mode basis. Supply four LGS directions and a finite beacon height,
the fitting field, and the common HO loop. Set the residual HO loop to
unit gain with one frame of delay to apply the directional modal correction.
The common loop sets the frame cadence.

Reduced uses `ModalPupilSamples`, `SciencePupilSamples` and
`ZernikeRadialOrder` from [Sampling Settings](#sampling-settings). It uses
`ScienceMinRadialNodes` and `ScienceMinAngularNodes` as fixed quadrature
sizes. Reduced restores pupil coherence using the native static OPD map. The Fourier period must
cover the pupil and output window with an even integer number of native
pupil samples. Both detector origins and the full-plane flux convention
are the same as for Full. With `tilt_removal="pupil_fit"`, Reduced uses
equal weights on illuminated native samples for static OPD and on occupied
compact samples for atmospheric phase. Full weights the fit by pupil
intensity. The distinction matters for pupils with nonuniform transmission.

The modal correction and detector transform use float64. With
`precision="float32"`, the atmospheric exponential for each pupil pair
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

Use [Full PSF Prediction](#full-psf-prediction) for direct PSF prediction
with sampling uncertainty. Use `LegacySamplingUncertaintyModel` to reproduce
calculations with the standalone uncertainty models and their mean PSFs.
Supply a shared `Configuration`, science wavelength, Cartesian field
positions and exposure durations on `UncertaintyRequest`. The model derives
the PSF pixel scale from the wavelength and pupil Fourier grid.

```python
from astropy import units as u

from ao_core.io.ini import read_ini
from ao_core.models.config import Configuration, NaturalGuideStar
from ao_core.models.uncertainty import (
    LegacySamplingUncertaintyModel,
    UncertaintyRequest,
)

ini_path, ini_parser = read_ini("system.ini")
base_config = Configuration.from_ini(ini_parser, ini_path=ini_path)
ngs = [NaturalGuideStar(position=[15, -5] * u.arcsec, flux=150_000 * u.photon / u.s)]
config = base_config.with_updates(ngs=ngs, zenith_angle=20 * u.deg)
request = UncertaintyRequest(
    config=config,
    wavelength=1.65 * u.um,
    positions=[[0, 0], [25, 0]] * u.arcsec,
    exposures=[0.5, 1.0] * u.s,
    model_type="fast",
)
result = LegacySamplingUncertaintyModel(device="cpu").predict(request)
```

`with_updates()` returns a new configuration. Supply the NGS collection
in Cartesian angular order with incident photon rates at the NGS sensor.
The model derives the photon counts and native frame interval from the
common HO and LO loop rate. The five-pixel detector uses `[sensor_LO]`
`PixelScale`, `SigmaRON` and `ThresholdWCoG`.

`Configuration.from_ini()` resolves relative pupil, apodizer and static
OPD paths against `ini_path`. It uses `[telescope] TelescopeDiameter`
and `Resolution` for sample pitch. For in-memory use, pass a `Pupil`
with amplitude, pitch and optional static OPD to `Configuration()` or
`with_updates(pupil=pupil)`. An explicit zenith angle takes precedence
over `[telescope] ZenithAngle`. During preparation the sampling model
resolves zenith `Seeing` or the Fried parameter using the P3 convention,
then projects the atmosphere and finite beacon height once.

Multiple NGSs require `ngs_noise_covariance` on the request. This is
the angular measurement-noise covariance used to determine the
reconstructor weights. Its axes are interleaved x/y in configured
NGS order. A calibrated covariance can be passed directly. To calculate
one from a supplied EE/FWHM convention, use
`gaussian_ngs_noise_covariance(config, ee=ee, fwhm=fwhm)`.

`predict_many()` retains input request order and reuses compatible
preparation across points, wavelengths and exposures. Fast contracts the
modal covariance through finite Gaussian order. Balanced keeps all orders
of the modal covariance. Full uses the restored pupil covariance for all
orders. By default, the three levels share a restored mean formed from
Reduced's HO response and the LO tilt covariance, including the same-frame
HO–LO cross-covariance. All three measure EE100 in a
100 mas square centered at the nominal source. The sampling calculation uses
four laser beacons. Fast optionally accepts
`FastSettings(remove_science_tilt=True)` as `model_settings`.

Set `FastSettings(mean_psf_provider=provider)` to supply a different mean for
Fast. The provider takes the science wavelength and an angular x/y position as
quantities. It returns a `MeanPsf` containing a geometrically centered image,
normalized to the full-plane flux, and its angular pixel scale. Supply the
same mean for all exposures in the case. Fast uses that image for the metric
values, image gradients, and pure quadratic tilt response.

CPU uses float64. The `metal` installation extra supplies PyTorch for
`device="mps"`, which uses float32 for Metal contractions. `dtype` can
explicitly confirm the selected device precision.
The spatial grid schedule covers whole native-frame exposures up to 20 s.
Metal is used through 10 s, with CPU quadrature for nonfinite Metal remainders.

### Sampling Settings

The optional `[sampling_uncertainty_model]` section maps directly to
`config.sampling_uncertainty_model`, a `SamplingSettings` record. Both
construction paths use the defaults below for omitted values.

```ini
[sampling_uncertainty_model]
ModalPupilSamples = 64
SciencePupilSamples = 64
SensingPupilSamples = 96
ZernikeRadialOrder = 11
SensingRadialNodes = 40
SensingAngularNodes = 48
ScienceMinRadialNodes = 80
ScienceMinAngularNodes = 192
```

Pupil sample counts are per side. The science node counts are lower
bounds applied to the exposure-dependent spatial grid. The science Fourier
period is the larger of twice the exposure and four pupil crossing times
at the slowest nonzero wind speed. It is rounded up to whole native frames.
For an entirely stationary atmosphere, the period is twice the exposure.
The model derives the occupied frequency bins and evaluates the lags at
the native frame cadence.

### Predictions

An `UncertaintyPrediction` retains point and exposure order. Each
`UncertaintyMetricPrediction.mean` gives one reference mean per field point.
The model evaluates it at zero lag on the configured baseline spatial Fourier
grid using `ScienceMinRadialNodes` and `ScienceMinAngularNodes`. Variance
and sampling uncertainty coefficient have `(exposure, point)` axes. For each
duration `T`, the coefficient is `sqrt(T * variance) / mean` in square-root
seconds. Divide by `sqrt(T)` for the relative standard deviation of one
realization.

Pass `diagnostics=True` to `predict()` or `predict_many()` to inspect the
temporal quadrature grids and their grid-specific means. The diagnostic grids
give radial and angular node counts and periods in seconds, in exposure order.
`diagnostics.mean_by_exposure` maps each metric to its means on those grids
with `(exposure, point)` axes. By default `diagnostics` is `None`.

To average a supplied lag covariance over independent realizations, use
`exposure_variance`.

## Closed-Loop Low-Order Blur

The Closed-Loop Tilt Covariance (CLTC) model predicts angular displacement.
Call `LoBlurModel.predict()` with a `LoBlurRequest` carrying the resolved
physical configuration, guide stars and science directions. Guide stars carry
incident photon rates. Supply a geometrically centred HO image as a
fraction of incident flux in `NaturalGuideStar.ho_psf` and its angular
pixel scale in `ho_pixel_scale`. Leave all guide PSFs unset to calculate
them with HOPC. Reduced uses a single Gaussian. Full uses sampled centroid
errors propagated through the LO controller. Use the resolved configuration
shown under [Full PSF Prediction](#full-psf-prediction).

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
paths requires four finite laser beacons. An active modal science DM loop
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

Each `FullPsfModel.predict()` call prepares one configured science
wavelength and one guide-star asterism. All science positions share
that call's HO preparation and LO solve.
For sampling uncertainty, compatible exposures share the metric covariance
lags and apply their own exposure weights. The model releases the HO images
and LO displacement distribution after convolution unless requested through
`requested_outputs=`.

### Supplying prediction inputs

Pass a `FullPsfInputs` record to `predict(inputs=...)`. The optional
`science_ho` lookup supplies field images in request order with their
native metadata and full-plane flux. AO Core selects this source
independently of CLTC. If omitted, HOPC generates the science images.

For CLTC, the complete `lo` provider selects fitted inputs and skips
the `ngs_ho` callback. Its lookups supply sensing and covariance
values, normalized Fourier tables for Fourier blur, and NGS metrics and
a noise prior lookup for multi-NGS reconstruction. AO Core evaluates
the prior with the measured EE and FWHM and incident photons per frame.
Use the configured low-order positions and magnitudes for the fitted
lookup. Fitted CLTC supports Gaussian and Fourier blur. When sampling
uncertainty is requested, AO Core reuses fitted sensing values and the solved
control. It computes the temporal response from the resolved pupil and
atmosphere, and matches the zero-lag noiseless tilt covariance to the fitted
prediction. Use the same physical AO configuration for the temporal response
and the fitted inputs, including the LO frame rate. Science PSFs must match
the configured telescope diameter. Fitted coma responses
follow the leading radial orders 3, 5 and 7.

For calculated CLTC, supply `ngs_ho` to look up guide images at the
sensing wavelength. The supplied images replace any image in the
guide-star record. With no lookup, AO Core uses resolved guide images
when present and calls HOPC otherwise. Use `LoSensingSettings` to select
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
