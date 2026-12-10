# Architecture

This document defines AO Core's ownership and public API boundaries.

AO Core is a shared library for adaptive optics software. The `ao_core.io`
module defines the result-file format and reads and writes its datasets.
Producers calculate their outputs, define additional fields and manage batch
execution and resumption.

`ao_core.dispatch` checks device availability and selects a callable by
backend and precision. Callers supply the implementations, can override
fallbacks, and own the calculation sequence.

`ao_core.photometry` defines unit-aware NGS magnitude and WFS photon
conversions. The caller supplies the calibration and applies any
instrument-specific rounding. See the [photometry guide](photometry.md).

`ao_core.stats` measures PSF images and cubes using physical metadata and
returns unit-aware measurements. Callers supply the images and choose the
measurements. See the [PSF measurement guide](stats.md).

`ao_core.io.ini` reads INI files, decodes values and resolves relative paths.

`ao_core.models.config` defines shared physical input records and decodes
their AO INI fields. The INI and in-memory paths produce the same records.
Consumers can supply guide stars and update case inputs through
`Configuration.with_updates()`. Model preparation applies the geometry
for the effective case. Applications interpret their own INI fields and
resolve their own providers. See the [model configuration guide](model-configuration.md).

`ao_core.models` provides reusable calculations for atmosphere, pupil
projection, sensing, reconstruction, control, residual covariance, optics,
and metric response. Applications own instrument prescriptions, native
data interpretation, source selection, fitted products and interpolation.
Measured values from supplied PSFs come from `ao_core.stats`.

`ao_core.models.ho.HoPsfModel` produces the analytical HO PSF. Full
composes finite-aperture WFS and mirror responses, including common–science
command covariance with two stages. Reduced uses a modal correction.
The analytical residual-coma calculation uses the same common-mirror
calculation as Full.

`ao_core.models.lo.LoBlurModel` produces an angular displacement
distribution from a resolved analytical configuration. The blur
implementations also take covariance and sensing inputs supplied by
applications, for example from fitted products.

`ao_core.models.FullPsfModel` combines HO and LO by convolution. Each
request owns its preparation and releases the component models after
extracting their results. CLTC prepares the atmosphere, pupil and common
mirror correction separately from the guide-star sensing and feedback
solve. Sampling uncertainty uses the convolved PSF, solved LO inputs and
noiseless residual covariance to estimate each PSF metric's finite-exposure
variance from the joint HO and LO temporal response. Reduced reuses the
modal HO correction from its mean calculation.
Full uses its finite-aperture HO calculation to render the mean and prepares
a separate modal correction for the temporal covariance. [Scientific models](scientific-models.md#full-psf-prediction)

The Full PSF calculation also accepts typed lookups for science HO images,
NGS HO images and fitted CLTC inputs. AO Core selects and calls the lookups
and owns the control solve, residual covariance and convolution. The
application owns the artifacts, interpolation and observing configuration
bound to each lookup.

The package root exposes `__version__`. The
[API guide](api.md) and [Python reference](reference/api.md) describe
supported interfaces.

The storage adapter for an existing producer can use the internal
`results.initialize_layout()` and `results.diagnostic_shape()` helpers
after applying its own input checks. The `schema` and `hdf5` modules provide
the storage definitions and dataset access those adapters share. Changes
to these helpers are coordinated with their consuming packages. The
[result I/O guide](io.md) defines the public API for producers and readers.
