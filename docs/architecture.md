# Architecture

This document defines AO Core's ownership and public API boundaries.

AO Core is a shared library for adaptive optics software. The `ao_core.io`
module defines the result-file format and reads and writes its datasets.
Producers calculate their outputs, define additional fields and manage batch
execution and resumption.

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
and metric response. The sampling uncertainty model composes these components to
estimate the uncertainty of PSF metrics averaged over finite exposures.
Applications own instrument prescriptions, native data interpretation and
simulation orchestration. The sampling uncertainty model uses physical
response and covariance propagation to predict measurement variability.
Measured values from supplied PSFs come from `ao_core.stats`.

`ao_core.models.ho` provides the analytical high-order PSF model.
`HoPsfModel` offers Full finite-aperture correction and Reduced modal
correction. Full composes physical WFS and mirror responses, including the
common–science command cross-covariance when both stages are active.
The analytical residual-coma calculation reuses Full's finite-aperture
common-mirror preparation. Sampling Uncertainty reuses Reduced's modal
HO correction and combines it with LO at the covariance level.
`ao_core.models.lo` provides analytical covariance and NGS sensing models
and the closed-loop solve for Single Gaussian, Sampled Centroid Error and
Fourier Centroid Error displacement distributions. Applications supply the physical inputs and evaluate the
covariance blocks at the feedback strengths returned by the solve.
`ao_core.models.FullPsfModel` applies the resulting distribution to a supplied
HO PSF on its detector grid. Applications own source selection, caches,
fitted products and their interpolation.
[Scientific models](scientific-models.md#closed-loop-low-order-blur)

The package root exposes `__version__`. The
[API guide](api.md) and [Python reference](reference/api.md) describe
supported interfaces.

The storage adapter for an existing producer can use the internal
`results.initialize_layout()` and `results.diagnostic_shape()` helpers
after applying its own input checks. The `schema` and `hdf5` modules provide
the storage definitions and dataset access those adapters share. Changes
to these helpers are coordinated with their consuming packages. The
[result I/O guide](io.md) defines the public API for producers and readers.
