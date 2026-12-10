# API Guide

The package root exposes the installed AO Core version.

```python
from ao_core import __version__

print(__version__)
```

Use `from ao_core.dispatch import dispatch` to select an implementation
by backend and precision. Prefer `Backend` and `Precision` members such
as `Backend.CPU` and `Precision.F64` from the same module. Existing string
values are also accepted. Use `fastest_backend()` to
select an available backend from the set your calculation supports.
See the [dispatch example](development.md#call-the-dispatcher).

The [Python reference](reference/api.md) lists the installed exports. The
[result I/O guide](io.md) explains how to use `ao_core.io`. The
[photometry guide](photometry.md) explains how to use `ao_core.photometry`.
The [PSF measurement guide](stats.md) explains how to use `ao_core.stats`.
The [model configuration guide](model-configuration.md) explains how to use
`ao_core.models.config`.
The [scientific models guide](scientific-models.md) describes shared model
components and the prediction APIs for
[high-order PSFs](scientific-models.md#high-order-psfs),
[low-order blur](scientific-models.md#closed-loop-low-order-blur), and
[full PSFs with optional sampling uncertainty](scientific-models.md#full-psf-prediction).
