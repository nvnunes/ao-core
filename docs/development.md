# Development

## Bootstrap

From a Git checkout, run the bootstrap script with Conda on `PATH`.

```bash
./scripts/bootstrap.sh
```

The script creates `./.conda` with Python 3.12, installs the package with its
development and documentation dependencies, enables the versioned Git hook,
and runs the checks in [Testing](testing.md).

## Daily Workflow

Refresh the editable install after dependency or package metadata changes.

```bash
./.conda/bin/python -m pip install -e ".[dev,docs]"
```

Serve the documentation locally with `./.conda/bin/mkdocs serve`.

## Prediction cache keys

Use the coarsest meaningful configuration group that preserves reuse
across predictions. Give each setting one home. Fingerprint the resolved
groups once and reuse those fingerprints in compound keys across the batch.

FITS pupils use the pupil and apodizer file fingerprints. Generated pupils
use the resolved pixels after applying any apodizer. The telescope group
includes the pupil sampling and rotation used to read the maps. The
science imaging group uses the NCPA file fingerprint. DM preparation
derives FITS tilt-fit weights from the pupil and mirror geometry. Arrays
supplied through Python use their resolved values.

### Configuration groups

| Group | Inputs |
| --- | --- |
| `telescope` | Pupil diameter and obscuration, pupil sampling and rotation, pupil and apodizer fingerprints |
| `atm` | Turbulence and wind profiles, outer scale, reference wavelength, zenith angle, air temperature, air pressure, relative humidity, and Ciddor compressibility |
| `lgs` | LGS Cartesian directions, beacon height, supplied radial offsets and azimuths, and optional magnitudes and magnitude zeropoint |
| `lgs_wfs` | LGS sensing wavelength and HO lenslet pitch, count, and grid offsets |
| `ngs_wfs` | NGS sensing wavelength, LO detector pixel scale and window, read noise (`SigmaRON`), and centroid threshold (`ThresholdWCoG`) |
| `common_dm` | Common DM prescription and calibration geometry |
| `science_dm` | Second-stage DM settings and geometry file |
| `ho_loop` | HO gain, frame rate, and delay |
| `ho_reconstruction` | DM fitting directions and weights, tomographic inversion floor, and reconstructor regularization |
| `lo_loop` | LO gain, frame rate, and delay |
| `ho_imaging` | Common-path static OPD fingerprint, pupil tilt removal, and static OPD sampling mode |
| `science_command` | Science DM command gain and delay |
| `science_imaging` | Science-arm NCPA fingerprint and detector pixel scale, window width, and origin |
| `ngs_sensing_offsets` | One-NGS and multi-NGS sensing offsets |
| `model_grid` | Full uses the modal pupil size, Zernike order, and quadrature minimums. Reduced uses the modal and science pupil sizes, Zernike order, and quadrature counts. |

### Product fingerprints

| Key | Product |
| --- | --- |
| `lookup_fourier_centroid_error` | Fourier table file |
| `interpolate_ngs_ho` | NGS HO image source file |

Hybrid updates the fitted products as one bundle. The Fourier table file's
fingerprint identifies that bundle for noise OTF caching. The key also uses
the bound zenith angle in degrees, ordered asterism, padded FFT side, science
pixel scale in mas and prediction precision. The cache applies when the
fitted provider uses the prediction precision.

### Compound keys

| Key | Composition |
| --- | --- |
| `ho_control` | `atm`, `telescope`, `common_dm`, `lgs`, `lgs_wfs`, `ho_loop`, `ho_reconstruction` |
| `lo_control` | `ho_control`, `ngs_wfs`, `lo_loop` |
| `science_control` | `science_dm`, `science_command` |

Science optics cache keys include `ho_control` for pupil sampling and
rotation. Full uncertainty pupil preparation uses `model_grid` for the grid
settings and `lo_loop` for cadence. Grouping the loop settings means a gain
or delay change also invalidates that preparation.

### Request axes

Exposure duration, science field point, asterism, and science wavelength
can vary within a batch. Configuration groups hold the inputs fixed across
these axes. Compute each axis key where the request resolves it and use
the individual value or ordered sequence the calculation consumes.

A field point is its Cartesian `(x, y)` offset in arcseconds, with
`(0, 0)` on axis. An NGS image uses the guide position. Analytical LO
uses guide positions and photon rates in request order. Fitted LO uses
positions and magnitudes. Preserve order when it indexes an array or matrix.

Round request axes when forming cache entries. Batch scheduling and
prediction use the original request values.

| Quantity | Rounding | Snap after rounding |
| --- | --- | --- |
| Cartesian position (arcsec) | `.6f` | Nearest integer within ±2e-6 arcsec |
| Wavelength (metres) | `.6e` | — |
| Magnitude | `.2f` | — |
| Photon rate (photons/s) | `.2e` | — |
| Time (seconds) | Exact | — |

### Other keys

| Key | Inputs |
| --- | --- |
| `ngs_ho` | Calculated spots use `ho_control`, `ho_imaging`, and `precision`. Reduced also uses `model_grid`. Interpolated spots use `interpolate_ngs_ho` from the lookup's `cache_identity`. |
| `precision` | Precision when a cached calculation depends on it |

### Composing keys

- Define each prediction cache entry in one `CacheKeys` method in
  `ao_core.models._cache_keys`. Name the method after the entry and list
  its dependencies there using named key groups and request-axis keys.
- Resolve configuration fingerprints and fixed request inputs once,
  including HO mode, precision, and the guide-image source. Pass each entry
  method only the inputs it still needs.
- Return a tuple of key inputs. Pass the entry name separately to the cache
  and keep the calculation, its arguments and the retention policy visible
  at the call site.

```python
key = cache_keys.uncertainty_pupil(wavelength=wavelength_key, max_exposure=max_exposure_key)
pupil = cache.get_or_compute(
    "uncertainty_pupil", key, PupilSampling.prepare, config, wave, *grid, policy="warmup_only",
)
```

For Full uncertainty, the longest exposure selects the pupil preparation
grid and `lo_loop` supplies the cadence. A calculation that returns one
value per exposure would use the ordered exposure sequence.

Share a key when the cached result is interchangeable. Include model,
precision, or backend only when it affects safe reuse. Verify misses for
changes that affect the value and identical keys for the intended reuse
cases. The `residual_coma` key uses `ho_control` and `lo_loop` derived from
the fitted controller's gain, delay, and frame rate.

Analytical guide control and field covariance use the same `ngs_ho` source
identity. A file-backed lookup can use its content fingerprint when the
configuration and asterism key already identify the observation. A shared
interpolator allows both HO models to use the same warmed result at matching inputs.
See [cache usage](scientific-models.md#reusing-preparation-across-requests).

### Cache Layout on Disk

The four scientific revision constants live in `ao_core.models._revisions`.
The disk cache selects a subdirectory for each entry using the revisions of
the calculations that prepare it. The examples below use revision 1.

| Directory under a cache root | Cached preparations | Revisions |
| --- | --- | --- |
| `ho/ho-1/` | Science and NGS optics and HO PSFs, Reduced sampling optics | HO |
| `lo/ho1-lo1/` | Analytical LO geometry, guide solution, field covariance, residual coma | HO, LO |
| `lo-blur/lo1-blur1/` | Precomputed Fourier noise OTF | LO, LO Blur |
| `sampling-uncertainty/ho1-sampling1/` | Full uncertainty pupil | HO, Sampling Uncertainty |

Increment the owning revision in the same change that makes a stored
preparation incompatible. For example, a new guide-loop solve bumps
`LO_REVISION` and selects new LO and LO blur directories. Comments and refactors
that preserve the stored calculation leave the revisions alone. Changes to
the serialization contract use the disk format tag.

Each entry has a subdirectory named for the entry, such as
`lo/ho1-lo1/guide_solution/`. Entries without a model revision use
`entries/<entry_name>/`. Disk filenames hash the entry name, key inputs,
retention policy, format tag and runtime compatibility fingerprint. Each
writable root shares one lock and byte budget across revisions.

After workers finish, pass entry names to clear those preparations across
revisions in the writable path.

```python
cache.clear_disk_cache(entry_names=("science_optics", "science_ho_psf"))
```

Older cache files still count toward the disk budget and are eligible for
full cache cleanup. To reuse files stored in hashed entry directories, stop
cache users and rename each directory to its entry name under the same model
revision. The filenames stay the same.

## Backend Dispatch

### Orchestrate the Calculation

Keep the sequence of calculations visible in the CPU orchestrator. Call
CPU-only steps directly. Use `dispatch()` for a step with multiple backend
methods. Pass state as ordinary arguments and results and let the workflow
manage reuse and lifetime.

### Call the Dispatcher

Pass the backend, resolved precision, and method mapping positionally.
This example prepares metric weights on CPU and dispatches the covariance
calculation.

```python
from ao_core.models._dispatch import dispatch

weights = prepare_metric_weights(pupil)
methods = {
    ("cpu", "float64"): metric_covariance_cpu,
    ("cpu", "float32"): metric_covariance_cpu,
    ("mps", "float32"): metric_covariance_mps,
}
result = dispatch(backend, precision, methods, covariance, weights=weights)
```

Each dispatched calculation provides a CPU method for every precision it
supports. Accelerator methods are optional for each pair. Dispatch uses
the requested pair when its method and backend are available. Otherwise
it uses CPU at the same precision.

Dispatch discards any `precision` in the forwarded keyword arguments.
It passes the positional precision as a keyword only to a method that
explicitly declares a keyword-capable `precision` parameter. A shared CPU
method can declare `*, precision`. A method with a fixed precision can omit
it. Dispatch forwards the remaining arguments and returns the method's
result directly.

### Test Backend Methods and Dispatch

- **Numerical agreement.** Keep parity tests with the calculation they
  compare. Call the CPU and accelerator methods directly at the
  smallest practical calculation boundary. Parametrize meaningful cases.
  Share prepared inputs, numerical settings, precision, and any sampled
  draws. Check output shape, units where applicable, and values with
  calculation-specific tolerances. Use an absolute tolerance where values
  can approach zero. Compare scientific outputs across precisions separately.
  The pupil metric covariance example compares the quadratic contraction
  at float32 and checks the Sobol remainder with identical draws. See
  `tests/parity/test_sampling.py`.
- **Dispatch behavior.** Put shared dispatcher tests in
  `tests/dispatch/test_contract.py`. Use small stand-in methods to verify
  which callable runs and what arguments it receives. Check that an unavailable
  accelerator falls back to CPU at the same precision. Check precision
  forwarding for a method that declares it and one that omits it. Include
  a conflicting `precision` keyword to verify the positional value wins.
- **Workflow wiring.** Put dispatch wiring tests in
  `tests/dispatch/test_<area>.py`, for example `tests/dispatch/test_ho.py`.
  Exercise the normal model entry point and verify that it reaches the
  intended method. The pupil metric dispatch tests observe the Metal
  calls and exercise CPU fallback. See
  `tests/dispatch/test_pupil_metric_dispatch.py`.

Run the standard project checks in [Testing](testing.md), including the
slow dispatch tests when checking a backend that supports them.

## Git Hook

Bootstrap sets `core.hooksPath` to `.githooks`. The pre-commit hook runs
tests, Ruff and a strict documentation build.
