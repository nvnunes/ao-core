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

Use `dispatch()` when a calculation has multiple implementations. This
includes hardware-specific methods and CPU optimizations that make the
calculation harder to trace to the mathematical model. Keep the
calculation sequence visible in the caller and dispatch the specific
operation that varies.

Register the readable float64 reference as `(Backend.SIMPLE, Precision.F64)`.
If it also meets the CPU performance needs, register the same callable
for `(Backend.CPU, Precision.F64)`. Keep a separate optimized implementation only
when it is measurably faster and meets the equivalence tolerances.

### Call the dispatcher

Resolve the requested backend and precision once at the public execution
entry point, such as `run()` or `predict()`. Apply defaults there and pass
the pair explicitly to each operation. Model branches such as source
rotation determine which work runs. Handle workload-specific backend
requirements at the operation they affect.

Call `dispatch()` directly where the operation runs. Keep the operation
name, inline method mapping, fallback overrides, and equivalence
declaration visible in the call.

A dispatch selects one callable from a method mapping keyed by backend
and precision. Prefer `Backend` and `Precision` members in Python code,
including method maps, fallbacks, and equivalence tests. Existing strings
such as `"cpu"` and `"float64"` remain valid inputs. If a requested accelerator
is unavailable or has no method for that precision, dispatch uses CPU at
the requested precision by default.

Use `fastest_backend()` to select from CUDA, MPS, and CPU in that order.
Pass the backends your calculation implements, for example
`fastest_backend((Backend.MPS, Backend.CPU))` for a calculation with no CUDA method.
The selector uses the same availability checks as `dispatch()`.

This weighted sum dispatches between two CPU implementations. The direct
sum is the readable reference and the optimized sum is the production
method.

```python
from ao_core.dispatch import Backend, Equivalence, Precision, dispatch

result = dispatch(
    "weighted_sum",
    backend,
    precision,
    {
        (Backend.SIMPLE, Precision.F64): weighted_sum_direct,
        (Backend.CPU, Precision.F64): weighted_sum_optimized,
    },
    weights,
    values,
    equivalence=Equivalence(
        summarize=float,
        rtol={(Backend.CPU, Precision.F64): 1e-12},
    ),
)
```

Use `functools.partial` when a method needs an extra argument. Here the
bound CPU method already receives `distribution` as `self`. Binding
`distribution` to the standalone MPS function lets dispatch pass
`side` and `pixel_scale` to either callable.

```python
from functools import partial

from ao_core.dispatch import Backend, Precision, dispatch

result = dispatch(
    "centroid_noise_otf",
    backend,
    precision,
    {
        (Backend.CPU, Precision.F32): distribution.noise_otf,
        (Backend.CPU, Precision.F64): distribution.noise_otf,
        (Backend.MPS, Precision.F32): partial(fourier_noise_otf_mps, distribution),
    },
    side=side,
    pixel_scale=pixel_scale,
)
```

Use `fallbacks={Backend.SIMPLE: Backend.CPU}` to allow another route at the same
precision. An exact pair such as
`fallbacks={(Backend.MPS, Precision.F32): (Backend.CPU, Precision.F64)}` can specify the
destination precision and takes precedence over a backend-wide rule.
Use `fallbacks={Backend.MPS: None}` to require an available MPS method when
MPS is requested. Dispatch tries one fallback and raises `KeyError` if
neither pair can run.

Dispatch forwards the selected precision to methods that accept it as
a keyword. It forwards ordinary arguments and returns the method's result.

### Run equivalence checks

Compare results at the lowest level possible. A single `dispatch()` call
is the smallest unit of comparison. Move the comparison outward only as
far as needed to reach a comparable result.

The calculation declares what to compare through its `equivalence=`
argument. The test opens an `EquivalenceContext` and runs the same
request through the normal model API once for the reference and once
for each alternate pair. Use `Backend.SIMPLE` at float64 for the readable
reference when the model exposes it.

In this example, the application's `predict()` calls the `weighted_sum`
dispatch above. The dispatch already declares its comparison. The test
can check that the named operation passed after the predictions run.

```python
from ao_core.dispatch import Backend, EquivalenceContext, Precision

with EquivalenceContext(
    reference=(Backend.SIMPLE, Precision.F64),
    alternates=[(Backend.CPU, Precision.F64)],
) as context:
    for backend, precision in context.runs():
        model.predict(request, backend=backend, precision=precision)

    context.check(expected_passes=("weighted_sum",))
```

Use `context.check()` to verify equivalence and coverage for the work that
ran. `expected_passes` also requires a direct pass for each named
comparison in every alternate run. When inspecting results explicitly,
write a separate `in` assertion for each required name.

Use `expected_fallbacks` for a dispatch that intentionally selects a
different pair. Key the mapping by the dispatch name and the requested
alternate pair. The value is the backend and precision that must run.
This expectation replaces a direct pass for that dispatch in that run.
Declare fallbacks for the alternates included in the test.

```python
context.check(
    expected_passes=("prepare_profile", "render_profile"),
    expected_fallbacks={
        ("prepare_profile", (Backend.MPS, Precision.F32)): (Backend.CPU, Precision.F64),
    },
)
```

An expected fallback verifies which implementation ran. Include a CPU
alternate to compare that implementation numerically. Use
`context.report()` to display the underlying comparison outcomes.

### Declare compared results

Give a dispatch an optional `equivalence=` declaration. Key tolerance
mappings by the alternate backend and precision pairs. For a
`Backend.SIMPLE` float64 reference compared with CPU float64 and MPS
float32, the mapping has entries for the CPU and MPS pairs.

```python
{
    (Backend.CPU, Precision.F64): 1e-12,
    (Backend.MPS, Precision.F32): 1e-5,
}
```

Each summary function returns one compact object that the test can keep
after the model reuses its buffers. Use a scalar to apply one tolerance
to all summaries, or a sequence to assign a tolerance per summary. Use
either form on its own when it applies to every alternate. The default
comparator checks finite numeric values against
`atol + rtol * abs(reference)` and compares integer summaries exactly
when both tolerances are zero. A custom
`compare(actual, reference, *, rtol, atol)` returns `None` for equivalent
summaries or a description of the difference.

### Compare a result across operations

Use `equivalence_scope()` in the model implementation to cover dispatches
whose results cannot be compared directly. For example, CPU and MPS
methods may return different intermediate objects that an orchestrator
uses to produce the same local quantity. Enclose the smallest sequence
that produces that quantity. Record it with `scope.result()` as soon as
it is available, then exit the scope. Use compact summaries and
tolerances suited to the result. The test still opens
`EquivalenceContext` and uses the normal model API.

```python
from ao_core.dispatch import Backend, Equivalence, Precision, dispatch, equivalence_scope

with equivalence_scope("pupil_coherence", key=science_point) as coherence_scope:
    prepared = dispatch(
        "prepare_pupil_coherence",
        backend,
        precision,
        {
            (Backend.SIMPLE, Precision.F64): prepare_pupil_cpu,
            (Backend.CPU, Precision.F64): prepare_pupil_cpu,
            (Backend.MPS, Precision.F32): prepare_pupil_mps,
        },
        science_point,
        inputs,
        equivalence=Equivalence(skip="Backends return different intermediate objects"),
    )
    lags = compute_coherence_lags(prepared)
    coherence_scope.result(
        lags,
        equivalence=Equivalence(
            summarize=(rms, peak),
            rtol={(Backend.CPU, Precision.F64): 1e-12, (Backend.MPS, Precision.F32): 1e-5},
        ),
    )
```

Scopes can nest. The test matches repeated results by enclosing scope
path and occurrence. Use a stable key such as a science point when
siblings can execute in different orders.

Dispatches are recorded while the equivalence context is active where
they execute. To record dispatches in a thread pool, propagate the
context to the worker. Compare results from separate processes in
an enclosing scope in the calling process. Use
`Equivalence(skip="reason")` when backends produce different coordination
objects. A comparison of an enclosing scope covers that dispatch, even
when the enclosing comparison fails. A dispatch with neither a direct
comparison nor a compared enclosing scope is reported as uncovered.
`context.check()` fails when any comparison fails or work is uncovered.

A `covered` dispatch can have used a fallback or appeared in only one
run. To require a particular implementation, check the recorded
`reference_backend` and `alternate_backend` for the dispatch in each
alternate run. An accelerator test can also disable fallback for the
dispatch under test.

Use a separate workflow test when final model outputs have their own
acceptance criteria. A passing final output establishes agreement at the
workflow level. Require the named dispatches to pass when the test is
intended to verify their implementations.

These runs share the original request. Upstream differences can affect
intermediate inputs. A focused test with identical prepared inputs can
help isolate a discrepancy when needed.

### Organize dispatch tests

- **Model equivalence.** Put tests of the normal model entry point in
  `tests/dispatch/test_<area>.py`, such as `tests/dispatch/test_ho.py`.
  If a test requires a specific backend, check the recorded backend or
  disable fallback for the dispatch under test.
- **Dispatch behavior.** Put shared dispatcher tests in
  `tests/dispatch/test_contract.py`. Use small stand-in methods to verify
  which callable runs and what arguments it receives. Verify that
  unavailable accelerators fall back to CPU at the same precision.

Run the standard project checks in [Testing](testing.md), including the
slow dispatch tests when checking a backend that supports them.

## Git Hook

Bootstrap sets `core.hooksPath` to `.githooks`. The pre-commit hook runs
tests, Ruff and a strict documentation build.
