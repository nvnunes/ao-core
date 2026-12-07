"""Modal field covariance including low-order feedback and temporal sampling."""

from __future__ import annotations

import numpy as np
from astropy import units as u

from .config import Configuration
from .control import tip_tilt_feedback
from .ho._modal import ModalHoCorrection, _frame_delay, _required
from .pupil import ModalPupil
from .reconstruction import lo_reconstructor


class FieldCovariance(ModalHoCorrection):
    """Shared modal atmospheric residual, with field-dependent MOAO correction.

    An instantaneous grid keeps one node per conjugate pair on even polar
    rings and doubles its weight for real zero-lag contractions.
    An optional tilt_noise_prior specifies reconstruction-design covariance in
    reference-wavelength modal phase radians squared. Runtime detector noise is
    propagated separately; omitting the prior preserves the noise-free model.
    Supply the laser guide-star directions and their common finite positive
    beacon height projected for the observing geometry. Direction queries
    use radians. Spectra use the modal basis in radians squared at the
    requested wavelength. With common_only, the residual includes only
    the common high-order correction. A temporal grid with dt=None retains
    only the occupied range of frequency bins, bounded by the native
    controller cadence. For common-only or instantaneous calculations,
    period=None prepares covariance
    without generating temporal bins.

    The covariance uses the layer spectrum and modal cross-spectrum
    from Eqs. (19) and (43). Eq. (42) gives the circular-pupil response
    corresponding to the sampled modal transform. [Plantet et al. (2022)](https://arxiv.org/pdf/2209.00931)
    """

    def __init__(
        self,
        configuration: Configuration,
        pupil: ModalPupil,
        wavelength: u.Quantity,
        radial=40,
        angular=48,
        period=40.0,
        dt=0.01,
        *,
        tilt_noise_prior=None,
        sensing_gains=None,
        sensing_ho=None,
        angular_offset=0.0,
        instantaneous=False,
        compact=False,
        common_only=False,
    ):
        self.period, self.dt = period, dt
        if common_only and tilt_noise_prior is not None:
            raise ValueError("A common-only field has no low-order noise prior")
        if period is None and not (common_only or instantaneous):
            raise ValueError("A temporal Fourier period is required for science lags")
        super().__init__(
            configuration,
            pupil,
            wavelength,
            radial,
            angular,
            angular_offset=angular_offset,
            instantaneous=instantaneous,
            compact=compact,
            common_only=common_only,
        )
        frequencies, layer_slices = self.frequencies, self.layer_slices
        ho_interval = self.frame_interval
        original = self.original[:, : len(self.fx)]
        fx, fy = self.fx, self.fy
        h = self.nmodes - 2
        if common_only:
            ngs = np.empty((0, 2))
            lo_loop = None
        else:
            low_order = _required(
                configuration.low_order_sources, "Guide stars", "directions"
            )
            ngs = low_order.directions.to_value(u.rad)
            lo_loop = _required(
                configuration.low_order_loop,
                "Low-order loop",
                "gain",
                "frame_rate",
                "delay_frames",
            )

        tilt_target, tilt_covariance = (
            np.zeros((2, 2 * len(ngs))),
            np.zeros((2 * len(ngs),) * 2),
        )
        if not common_only:
            for selection, height in zip(layer_slices, self.layer_heights, strict=True):
                weights = self.weights[selection]
                ngs_phase = np.exp(
                    2j * np.pi * height * (ngs[:, :1] * fx + ngs[:, 1:] * fy)
                )
                tilt = (ngs_phase[:, None] * original[None, :2]).reshape(
                    2 * len(ngs), -1
                )
                tilt_covariance += ((tilt * weights) @ tilt.conj().T).real
                tilt_target += ((original[:2] * weights) @ tilt.conj().T).real
        # Optional design prior is in the reference-wavelength modal-phase basis.
        prior = None
        if tilt_noise_prior is not None:
            prior = np.asarray(tilt_noise_prior, dtype=float)
            if (
                prior.shape != tilt_covariance.shape
                or not np.isfinite(prior).all()
                or not np.allclose(prior, prior.T)
                or np.linalg.eigvalsh(prior).min() < -1e-12
            ):
                raise ValueError(
                    "Require a finite symmetric PSD modal tilt-noise prior"
                )
        # The native single-NGS path applies the measured tilt directly (R=1).
        tilt_reconstructor = (
            np.empty((2, 0))
            if common_only
            else lo_reconstructor(
                tilt_covariance,
                tilt_target,
                np.zeros_like(tilt_covariance) if prior is None else prior,
                method="pinv",
            )
        )
        gains = (
            np.tile(np.eye(2), (len(ngs), 1, 1))
            if sensing_gains is None
            else np.asarray(sensing_gains, float)
        )
        ho_response = (
            np.zeros((len(ngs), 2, h))
            if sensing_ho is None
            else np.asarray(sensing_ho, float)
        )
        if gains.shape != (len(ngs), 2, 2) or ho_response.shape != (len(ngs), 2, h):
            raise ValueError("Require per-NGS 2x2 sensing gains and 2xHO responses")
        if not np.isfinite(gains).all() or not np.isfinite(ho_response).all():
            raise ValueError("Sensing response must be finite")
        tilt_feedback = (
            np.zeros((2, 2))
            if common_only
            else tip_tilt_feedback(tilt_reconstructor, gains)
        )
        self.tilt_reconstructor = tilt_reconstructor
        self.tilt_feedback = tilt_feedback
        self.lo = np.zeros((2, len(frequencies)), complex)
        gain = None if common_only else float(lo_loop.gain.value)
        lo_interval = (
            None if common_only else float(lo_loop.frame_interval.to_value(u.s))
        )
        lo_delay = None if common_only else _frame_delay(lo_loop.delay_frames)
        if lo_interval is not None and lo_interval != ho_interval:
            raise ValueError("The modal controller uses one common HO and LO cadence")
        if not common_only:
            for selection, height in zip(layer_slices, self.layer_heights, strict=True):
                frequency = frequencies[selection]
                command = self.common[:, selection]
                z = np.exp(-2j * np.pi * frequency * lo_interval)
                left = (1 - z)[:, None, None] * np.eye(2) + gain * z[
                    :, None, None
                ] ** lo_delay * tilt_feedback
                right = gain * z[:, None, None] ** lo_delay * tilt_reconstructor
                transfer = np.linalg.solve(left, right)
                ngs_phase = np.exp(
                    2j * np.pi * height * (ngs[:, :1] * fx + ngs[:, 1:] * fy)
                )
                ngs_ho = original[None, 2:] * ngs_phase[:, None] - command[None]
                ngs_tilt = ngs_phase[:, None] * original[None, :2]
                sensed = (
                    np.einsum("gij,gjf->gif", gains, ngs_tilt)
                    + np.einsum("gih,ghf->gif", ho_response, ngs_ho)
                ).reshape(2 * len(ngs), -1)
                self.lo[:, selection] = np.einsum("fij,jf->if", transfer, sensed)
        if instantaneous or period is None:
            return
        bins = np.rint(frequencies * period).astype(int)
        self.zero = bins == 0
        if compact:
            self.temporal_bins = bins
        positive = np.flatnonzero(bins > 0)
        self.positive = positive[np.argsort(bins[positive], kind="stable")]
        selected = bins[self.positive]
        self.bin_values, self.starts = np.unique(selected, return_index=True)
        self.ends = np.searchsorted(selected, self.bin_values, side="right")
        self.positive_weights = self.weights[self.positive]
        largest_bin = int(
            np.max(np.abs(bins))
            if self.paired_temporal
            else self.bin_values.max(initial=0)
        )
        if dt is None:
            self.bin_count = largest_bin + 1
            nyquist_bin = (round(period / ho_interval) + 1) // 2
        else:
            self.bin_count = round(period / dt) // 2 + 1
            nyquist_bin = self.bin_count - 1
        if largest_bin >= nyquist_bin:
            raise ValueError("Temporal quadrature exceeds retained Nyquist range")

    def accumulate_spectrum(self, spectrum, response, samples):
        """Accumulate the same temporal-bin Gram matrices from one Fourier tile."""
        bins = self.temporal_bins[samples]
        weights = self.weights[samples]
        if self.paired_temporal:
            # Each stored sample has the weight of its conjugate pair. Use
            # the positive-frequency member for the one-sided spectrum.
            response = np.where(bins < 0, response.conj(), response)
            weights = weights * np.where(bins == 0, 1.0, 0.5)
            bins = np.abs(bins)
        selected = np.flatnonzero(bins >= 0)
        selected = selected[np.argsort(bins[selected], kind="stable")]
        active, starts = np.unique(bins[selected], return_index=True)
        boundaries = np.r_[starts, len(selected)]
        for index, start, stop in zip(
            active, boundaries[:-1], boundaries[1:], strict=True
        ):
            values = selected[start:stop]
            modal = response[..., values]
            spectrum[:, index] += (modal * weights[values]) @ modal.conj().swapaxes(
                -1, -2
            )

    def zero_lag_weights(self, native_count):
        """Weight Fourier samples as the retained real inverse series at zero lag."""
        if self.instantaneous or self.period is None:
            raise ValueError("Temporal lag weights require a temporal grid")
        if getattr(self, "paired_temporal", False):
            bins = np.abs(self.temporal_bins)
            last = native_count // 2
            factors = np.where(bins <= last, 1.0, 0.0)
            if native_count % 2 == 0:
                factors[bins == last] = 0.5
            return self.weights * factors
        weights = np.zeros_like(self.weights)
        weights[self.zero] = self.weights[self.zero]
        last = native_count // 2
        for index, start, stop in zip(
            self.bin_values, self.starts, self.ends, strict=True
        ):
            if index > last:
                break
            factor = 1 if native_count % 2 == 0 and index == last else 2
            weights[self.positive[start:stop]] = (
                factor * self.positive_weights[start:stop]
            )
        return weights

    def residual_response(self, theta, *, terms=None):
        """Return the science-wavelength response after AO correction."""
        if terms is None:
            _, response, correction = self.direction_terms(theta)
        else:
            _, response, correction = terms
            response = response.copy()
        response[:2] -= self.lo
        response[2:] -= correction
        response *= self.scale
        return response

    def spectrum(self, theta, *, terms=None):
        if self.instantaneous or self.period is None:
            raise ValueError("A temporal spectrum requires a temporal grid")
        response = self.residual_response(theta, terms=terms)
        spectrum = np.zeros((self.bin_count, self.nmodes, self.nmodes), complex)
        selected = response[:, self.zero]
        spectrum[0] = ((selected * self.weights[self.zero]) @ selected.conj().T).real
        selected = response[:, self.positive].T
        # Each temporal bin is a weighted Gram matrix. Contract its Fourier
        # samples directly instead of materializing sample-by-mode-by-mode
        # products before reducing them into the same bins.
        for bin_index, start, stop in zip(
            self.bin_values, self.starts, self.ends, strict=True
        ):
            values = selected[start:stop]
            spectrum[bin_index] = (
                values.T * self.positive_weights[start:stop]
            ) @ values.conj()
        return spectrum
