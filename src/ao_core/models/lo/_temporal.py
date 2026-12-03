"""Evaluate the solved LO response on the higher-order atmospheric nodes."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from ..control import scalar_integrator_transfer
from ..pupil import ARCSEC
from ._covariance import _COMA_GRID_WIDTH


class _LoResponse:
    """Axis-resolved noiseless angular responses on one HO grid, in mas."""

    def __init__(self, state, kx, ky):
        self.state = state
        self._commands = {}
        coma = state.coma
        self.nodes = np.column_stack((np.ravel(kx), np.ravel(ky)))
        self.index = np.rint(
            np.column_stack((coma.kx, coma.ky)) * _COMA_GRID_WIDTH
        ).astype(int)
        self.edge = edge = abs(self.index).max() + 2
        self.axis = np.arange(-edge, edge + 1) / _COMA_GRID_WIDTH
        self.tilt, self.coma = np.split(
            self._interpolate(np.vstack((coma.tilt, coma.coma))), [2]
        )

    def _interpolate(self, values):
        x, y = self.index.T
        edge = self.edge
        spectrum = np.zeros((len(self.axis), len(self.axis), len(values)), complex)
        spectrum[edge - x, edge - y] = values.T.conj()
        spectrum[edge + x, edge + y] = values.T
        interpolator = RegularGridInterpolator(
            (self.axis, self.axis), spectrum, bounds_error=False, fill_value=0
        )
        return interpolator(self.nodes).T

    def layer(self, index, frequency, position):
        if index not in self._commands:
            self._commands[index] = self._command(index, frequency)
        footprint, command = self._commands[index]
        return self.tilt * np.exp(footprint * (position @ self.nodes.T)) - command

    def _command(self, index, frequency):
        state = self.state
        control = state.control
        controller = control.controller
        feedback = control.scalar_feedback
        layer = state.coma.layers[index]
        footprint = ARCSEC * layer.height * 2j * np.pi
        ngs_phase = np.exp(footprint * (state.stars @ self.nodes.T))
        residual_coma = ngs_phase[:, None] * self.coma - self._interpolate(
            layer.correction
        )
        sensed = (
            control.sensing_gains.value[:, None, None] * ngs_phase[:, None] * self.tilt
        )
        orders = state.coma_responses.shape[1]
        residual_coma = residual_coma[:, : 2 * orders].reshape(
            len(state.stars), orders, 2, len(frequency)
        )
        sensed += np.einsum("go,goxk->gxk", state.coma_responses, residual_coma)
        reconstructed = control.reconstructor.value @ sensed.reshape(-1, len(frequency))
        z = np.exp(-2j * np.pi * frequency / controller.frame_rate.value)
        transfer = scalar_integrator_transfer(
            z[None], feedback.strengths[:, None], controller.gain, controller.delay
        )
        command = np.einsum(
            "kf,kij,jf->if", transfer, feedback.projectors, reconstructed, optimize=True
        )
        return footprint, command
