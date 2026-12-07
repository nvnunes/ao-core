"""Evaluate the centroid-error Fourier product in one Metal kernel."""

from functools import lru_cache

import numpy as np

from ._fourier_centroid_error import _noise_otf_frequency

_SHADER = r"""
#include <metal_stdlib>
using namespace metal;

float4 cubic_weights(float x) {
    float x2 = x * x;
    float x3 = x2 * x;
    float left = 1.0f - x;
    return float4(left * left * left,
                  3.0f * x3 - 6.0f * x2 + 4.0f,
                  -3.0f * x3 + 3.0f * x2 + 3.0f * x + 1.0f,
                  x3) / 6.0f;
}

kernel void noise_otf(device const float2* tables,
                      device const int2* layout,
                      device const float4* responses,
                      device const float* frequency,
                      device float2* output,
                      constant uint& side,
                      constant uint& stars,
                      constant uint& lags,
                      uint index [[thread_position_in_grid]]) {
    if (index >= side * side) return;
    float fx = frequency[index % side];
    float fy = frequency[index / side];
    float2 result(1.0f, 0.0f);
    for (uint star = 0; star < stars; ++star) {
        int offset = layout[star].x;
        int width = layout[star].y;
        int centre = width / 2;
        for (uint lag = 0; lag < lags; ++lag) {
            float4 response = responses[star * lags + lag];
            float2 query = fx * response.xy + fy * response.zw;
            float2 base = floor(query);
            float4 wx = cubic_weights(query.x - base.x);
            float4 wy = cubic_weights(query.y - base.y);
            // The table covers the usable band plus the cubic stencil.
            // Limit the index in case the float32 query rounds past that margin.
            int2 cell = clamp(int2(base) + centre, 1, width - 3);
            float2 value(0.0f);
            for (int j = 0; j < 4; ++j) {
                float2 row(0.0f);
                int first = offset + (cell.y + j - 1) * width + cell.x - 1;
                for (int i = 0; i < 4; ++i) {
                    row += wx[i] * tables[first + i];
                }
                value += wy[j] * row;
            }
            result = float2(result.x * value.x - result.y * value.y,
                            result.x * value.y + result.y * value.x);
        }
    }
    output[index] = result;
}
"""


@lru_cache(maxsize=1)
def _noise_otf_kernel():
    import torch

    compile_shader = getattr(torch.mps, "compile_shader", None)
    if callable(compile_shader):
        return compile_shader(_SHADER).noise_otf
    return None


def fourier_noise_otf_mps(distribution, *, side, pixel_scale):
    """Multiply the guide-star and lag factors for each science frequency."""
    import torch

    shader = _noise_otf_kernel()
    if shader is None:
        return distribution.noise_otf(side=side, pixel_scale=pixel_scale)

    frequency = _noise_otf_frequency(side, pixel_scale)
    minimum, maximum = frequency.min(), frequency.max()
    extent = max(-minimum, maximum)
    if extent == 0:
        return distribution.noise_otf(side=side, pixel_scale=pixel_scale)
    corners = np.array([[minimum, minimum], [minimum, maximum],
                        [maximum, minimum], [maximum, maximum]])
    bands = np.array([table.frequency_band.value for table in distribution.tables])
    if np.any(np.max(np.abs(corners @ distribution.responses), axis=(1, 2, 3)) > bands):
        raise ValueError("Centroid-error frequency query exceeds the table band.")

    coefficients = []
    layout = []
    offset = 0
    for table in distribution.tables:
        coefficients.append(table.coefficients.ravel())
        layout.append((offset, len(table.coefficients)))
        offset += table.coefficients.size

    # Send the frequencies and responses in units of the FFT extent and the
    # table spacing, respectively, so the shader works in spline-grid coordinates.
    spacings = np.array([table.frequency_spacing.value for table in distribution.tables])
    responses = (distribution.responses * extent / spacings[:, None, None, None]).astype(np.float32)
    tables = np.concatenate(coefficients, dtype=np.complex64).view(np.float32)
    arrays = (
        tables, np.array(layout, dtype=np.int32), responses, (frequency / extent).astype(np.float32),
    )
    device_arrays = [torch.as_tensor(array, device="mps") for array in arrays]
    output = torch.empty((side, side, 2), device="mps", dtype=torch.float32)
    shader(
        *device_arrays, output, side, *responses.shape[:2],
        threads=side * side, group_size=min(shader.max_threads_per_threadgroup, 128),
    )
    return output.cpu().numpy().view(np.complex64).reshape(side, side).astype(np.complex128)
