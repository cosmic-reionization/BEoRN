"""Unit tests for beorn.painting.helpers."""
import numpy as np
import pytest

from beorn.painting.helpers import (
    precompute_fft,
    fft_convolve_periodic,
    profile_to_3Dkernel,
    stacked_lyal_kernel,
    stacked_T_kernel,
)


# ── precompute_fft ────────────────────────────────────────────────────────────

def test_precompute_fft_output_shape():
    arr = np.ones((8, 8, 8))
    fa = precompute_fft(arr)
    # rfftn: last dim is N//2 + 1
    assert fa.shape == (8, 8, 5)


def test_precompute_fft_output_is_complex():
    arr = np.ones((4, 4, 4))
    fa = precompute_fft(arr)
    assert np.iscomplexobj(fa)


def test_precompute_fft_unknown_backend_raises():
    arr = np.ones((4, 4, 4))
    with pytest.raises(ValueError, match="Unknown backend"):
        precompute_fft(arr, backend='invalid')


# ── fft_convolve_periodic ─────────────────────────────────────────────────────

def test_fft_convolve_delta_kernel_returns_input():
    """Convolution with a centered delta kernel is an identity."""
    N = 16
    rng = np.random.default_rng(42)
    signal = rng.random((N, N, N))
    fa = precompute_fft(signal)

    delta = np.zeros((N, N, N))
    delta[N // 2, N // 2, N // 2] = 1.0

    result = fft_convolve_periodic(fa, delta, signal.shape)
    np.testing.assert_allclose(result, signal, atol=1e-7)


def test_fft_convolve_output_shape():
    N = 8
    signal = np.ones((N, N, N))
    kernel = np.zeros((N, N, N))
    kernel[N // 2, N // 2, N // 2] = 1.0
    fa = precompute_fft(signal)
    result = fft_convolve_periodic(fa, kernel, signal.shape)
    assert result.shape == (N, N, N)


def test_fft_convolve_unknown_backend_raises():
    fa = np.ones((4, 4, 3), dtype=complex)
    kernel = np.ones((4, 4, 4))
    with pytest.raises(ValueError, match="Unknown backend"):
        fft_convolve_periodic(fa, kernel, (4, 4, 4), backend='bad')


def test_fft_convolve_constant_signal_times_normalized_kernel():
    """Convolving a constant field with a kernel that sums to 1 gives the same constant."""
    N = 8
    signal = np.full((N, N, N), 3.0)
    fa = precompute_fft(signal)

    kernel = np.zeros((N, N, N))
    kernel[N // 2, N // 2, N // 2] = 1.0

    result = fft_convolve_periodic(fa, kernel, signal.shape)
    np.testing.assert_allclose(result, signal, atol=1e-6)


# ── profile_to_3Dkernel ───────────────────────────────────────────────────────

def test_profile_to_3d_kernel_shape():
    kern = profile_to_3Dkernel(lambda r: np.ones_like(r), nGrid=8, LB=10.0)
    assert kern.shape == (8, 8, 8)


def test_profile_to_3d_kernel_all_finite():
    kern = profile_to_3Dkernel(lambda r: np.exp(-r), nGrid=8, LB=5.0)
    assert np.all(np.isfinite(kern))


@pytest.mark.parametrize("N", [16, 15])
def test_profile_to_3d_kernel_centred_on_middle_cell(N):
    # r = 0 sits exactly on index N // 2 (the element ifftshift moves to 0), for even and odd N
    kern = profile_to_3Dkernel(lambda r: np.exp(-r), nGrid=N, LB=4.0)
    c = N // 2
    assert kern[c, c, c] == pytest.approx(1.0)
    assert np.unravel_index(np.argmax(kern), kern.shape) == (c, c, c)
    for k in range(1, N - c):
        assert kern[c + k, c, c] == pytest.approx(kern[c - k, c, c], rel=1e-12)
    # grid spacing is LB / N (cell centres), not LB / (N - 1)
    assert kern[c + 1, c, c] == pytest.approx(np.exp(-4.0 / N), rel=1e-12)
    # after ifftshift the kernel is periodic-symmetric about index 0
    shifted = np.fft.ifftshift(kern)
    assert np.allclose(shifted, np.roll(shifted[::-1, ::-1, ::-1], 1, axis=(0, 1, 2)))


def test_convolution_does_not_shift_a_point_source():
    # a halo convolved with a centred kernel peaks on its own cell, with no half-cell offset
    N = 16
    halo = np.zeros((N, N, N)); halo[3, 7, 11] = 1.0
    kern = profile_to_3Dkernel(lambda r: np.exp(-r), nGrid=N, LB=8.0)
    out = fft_convolve_periodic(precompute_fft(halo), kern, halo.shape)
    assert np.unravel_index(np.argmax(out), out.shape) == (3, 7, 11)
    assert out[2, 7, 11] == pytest.approx(out[4, 7, 11], rel=1e-10)


def test_profile_to_3d_kernel_nonfinite_raises():
    def bad_profile(r):
        out = np.ones_like(r)
        out.flat[0] = np.nan
        return out

    with pytest.raises(AssertionError):
        profile_to_3Dkernel(bad_profile, nGrid=4, LB=1.0)


# ── stacked_lyal_kernel ───────────────────────────────────────────────────────

@pytest.fixture
def lyal_profile_data():
    rr = np.linspace(0, 10, 100)
    lyal = np.where(rr < 5.0, np.exp(-rr), 0.0)
    return rr, lyal


def test_stacked_lyal_kernel_shape(lyal_profile_data):
    rr, lyal = lyal_profile_data
    kern = stacked_lyal_kernel(rr, lyal, LBox=100.0, nGrid=8, nGrid_min=8)
    assert kern.shape == (8, 8, 8)


def test_stacked_lyal_kernel_finite(lyal_profile_data):
    rr, lyal = lyal_profile_data
    kern = stacked_lyal_kernel(rr, lyal, LBox=100.0, nGrid=8, nGrid_min=8)
    assert np.all(np.isfinite(kern))


def test_stacked_lyal_kernel_nonnegative(lyal_profile_data):
    rr, lyal = lyal_profile_data
    kern = stacked_lyal_kernel(rr, lyal, LBox=100.0, nGrid=8, nGrid_min=8)
    assert np.all(kern >= -1e-10)


# ── stacked_T_kernel ──────────────────────────────────────────────────────────

@pytest.fixture
def T_profile_data():
    rr = np.linspace(0, 10, 100)
    T_arr = np.where(rr < 5.0, np.exp(-rr), 0.0)
    return rr, T_arr


def test_stacked_t_kernel_shape(T_profile_data):
    rr, T_arr = T_profile_data
    kern = stacked_T_kernel(rr, T_arr, LBox=100.0, nGrid=8, nGrid_min=8)
    assert kern.shape == (8, 8, 8)


def test_stacked_t_kernel_finite(T_profile_data):
    rr, T_arr = T_profile_data
    kern = stacked_T_kernel(rr, T_arr, LBox=100.0, nGrid=8, nGrid_min=8)
    assert np.all(np.isfinite(kern))


def test_stacked_t_kernel_always_nonzero_profile():
    # If T never reaches zero, ind_T_0 = -1, rr_T_max = rr[-1]
    rr = np.linspace(0.1, 10, 100)
    T_arr = np.exp(-rr)  # never exactly zero
    kern = stacked_T_kernel(rr, T_arr, LBox=100.0, nGrid=8, nGrid_min=8)
    assert kern.shape == (8, 8, 8)
    assert np.all(np.isfinite(kern))


# --- source cell of extended (Lyman-alpha, temperature) kernels -------------------------------------

def _extended_profile(r_max=10.0):
    """A 1/r^2 profile defined from r = 1e-5, dropping to zero beyond r_max (like the Lyman-alpha one)."""
    rr = np.logspace(-5, 2, 1000)
    return rr, np.where(rr < r_max, 1 / rr ** 2, 0.0)


def test_source_cell_radius_matches_cell_average_of_inverse_square():
    from beorn.painting.helpers import SOURCE_CELL_RADIUS
    a = (3 / (4 * np.pi)) ** (1 / 3)  # radius of a sphere with the volume of one cell, in cells
    assert 1 / SOURCE_CELL_RADIUS ** 2 == pytest.approx(3 / a ** 2)


def test_profile_to_3d_kernel_default_evaluates_source_cell_at_r0():
    k = profile_to_3Dkernel(lambda r: (r < 0.1).astype(float), 16, 16.0)
    assert k[8, 8, 8] == 1.0 and k.sum() == 1.0


def test_profile_to_3d_kernel_r_centre_sets_only_the_source_cell():
    from scipy.interpolate import interp1d
    rr, prof = _extended_profile()
    f = interp1d(rr, prof, bounds_error=False, fill_value=0)
    k0 = profile_to_3Dkernel(f, 16, 16.0)
    k1 = profile_to_3Dkernel(f, 16, 16.0, r_centre=0.5)
    assert k0[8, 8, 8] == 0.0  # the hole that r_centre removes
    assert k1[8, 8, 8] == pytest.approx(1 / 0.5 ** 2, rel=1e-3)  # linear interp on the log grid
    k1[8, 8, 8] = k0[8, 8, 8]
    np.testing.assert_array_equal(k0, k1)


@pytest.mark.parametrize("nGrid", [16, 15])
def test_stacked_lyal_kernel_has_no_hole_at_source(nGrid):
    from beorn.painting.helpers import SOURCE_CELL_RADIUS, stacked_lyal_kernel
    rr, prof = _extended_profile()
    L = 16.0
    k = stacked_lyal_kernel(rr, prof, L, nGrid, nGrid_min=16)
    c = nGrid // 2
    assert np.all(np.isfinite(k))
    assert k[c, c, c] == k.max()
    dx = L / nGrid
    assert k[c, c, c] >= 1 / (SOURCE_CELL_RADIUS * dx) ** 2


def test_stacked_T_kernel_has_no_hole_at_source():
    from beorn.painting.helpers import stacked_T_kernel
    rr = np.logspace(-2, 2, 500)
    T = np.where(rr < 10, 1e3 / (1 + rr), 0.0)
    k = stacked_T_kernel(rr, T, 16.0, 16, nGrid_min=16)
    assert np.all(np.isfinite(k)) and k[8, 8, 8] == k.max() > 0
