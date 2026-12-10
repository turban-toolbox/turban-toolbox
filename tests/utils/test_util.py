import pytest
import numpy as np
from turban.utils.util import (
    unwrap_base2,
    fft_grad,
    reshape_overlap_index,
    reshape_any_first,
    reshape_any_nextlast,
    reshape_any_last,
    reshape_halfoverlap_first,
    reshape_halfoverlap_last,
    agg_fast_to_slow,
    diss_chunk_wise_reshape_index,
    get_chunking_index,
    boolarr_to_sections,
    average_waveno_spectra,
)


def test_unwrap_unwrap_base2():
    q = np.array([0, 1, 2, 3, 9])
    qd = unwrap_base2(q, maxq=16)
    assert np.all(qd[1] == np.array([False, True, False, True, True]))
    assert np.all(qd[2] == np.array([False, False, True, True, False]))
    assert np.all(qd[4] == np.array([False, False, False, False, False]))
    assert np.all(qd[8] == np.array([False, False, False, False, True]))
    assert np.all(qd[16] == np.array([False, False, False, False, False]))


def test_diss_chunk_wise_reshape_index():
    ii = get_chunking_index(
        20,
        (10, 0),
        (4, 2),
    )
    assert ii.shape == (2, 4, 4)
    assert diss_chunk_wise_reshape_index(ii).shape == (2, 10)


def test_boolarr_to_sections():
    bools = np.array([True, False, False, True, True, False, True])
    result = [[0], [3, 4], [6]]
    assert boolarr_to_sections(bools) == result

    bools = np.array([True, False, False, True, True, False])
    result = [[0], [3, 4]]
    assert boolarr_to_sections(bools) == result

    bools = np.array([False, False, True, True, False, True])
    result = [[2, 3], [5]]
    assert boolarr_to_sections(bools) == result

    bools = np.array([False, False, True, True, False])
    result = [[2, 3]]
    assert boolarr_to_sections(bools) == result


def test_fft_grad():
    """Hard to test without hardcoding finicky values...
    let's make something that at least checks plausibility
    """
    x = np.arange(1000, dtype=float)
    y = fft_grad(x, 0.1)
    assert 9 < np.mean(y) < 11


def test_fft_grad_nd_matches_rowwise():
    """Each row of an N-d input is differentiated along the last axis on its own,
    i.e. exactly as if it were passed as 1-d. Rows differ and are not periodic, so
    mirroring along the wrong axis changes the result."""
    dt = 0.01
    t = np.arange(500) * dt
    x = np.stack([np.sin(2 * np.pi * 1.3 * t), t**2, np.exp(-t)])  # (3, time)
    x3 = np.stack([x, 2 * x[::-1]])  # (2, 3, time)

    for xn in (x, x3):
        y = fft_grad(xn, dt)
        assert y.shape == xn.shape
        rows = xn.reshape(-1, xn.shape[-1])
        y_rowwise = np.stack([fft_grad(row, dt) for row in rows])
        np.testing.assert_allclose(y.reshape(rows.shape), y_rowwise, atol=1e-10)


def test_fft_grad_ensure_not_nan():
    dt = 0.01
    t = np.arange(1000) * dt
    x = np.stack([np.sin(2 * np.pi * 1.3 * t), np.cos(2 * np.pi * 0.7 * t)])
    xnan = x.copy()
    xnan[0, [0, 1, 400, 401, -1]] = np.nan
    xnan_orig = xnan.copy()

    assert np.isnan(fft_grad(xnan, dt)[0]).all()  # default: NaN spreads along row
    y = fft_grad(xnan, dt, ensure_not_nan=True)
    np.testing.assert_array_equal(xnan, xnan_orig)  # input not modified
    assert not np.isnan(y).any()
    # row without NaNs unaffected, other row close to NaN-free result away from gaps
    y_ref = fft_grad(x, dt)
    np.testing.assert_allclose(y[1], y_ref[1], atol=1e-10)
    np.testing.assert_allclose(y[0, 500:900], y_ref[0, 500:900], atol=1e-2)


def test_reshape():

    for N in range(25, 50):
        x1 = np.arange(N).astype(float)
        x2 = reshape_halfoverlap_last(x1, 4)
        y1 = reshape_halfoverlap_first(x1, 12)
        y2 = reshape_any_first(x2, 5, 2)
        assert len(y1) == len(y2), f"Failed for N={N}"


def test_reshape_halfoverlap_samedim():
    """ """
    for N in range(10, 50):
        x = np.arange(N).astype(float)
        y1 = reshape_halfoverlap_last(x, 6)
        y2 = reshape_halfoverlap_first(x, 6)
        assert len(y1) == len(y2), f"Failed for N={N}"


def test_reshape_halfoverlap_first():
    x = np.ones((10, 3))
    assert reshape_halfoverlap_first(x, 4).shape == (4, 4, 3)
    assert reshape_halfoverlap_first(x, 6).shape == (2, 6, 3)
    with pytest.raises(Exception):
        reshape_halfoverlap_first(x, 5)


def test_reshape_halfoverlap_last():
    x = np.ones((3, 10))
    assert reshape_halfoverlap_last(x, 4).shape == (3, 4, 4)
    assert reshape_halfoverlap_last(x, 6).shape == (3, 2, 6)
    with pytest.raises(Exception):
        reshape_halfoverlap_last(x, 5)


def test_reshape_any_inds():
    assert np.all(
        reshape_overlap_index(4, 2, 10)
        == np.array(
            [
                [0, 1, 2, 3],
                [2, 3, 4, 5],
                [4, 5, 6, 7],
                [6, 7, 8, 9],
            ]
        )
    )
    assert np.all(
        reshape_overlap_index(6, 3, 10) == reshape_halfoverlap_last(np.arange(10.0), 6)
    )
    assert np.all(reshape_overlap_index(20, 1, 10) == np.zeros((0, 20), dtype=int))


def test_reshape_too_short():
    x = np.arange(10, dtype=float)
    w = 20
    assert reshape_halfoverlap_first(x, w).shape == (0, w)
    assert reshape_halfoverlap_last(x, w).shape == (0, w)

    assert reshape_any_first(x, w, 1).shape == (0, w)
    assert reshape_any_nextlast(np.ones((4, 10, 3)), w, 1).shape == (4, 0, w, 3)
    assert reshape_any_last(x, w, 1).shape == (0, w)


def test_reshape_any_first():
    x = np.ones((10, 3))
    assert reshape_any_first(x, 5, 1).shape == (2, 5, 3)


def test_reshape_any_nextlast():
    assert reshape_any_nextlast(np.ones((2, 10, 3)), 5, 1).shape == (2, 2, 5, 3)


def test_reshape_any_last():
    assert reshape_any_last(np.ones((3, 10)), 5, 1).shape == (3, 2, 5)
    assert reshape_any_last(np.ones((3, 4)), 3, 2).shape == (3, 2, 3)


def test_average_fast_to_slow():
    x = np.repeat(np.arange(10).astype(float)[np.newaxis, ...], 3, axis=0)
    assert x.shape == (3, 10)
    # half-overlapping intervals of length 4: 4 intervals
    # then averaged over intervals of length 3 with overlap 1: 2
    y = agg_fast_to_slow(
        x,
        section_number_or_data_len=x.shape[-1],
        chunk_length=6,
        chunk_overlap=2,
    )

    assert y.shape == (3, 2)


def test_agg_fast_to_slow():
    x = np.arange(20.0)
    xm = agg_fast_to_slow(
        x,
        section_number_or_data_len=len(x),
        chunk_length=10,
        chunk_overlap=0,
        agg_method="max",
    )
    assert np.all(xm == np.array([9.0, 19.0]))


def test_agg_fast_to_slow_grad():
    """Piecewise linear signal, one slope per section, overlapping chunks, NaNs.

    NaNs are skipped per chunk; chunks with < 2 finite samples give NaN.
    """
    slopes = np.array([2.0, -1.0, 0.5])  # per sample
    n = 16  # samples per section
    x = np.concatenate(
        [np.linspace(10.0 * i, 10.0 * i + s * (n - 1), n) for i, s in enumerate(slopes)]
    )
    section_number = np.repeat(np.arange(1, len(slopes) + 1), n)
    x[[3, 5, 18, 26]] = np.nan  # sections 1 and 2: scattered gaps
    x[2 * n : 3 * n - 1] = np.nan  # section 3: only its last sample is finite
    x2 = np.stack((x, -3 * x))  # leading dimension
    # chunks of 8 with overlap 4: 3 chunks per section, none crossing a section
    g = agg_fast_to_slow(
        x2,
        section_number_or_data_len=section_number,
        chunk_length=8,
        chunk_overlap=4,
        agg_method="grad",
    )
    assert g.shape == (2, 9)
    expected = np.repeat(slopes, 3)
    expected[6:] = np.nan  # section 3: < 2 finite samples in every chunk
    np.testing.assert_allclose(g[0], expected)
    np.testing.assert_allclose(g[1], -3 * expected)


def test_average_waveno_spectra_constant_speed():
    """With identical wavenumbers at each time, binning equals a plain time mean."""
    rng = np.random.default_rng(0)
    psi = rng.random((2, 5, 8))  # nshear time nfreq
    waveno = np.tile(np.arange(8.0), (5, 1))
    bins = np.arange(9.0) - 0.5
    psi_mean, waveno_mean = average_waveno_spectra(psi, waveno, bins=bins)
    np.testing.assert_allclose(psi_mean, psi.mean(axis=1))
    np.testing.assert_allclose(waveno_mean, np.arange(8.0))


def test_average_waveno_spectra_varying_speed():
    """Spectra that are a function of only waveno stay unchanged; NaNs ignored."""
    freq = np.arange(1.0, 33.0)
    senspeed = np.array([0.5, 0.6, 0.8, 1.0])
    waveno = freq[np.newaxis, :] / senspeed[:, np.newaxis]
    psi = np.full((3, *waveno.shape), 2.0)
    psi[0, 0, 0] = np.nan
    psi_mean, waveno_mean = average_waveno_spectra(psi, waveno)
    assert psi_mean.shape == (3, len(freq))  # default: as many bins as nfreq
    assert waveno_mean.shape == (len(freq),)
    finite = np.isfinite(psi_mean)
    assert finite.sum() > 0.8 * psi_mean.size
    np.testing.assert_allclose(psi_mean[finite], 2.0)


def test_average_waveno_spectra_bad_bins():
    with pytest.raises(ValueError):
        average_waveno_spectra(
            np.ones((2, 3)), np.ones((2, 3)), bins=np.array([1.0, 0.0])
        )
