# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

import numpy as np
import pytest

from analysis_xi import block_spectra, direct_fourier, jackknife_xi, xi_from_S


@pytest.mark.parametrize("N", [32, 64])
@pytest.mark.parametrize("length", [0.0, 0.5, 3.0, 12.0])
def test_lattice_ornstein_zernike(N, length):
    q = 2 * np.pi * np.arange(N) / N
    S = 2.7 / (1 + 4 * length**2 * np.sin((q - np.pi) / 2)**2)
    assert xi_from_S(S) == pytest.approx(length, abs=1e-12)
    C = np.fft.fft(S).real / N
    np.testing.assert_allclose(direct_fourier(C), S, atol=1e-12)


def test_constant_and_invalid_spectra():
    assert xi_from_S(np.full(32, 0.25)) == 0
    S = np.ones(32)
    S[16] = 0.5
    assert np.isnan(xi_from_S(S))
    S[15] = S[17] = 0
    assert np.isnan(xi_from_S(S))
    with pytest.raises(ValueError):
        xi_from_S(np.ones(31))


def test_adjacent_average():
    S = np.ones(32)
    S[15:18] = [1, 6, 3]
    assert xi_from_S(S) == pytest.approx(np.sqrt(2) / (2 * np.sin(np.pi / 32)))


def test_raw_blocks_and_jackknife():
    N = 8
    expected = np.ones((4, N))
    expected[:, 3:6] = [[1, 4, 2], [2, 8, 3], [3, 7, 2], [1, 5, 1]]
    bins = np.zeros((5, N + 5))
    ids = [0, 1, 3, 4]
    bins[ids, 3] = 10
    bins[ids, 4] = 100  # not the correlation measurement count
    bins[ids, 5:] = expected * N * 10
    blocks, counts, indices = block_spectra(bins, N)
    np.testing.assert_array_equal(blocks, expected)
    np.testing.assert_array_equal(counts, [10] * 4)
    np.testing.assert_array_equal(indices, ids)

    def manual(s):
        return np.sqrt(2 * s[4] / (s[3] + s[5]) - 1) / (2 * np.sin(np.pi / N))

    loo = np.array([manual(np.delete(expected, i, axis=0).mean(axis=0)) for i in range(4)])
    xi, error, actual_loo = jackknife_xi(blocks)
    assert xi == pytest.approx(manual(expected.mean(axis=0)))
    np.testing.assert_allclose(actual_loo, loo)
    assert error == pytest.approx(np.sqrt(3 / 4 * ((loo - loo.mean())**2).sum()))
    assert jackknife_xi(np.ones((4, N)))[:2] == (0, 0)
    with pytest.raises(ValueError):
        jackknife_xi(blocks[:1])
