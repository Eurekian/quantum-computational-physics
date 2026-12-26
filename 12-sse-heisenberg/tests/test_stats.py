# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Focused tests for pooled specific heat and its block jackknife."""
import numpy as np
import pytest

import stats


def test_merge_pools_moments_and_jackknifes_blocks():
    # Deliberately different block means: averaging within-block cv loses
    # the between-block variance. Replicas also have different block counts.
    blocks = [[0, 1, 2], [2, 3, 5], [4, 5, 6], [1, 2, 4]]
    N, beta, nb = 4, 2.0, 4
    raw = np.zeros((5, 5 + N))
    for row, block in zip(raw, blocks):
        row[0] = sum(block)
        row[1] = sum(x*x for x in block)
        row[4] = len(block)
    per = [stats.bin_means(raw[:1], N, beta, nb),
           stats.bin_means(raw[1:], N, beta, nb)]
    result = stats.merge(per, N=N)

    def cv(samples):
        return (np.var(samples) - np.mean(samples)) / N

    full = cv(np.concatenate(blocks))
    deleted = [cv(np.concatenate(blocks[:i] + blocks[i+1:]))
               for i in range(len(blocks))]
    expected_err = np.std(deleted, ddof=0) * np.sqrt(len(blocks) - 1)
    assert result['cv'] == pytest.approx(full)
    assert result['cv_err'] == pytest.approx(expected_err)
    assert result['cv_nbin'] == 4
    assert full != pytest.approx(np.mean([cv(b) for b in blocks]))
    for key in ('E', 'n', 'n2'):
        values = np.concatenate([r[key] for r in per])
        assert result[key] == pytest.approx(values.mean())
        assert result[key + '_err'] == pytest.approx(values.std(ddof=1)/2)
        assert result[key + '_nbin'] == 4
    # Legacy per-bin estimates remain available for analysis mutants.
    assert per[0]['cv'][0] == pytest.approx(cv(blocks[0]))
    mutant = stats.bin_means(raw[:1], N, beta, nb, mutant='cv_no_minus_n')
    assert mutant['cv'][0] == pytest.approx(np.var(blocks[0])/N)


def test_pooled_cv_rejects_unequal_blocks():
    with pytest.raises(ValueError, match='equal positive block counts'):
        stats.pooled_cv([1, 2], [2, 5], [3, 4], 4)


def test_pooled_cv_single_and_empty_block():
    value, err = stats.pooled_cv([2], [7], [3], 4)
    assert value == pytest.approx(0.25)
    assert np.isnan(err)
    assert all(np.isnan(stats.pooled_cv([], [], [], 4)))
