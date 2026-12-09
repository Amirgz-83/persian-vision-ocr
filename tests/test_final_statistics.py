"""Synthetic, independently checkable tests of frozen statistical analysis."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from scripts import analyze_final_statistics as stats


@pytest.fixture
def observations():
    rows = []
    # Unequal reference lengths distinguish corpus rates from macro averages.
    for image_id, length, errors, background in [
        (20, 20, [8, 4, 6, 2], "noisy"),
        (10, 10, [4, 2, 3, 1], "plain"),
        (30, 30, [12, 6, 9, 3], "texture"),
    ]:
        for condition, error in zip(stats.CONDITIONS, errors):
            rows.append(dict(image_id=image_id, condition=condition,
                             background_group=background,
                             prediction_only_character_errors=error,
                             prediction_only_reference_characters=length,
                             prediction_only_word_errors=error,
                             prediction_only_reference_words=length))
    return pd.DataFrame(rows).sample(frac=1, random_state=42)


@pytest.fixture
def settings():
    return dict(random_seed=42, bootstrap_iterations=401,
                permutation_iterations=401, confidence_level=.95,
                significance_level=.05)


def test_corpus_rate_is_weighted():
    assert stats.corpus_rate(np.array([1, 9]), np.array([2, 18])) == 50
    assert stats.corpus_rate(np.array([1, 0]), np.array([2, 18])) == 5


def test_corpus_rate_can_exceed_100():
    assert stats.corpus_rate(np.array([12]), np.array([10])) == 120


@pytest.mark.parametrize("metric", ["cer", "wer"])
def test_prepare_arrays_aligns_pairs(observations, metric):
    arrays, lengths, backgrounds = stats.prepare_arrays(observations, metric)
    np.testing.assert_array_equal(lengths, [10, 20, 30])
    np.testing.assert_array_equal(arrays, [[4, 2, 3, 1], [8, 4, 6, 2], [12, 6, 9, 3]])
    np.testing.assert_array_equal(backgrounds, ["plain", "noisy", "texture"])


@pytest.mark.parametrize("column,value,message", [
    ("prediction_only_reference_characters", 0, "Invalid reference lengths"),
    ("prediction_only_character_errors", -1, "Negative error counts"),
])
def test_prepare_arrays_rejects_invalid_counts(observations, column, value, message):
    observations[column] = value
    with pytest.raises(RuntimeError, match=message):
        stats.prepare_arrays(observations, "cer")


def test_bootstrap_singleton_strata_exact(observations):
    arrays, lengths, groups = stats.prepare_arrays(observations, "cer")
    samples = stats.stratified_bootstrap(arrays, lengths, groups, 401, 42)
    np.testing.assert_allclose(samples, np.tile([40, 20, 30, 10], (401, 1)))


def test_bootstrap_preserves_pairing_and_stratum_sizes():
    # One two-image stratum and one singleton. The second condition is
    # exactly twice the first, and all reference lengths equal one.
    arrays = np.array([[1, 2], [3, 6], [10, 20]])
    lengths = np.ones(3, dtype=int)
    groups = np.array(["a", "a", "b"])
    samples = stats.stratified_bootstrap(arrays, lengths, groups, 401, 42)
    np.testing.assert_allclose(samples[:, 1], 2 * samples[:, 0])
    allowed = 100 * np.array([12, 14, 16]) / 3
    assert np.isclose(samples[:, 0, None], allowed).any(axis=1).all()
    assert len(np.unique(samples[:, 0])) == 3
    np.testing.assert_array_equal(samples, stats.stratified_bootstrap(arrays, lengths, groups, 401, 42))


def test_permutation_identical_predictions():
    x = np.array([1, 2, 3])
    assert stats.paired_permutation(x, x, np.array([10, 20, 30]), 401, 42) == 1


def test_permutation_matches_independent_seeded_count():
    current = np.array([0, 1, 2])
    baseline = np.array([2, 3, 4])
    # All three differences are -2. Only all-equal signs are extreme.
    # Reproduce the documented RNG batch boundaries, count sign patterns directly.
    rng = np.random.default_rng(42)
    extreme = 0
    for batch in (200, 200, 1):
        bits = rng.integers(0, 2, size=(batch, 3), dtype=np.int8)
        extreme += sum(len(set(row)) == 1 for row in bits)
    actual = stats.paired_permutation(current, baseline, np.array([10, 20, 30]), 401, 42)
    assert actual == pytest.approx((extreme + 1) / 402)
    assert actual == stats.paired_permutation(baseline, current, np.array([10, 20, 30]), 401, 42)


@pytest.mark.parametrize("raw,expected", [
    ([.04, .01, .03], [.06, .03, .06]),
    ([.8, .9, .7], [1, 1, 1]),
    ([.01, .01, .01], [.03, .03, .03]),
    ([.02], [.02]),
])
def test_holm_adjust(raw, expected):
    np.testing.assert_allclose(stats.holm_adjust(raw), expected)


def test_confidence_interval_known_quantiles():
    assert stats.confidence_interval(np.arange(101), .95) == pytest.approx((2.5, 97.5))


@pytest.mark.parametrize("metric", ["cer", "wer"])
def test_analyze_metric_known_effects(observations, settings, metric):
    rates, comparisons, interaction = stats.analyze_metric(observations, metric, settings)
    np.testing.assert_allclose(rates.rate_percent, [40, 20, 30, 10])
    np.testing.assert_allclose(comparisons.delta_pp, [-20, -10, -30, -10])
    np.testing.assert_allclose(comparisons.relative_reduction_percent, [50, 25, 75, 50])
    np.testing.assert_array_equal(comparisons.improved, [3, 3, 3, 3])
    assert interaction["interaction_pp"] == pytest.approx(0)
    assert interaction["ci_lower_pp"] == pytest.approx(0)
    assert interaction["ci_upper_pp"] == pytest.approx(0)
    assert comparisons.holm_adjusted_p.notna().sum() == (3 if metric == "cer" else 0)


def test_background_contrasts_known_effects(observations, settings):
    groups, contrasts = stats.analyze_backgrounds(observations, settings)
    np.testing.assert_allclose(groups.image_effect_pp, [-20, -20, -20])
    np.testing.assert_allclose(contrasts.effect_difference_pp, [0, 0, 0])


def test_load_results_integrity(tmp_path, monkeypatch, observations):
    source = tmp_path / "results.csv"
    report = tmp_path / "report.json"
    observations.to_csv(source, index=False)
    report.write_text(json.dumps(dict(status="completed", dataset_partition="test", parameter_tuning=False,
        output_sha256={source.name: hashlib.sha256(source.read_bytes()).hexdigest()})), encoding="utf-8")
    monkeypatch.setattr(stats, "SOURCE_DIR", tmp_path)
    monkeypatch.setattr(stats, "SOURCE_PATH", source)
    monkeypatch.setattr(stats, "REPORT_PATH", report)
    protocol = dict(expected_test_images=3, expected_background_distribution={"plain": 1, "noisy": 1, "texture": 1})
    result, _ = stats.load_results(protocol)
    assert len(result) == 12
    source.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(RuntimeError, match="Output checksum mismatch"):
        stats.load_results(protocol)
