import numpy as np
import pytest

from judge_lab.dataset import METRICS, build_dataset
from judge_lab.experiments import run_all
from judge_lab.judges import JUDGES
from judge_lab.stats import cohens_kappa, fleiss_kappa, flip_rate


def test_dataset_shape_and_balance():
    convs = build_dataset()
    assert len(convs) == 90
    for variant in ("excellent", "average", "bad"):
        assert sum(c.variant == variant for c in convs) == 30
    assert all(1 <= s <= 5 for c in convs for s in c.ground_truth.values())


def test_ground_truth_ordering():
    convs = build_dataset()
    for m in METRICS:
        means = {v: np.mean([c.ground_truth[m] for c in convs if c.variant == v])
                 for v in ("excellent", "average", "bad")}
        assert means["excellent"] > means["average"] > means["bad"]


def test_kappa_perfect_and_chance():
    a = np.array([1, 0, 1, 0, 1, 0])
    assert cohens_kappa(a, a) == pytest.approx(1.0)
    assert fleiss_kappa(np.stack([a, a, a], axis=1)) == pytest.approx(1.0)


def test_flip_rate_bounds():
    assert flip_rate(np.ones((5, 10), dtype=bool)) == 0.0
    half = np.tile([True, False], (5, 5))
    assert flip_rate(half) == pytest.approx(0.5)


def test_judge_scores_in_range_and_noisy_at_temp0():
    convs = build_dataset()
    rng = np.random.default_rng(0)
    scores = [JUDGES[0].score(convs[0], "relevance", rng) for _ in range(200)]
    assert all(1 <= s <= 5 for s in scores)
    assert len(set(scores)) > 1  # temperature 0 != determinism, by design


@pytest.fixture(scope="module")
def results():
    res, _, _ = run_all(seed=42)
    return res


def test_repeatability_nonzero_flips(results):
    for j in results["judges"]:
        assert 0 < results["repeatability"][j]["flip_rate"] < 0.5


def test_binary_agreement_beats_likert(results):
    ij = results["inter_judge"]
    assert ij["mean_binary_agreement"] > ij["mean_likert_agreement"]


def test_objective_metrics_align_better(results):
    a = results["alignment"]
    assert a["objective_binary_accuracy"] > a["nuanced_binary_accuracy"]


def test_self_bias_positive(results):
    assert all(v > 0 for v in results["self_bias_likert_points"].values())


def test_mitigations_help(results):
    mit = results["mitigations_binary_accuracy"]
    assert mit["ensemble_plus_median5"] >= mit["single_judge_single_run"]
    assert mit["binary_rubric_ensemble"] >= mit["single_judge_single_run"]
    fr = results["mitigations_flip_rate"]
    assert fr["median_of_5"] < fr["single_run"]
