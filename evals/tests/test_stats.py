import math

import pytest

from llm_evals.agreement import agreement_report, cohen_kappa, interpret_kappa, percent_agreement
from llm_evals.bias import position_consistency, self_preference, spearman, verbosity_bias
from llm_evals.compare import compare_runs, mcnemar_exact


def test_kappa_perfect_and_chance():
    a = [1, 0, 1, 1, 0, 0]
    assert cohen_kappa(a, a) == pytest.approx(1.0)
    # judge that always says 1: high raw agreement on skewed data, kappa 0
    human = [1] * 8 + [0] * 2
    lazy = [1] * 10
    assert percent_agreement(human, lazy) == 0.8
    assert cohen_kappa(human, lazy) == pytest.approx(0.0)


def test_kappa_known_value():
    # Classic textbook example: 2x2 table [[20,5],[10,15]] -> kappa = 0.4
    human = ["y"] * 25 + ["n"] * 25
    judge = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert cohen_kappa(human, judge) == pytest.approx(0.4)


def test_weighted_kappa_penalises_far_misses_more():
    human = [1, 2, 3, 4, 5]
    near = [2, 1, 4, 3, 5]
    far = [5, 4, 1, 2, 1]
    assert cohen_kappa(human, near, weights="quadratic") > cohen_kappa(human, far, weights="quadratic")


def test_agreement_report_has_ci():
    rep = agreement_report([1, 0, 1, 1, 0, 1, 0, 1], [1, 0, 1, 0, 0, 1, 1, 1], n_boot=200)
    lo, hi = rep.kappa_ci
    assert lo <= rep.kappa <= hi and rep.confusion[1][1] == 4
    assert interpret_kappa(0.7) == "substantial" and interpret_kappa(-0.1) == "worse than chance"


def test_mcnemar():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 10) == pytest.approx(2 / 1024)


def test_compare_runs():
    a = {"q1": True, "q2": True, "q3": False, "q4": False}
    b = {"q1": True, "q2": False, "q3": True, "q4": True, "extra": True}
    c = compare_runs(a, b)
    assert c.n == 4 and c.regressions == ["q2"] and c.improvements == ["q3", "q4"]
    assert c.delta == pytest.approx(0.25) and "McNemar" in c.summary()


def test_bias_helpers():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert math.isnan(spearman([1, 2], [1, 2]))
    vb = verbosity_bias([10, 20, 30, 40], [1, 2, 3, 4], human_labels=[1, 1, 0, 0])
    assert vb["overall"] == pytest.approx(1.0) and set(vb["within_label"]) == {"1", "0"}
    pc = position_consistency([{"position_consistent": True, "first": {"winner": "A"}},
                               {"position_consistent": False, "first": {"winner": "A"}}])
    assert pc["consistent_rate"] == 0.5 and pc["first_pass_picks_A_rate"] == 1.0
    sp = self_preference(["m1", "m1", "m2"], [True, True, False], [True, False, False])
    assert sp["m1"]["gap"] == pytest.approx(0.5) and sp["m2"]["gap"] == 0
