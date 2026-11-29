import pytest

from loopbench.data.holdout import grade_chartqa_relaxed
from loopbench.data.mathvista import grade_mathvista_numeric
from loopbench.grading import extract_number, grade
from loopbench.metrics import (
    cluster_bootstrap_accuracy_ci,
    evaluate_synth320_extension_rule,
    exact_mcnemar_pvalue,
    paired_cluster_bootstrap_diff_ci,
)


def test_grading_outcomes_and_numeric_formats():
    assert grade("42", 42.0)["outcome"] == "correct"
    assert grade("41", 42.0)["outcome"] == "wrong_answer"
    assert grade("I am not sure", 42.0)["outcome"] == "parse_failure"
    assert grade("42", 42.0, finish_reason="length")["outcome"] == "truncated"
    assert grade("42", 42.0, finish_reason="error")["outcome"] == "backend_error"

    assert extract_number(r"The ratio is $\boxed{\frac{3}{4}}$.") == pytest.approx(0.75)
    assert extract_number("Answer: 3/4") == pytest.approx(0.75)
    assert extract_number("Final result: 1.5e3") == pytest.approx(1500.0)
    assert extract_number(r"Value is $2.5 \times 10^3$") == pytest.approx(2500.0)
    assert extract_number(r"Total = \boxed{12{,}500}") == pytest.approx(12500.0)
    assert extract_number("The slope is −4.") == pytest.approx(-4.0)
    assert extract_number("42. Note: double check 12 + 30.") == pytest.approx(42.0)


def test_holdout_graders_mathvista_and_chartqa():
    assert grade_mathvista_numeric(12.0, 12.0, answer_type="integer") is True
    assert grade_mathvista_numeric(12.34, 12.3, answer_type="float", precision=1) is True
    assert grade_mathvista_numeric(12.6, 12.0, answer_type="integer") is False

    assert grade_chartqa_relaxed(103.0, 100.0) is True
    assert grade_chartqa_relaxed(106.0, 100.0) is False


def test_exact_mcnemar_cluster_bootstrap_and_synth320_rule():
    assert exact_mcnemar_pvalue(0, 4) == pytest.approx(0.125)
    assert exact_mcnemar_pvalue(3, 5) == pytest.approx(0.7265625)
    assert exact_mcnemar_pvalue(7, 11) == pytest.approx(0.480682373046875)

    base_rows = [{"question_id": f"q{i}", "image_id": f"img{i//2}", "correct": (i < 6)} for i in range(10)]
    cand_rows = [{"question_id": f"q{i}", "image_id": f"img{i//2}", "correct": (i < 8)} for i in range(10)]

    ci = cluster_bootstrap_accuracy_ci(base_rows, n_boot=200, seed=7)
    assert len(ci) == 2 and 0.0 <= ci[0] <= 0.6 <= ci[1] <= 1.0

    diff = paired_cluster_bootstrap_diff_ci(base_rows, cand_rows, n_boot=200, seed=7)
    assert diff["diff_accuracy"] == pytest.approx(0.2)
    assert diff["mcnemar_b_base_only"] == 0 and diff["mcnemar_c_cand_only"] == 2
    assert diff["mcnemar_exact_p"] == pytest.approx(0.5)

    rule = evaluate_synth320_extension_rule(
        {
            "loop3_minus_loop1": {"diff_accuracy": 0.02, "diff_cluster_bootstrap_95ci": [-0.01, 0.05]},
            "loop5_minus_loop1": {"diff_accuracy": 0.01, "diff_cluster_bootstrap_95ci": [-0.02, 0.04]},
        }
    )
    assert rule["trigger_synth320"] is False
