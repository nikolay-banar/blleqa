from generation.cli.evaluate_correctness import (
    _compute_deepeval_metrics,
    run_correctness_evaluation,
)


def test_answer_without_text_counts_as_wrong_without_judging():
    # Both answers with text are already scored, so the judge is never called.
    cached = {"deepeval": {"scores": {"1": 5.0, "2": 4.0}, "failed_eval_ids": []}}
    expected_refusal = {"1": False, "2": False, "3": False}
    refusals = {"1": False, "2": False, "3": False}

    evaluation = run_correctness_evaluation(
        query_by_qid={"1": "q", "2": "q", "3": "q"},
        ref_by_qid={"1": "r", "2": "r", "3": "r"},
        prediction_text_by_qid={"1": "answer", "2": "answer", "3": " "},
        judge_model="unused",
        cached_payload=cached,
        expected_refusal_by_qid=expected_refusal,
        refusals_by_qid=refusals,
    )
    result = evaluation["deepeval_result"]
    assert result["scores"] == {"1": 5.0, "2": 4.0, "3": 1.0}
    assert evaluation["deepeval_row_count"] == 3

    metrics = _compute_deepeval_metrics(
        deepeval_result=result,
        row_ids=evaluation["deepeval_row_ids"],
        total_rows=evaluation["deepeval_row_count"],
        expected_refusal_by_qid=expected_refusal,
        refusals_by_qid=refusals,
    )
    assert metrics["deepeval_binary_accuracy_corrected"] == 2 / 3
    assert metrics["deepeval_corrected_outcome"]["counts"]["non_correct"] == 1
    assert metrics["deepeval_coverage"] == 1.0
