import json
from pathlib import Path
from dataclasses import asdict

from opspilot.rag.answer_artifact import load_generated_answers
from opspilot.rag.evaluation_pipeline import evaluate_rag_answers


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT / "data/evaluation/rag/rag_evaluation.json"
)

GENERATED_ANSWERS_PATH = (
    PROJECT_ROOT / "data/evaluation/rag/generated_answers.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data/evaluation/rag/answer_evaluation_results.json"
)


def build_report(report, evaluation_questions, generated_inputs):
    result = asdict(report)

    # Add calculated aggregate metrics.
    result["citation_metrics"]["citation_validity"] = (
        report.citation_metrics.citation_validity
    )

    result["abstention_metrics"]["accuracy"] = (
        report.abstention_metrics.accuracy
    )

    # Include all completeness metrics.
    result["completeness_metrics"]["fact_coverage"] = (
        report.completeness_metrics.fact_coverage
    )

    # Index original data by question ID.
    questions_by_id = {
        question["id"]: question
        for question in evaluation_questions
    }

    answers_by_id = {
        item.question_id: item.generated_answer.answer
        for item in generated_inputs
    }

    # Enrich per-question results for failure analysis.
    for question_result in result["question_results"]:
        question_id = question_result["question_id"]
        question = questions_by_id[question_id]

        question_result["question"] = question["question"]
        question_result["expected_answer"] = question.get(
            "expected_answer"
        )
        question_result["generated_answer"] = answers_by_id[question_id]

        question_result["citation_evaluation"]["citation_validity"] = (
            len(question_result["citation_evaluation"]["valid_citations"])
            / len(question_result["citation_evaluation"]["citations"])
            if question_result["citation_evaluation"]["citations"]
            else 0.0
        )

        if question_result["completeness"] is not None:
            question_result["completeness"]["is_complete"] = (
                not question_result["completeness"]["missing_facts"]
            )

    return result


def main():
    with DATASET_PATH.open(encoding="utf-8") as file:
        evaluation_questions = json.load(file)

    generated_inputs = load_generated_answers(
        GENERATED_ANSWERS_PATH
    )

    report = evaluate_rag_answers(
        evaluation_questions=evaluation_questions,
        generated_inputs=generated_inputs,
    )

    output = build_report(
        report,
        evaluation_questions,
        generated_inputs,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)

    print("\nRAG Answer Evaluation")
    print("---------------------")
    print(f"Total questions: {report.total_questions}")
    print(f"Generated answers: {report.generated_answers}")

    print("\nCitation Metrics")
    print(f"Total citations: {report.citation_metrics.total_citations}")
    print(f"Valid citations: {report.citation_metrics.valid_citations}")
    print(f"Invalid citations: {report.citation_metrics.invalid_citations}")
    print(
        f"Questions without citations: "
        f"{report.citation_metrics.questions_without_citations}"
    )
    print(f"Citation validity: {report.citation_metrics.citation_validity:.2%}")

    print("\nAbstention Metrics")
    print(f"True abstentions: {report.abstention_metrics.true_abstentions}")
    print(f"False abstentions: {report.abstention_metrics.false_abstentions}")
    print(f"Missed abstentions: {report.abstention_metrics.missed_abstentions}")
    print(f"Correct answers: {report.abstention_metrics.correct_answers}")
    print(f"Abstention accuracy: {report.abstention_metrics.accuracy:.2%}")

    print("\nCompleteness Metrics")
    print(f"Required facts: {report.completeness_metrics.total_required_facts}")
    print(f"Matched facts: {report.completeness_metrics.matched_facts}")
    print(f"Missing facts: {report.completeness_metrics.missing_facts}")
    print(
        f"Macro completeness: "
        f"{report.completeness_metrics.average_completeness:.2%}"
    )
    print(
        f"Overall fact coverage: "
        f"{report.completeness_metrics.fact_coverage:.2%}"
    )

    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()