from opspilot.rag.generator import GeneratedAnswer
from opspilot.rag.retriever import RetrievedChunk
from dataclasses import dataclass

from opspilot.rag.answer_evaluation import (
    AbstentionEvaluation,
    AnswerCompleteness,
    CitationEvaluation,
    evaluate_abstention,
    evaluate_answer_completeness,
    evaluate_citations,
    is_abstention,
)


@dataclass(frozen=True)
class QuestionEvaluationInput:
    """Generated answer and retrieved evidence for one question."""

    question_id: str
    generated_answer: GeneratedAnswer
    retrieved_chunks: tuple[RetrievedChunk, ...]


@dataclass(frozen=True)
class CitationMetrics:
    total_citations: int
    valid_citations: int
    invalid_citations: int
    questions_without_citations: int

    @property
    def citation_validity(self) -> float:
        if self.total_citations == 0:
            return 0.0

        return self.valid_citations / self.total_citations


@dataclass(frozen=True)
class CompletenessMetrics:
    evaluated_questions: int
    total_required_facts: int
    matched_facts: int
    missing_facts: int
    average_completeness: float
    fact_coverage: float


@dataclass(frozen=True)
class QuestionEvaluationResult:
    question_id: str
    citation_evaluation: CitationEvaluation
    expected_abstention: bool
    predicted_abstention: bool
    completeness: AnswerCompleteness | None


@dataclass(frozen=True)
class RAGEvaluationReport:
    total_questions: int
    answerable_questions: int
    unanswerable_questions: int
    generated_answers: int

    citation_metrics: CitationMetrics
    abstention_metrics: AbstentionEvaluation
    completeness_metrics: CompletenessMetrics

    question_results: tuple[QuestionEvaluationResult, ...]

def evaluate_rag_answers(
    evaluation_questions: list[dict],
    generated_inputs: list[QuestionEvaluationInput],
) -> RAGEvaluationReport:
    """Run deterministic answer evaluations and aggregate the results."""

    if not isinstance(evaluation_questions, list):
        raise ValueError("Evaluation questions must be a list.")

    if not isinstance(generated_inputs, list):
        raise ValueError("Generated inputs must be a list.")

    if not evaluation_questions:
        raise ValueError("Evaluation dataset cannot be empty.")

    # Validate dataset IDs.
    question_ids = []

    for question in evaluation_questions:
        if not isinstance(question, dict):
            raise ValueError("Each evaluation question must be a dictionary.")

        question_id = question.get("id")

        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError("Every evaluation question must have a valid ID.")

        if question_id in question_ids:
            raise ValueError(f"Duplicate evaluation question ID: {question_id}")

        if not isinstance(question.get("answerable"), bool):
            raise ValueError(
                f"Invalid answerable value for {question_id}."
            )

        required_facts = question.get("required_facts")
        fact_aliases = question.get("fact_aliases")

        if (
            not isinstance(required_facts, list)
            or any(
                not isinstance(fact, str) or not fact.strip()
                for fact in required_facts
            )
        ):
            raise ValueError(
                f"Invalid required_facts for {question_id}."
            )

        if not isinstance(fact_aliases, dict):
            raise ValueError(
                f"Invalid fact_aliases for {question_id}."
            )

        for fact, aliases in fact_aliases.items():
            if (
                not isinstance(fact, str)
                or not fact.strip()
                or not isinstance(aliases, list)
                or any(
                    not isinstance(alias, str) or not alias.strip()
                    for alias in aliases
                )
            ):
                raise ValueError(
                    f"Invalid fact_aliases for {question_id}."
                )

        if not set(fact_aliases).issubset(set(required_facts)):
            raise ValueError(
                f"Fact alias keys must match required facts for {question_id}."
            )

        if not question["answerable"] and (
            required_facts or fact_aliases
        ):
            raise ValueError(
                f"Unanswerable question {question_id} must have empty "
                "required_facts and fact_aliases."
            )

        question_ids.append(question_id)

    # Validate generated inputs and detect duplicates.
    generated_by_id = {}

    for item in generated_inputs:
        if not isinstance(item, QuestionEvaluationInput):
            raise ValueError(
                "Every generated input must be a QuestionEvaluationInput."
            )

        if item.question_id in generated_by_id:
            raise ValueError(
                f"Duplicate generated answer ID: {item.question_id}"
            )

        generated_by_id[item.question_id] = item

    # Detect unexpected and missing generated answers.
    dataset_id_set = set(question_ids)
    generated_id_set = set(generated_by_id)

    unknown_ids = generated_id_set - dataset_id_set
    missing_ids = dataset_id_set - generated_id_set

    if unknown_ids:
        raise ValueError(
            f"Unknown generated answer IDs: {sorted(unknown_ids)}"
        )

    if missing_ids:
        raise ValueError(
            f"Missing generated answers: {sorted(missing_ids)}"
        )

    generated_answers = {
        question_id: item.generated_answer
        for question_id, item in generated_by_id.items()
    }

    # Evaluate abstention across the complete dataset.
    abstention_metrics = evaluate_abstention(
        evaluation_questions=evaluation_questions,
        generated_answers=generated_answers,
    )

    question_results = []

    total_citations = 0
    valid_citations = 0
    invalid_citations = 0
    questions_without_citations = 0

    total_required_facts = 0
    matched_facts = 0
    missing_facts = 0
    completeness_scores = []

    for question in evaluation_questions:
        question_id = question["id"]
        generated_input = generated_by_id[question_id]
        generated_answer = generated_input.generated_answer

        # Citation evaluation.
        citation_result = evaluate_citations(
            answer=generated_answer,
            retrieved_chunks=list(generated_input.retrieved_chunks),
        )

        total_citations += len(citation_result.citations)
        valid_citations += len(citation_result.valid_citations)
        invalid_citations += len(citation_result.invalid_citations)

        if not citation_result.citations:
            questions_without_citations += 1

        # Abstention decision.
        predicted_abstention = is_abstention(generated_answer.answer)
        expected_abstention = not question["answerable"]

        # Completeness applies only to answerable questions.
        completeness_result = None

        if question["answerable"]:
            completeness_result = evaluate_answer_completeness(
                answer=generated_answer.answer,
                required_facts=question["required_facts"],
                fact_aliases=question["fact_aliases"],
            )

            total_required_facts += len(question["required_facts"])
            matched_facts += len(completeness_result.matched_facts)
            missing_facts += len(completeness_result.missing_facts)

            completeness_scores.append(
                completeness_result.completeness
            )

        question_results.append(
            QuestionEvaluationResult(
                question_id=question_id,
                citation_evaluation=citation_result,
                expected_abstention=expected_abstention,
                predicted_abstention=predicted_abstention,
                completeness=completeness_result,
            )
        )

    citation_metrics = CitationMetrics(
        total_citations=total_citations,
        valid_citations=valid_citations,
        invalid_citations=invalid_citations,
        questions_without_citations=questions_without_citations,
    )

    completeness_metrics = CompletenessMetrics(
        evaluated_questions=len(completeness_scores),
        total_required_facts=total_required_facts,
        matched_facts=matched_facts,
        missing_facts=missing_facts,
        average_completeness=(
            sum(completeness_scores) / len(completeness_scores)
            if completeness_scores
            else 0.0
        ),
        fact_coverage=(matched_facts / total_required_facts if total_required_facts else 0.0),
    )

    return RAGEvaluationReport(
        total_questions=len(evaluation_questions),
        answerable_questions=sum(
            question["answerable"] for question in evaluation_questions
        ),
        unanswerable_questions=sum(
            not question["answerable"] for question in evaluation_questions
        ),
        generated_answers=len(generated_inputs),
        citation_metrics=citation_metrics,
        abstention_metrics=abstention_metrics,
        completeness_metrics=completeness_metrics,
        question_results=tuple(question_results),
    )   
