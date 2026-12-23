
import re
from dataclasses import dataclass

import unicodedata
from opspilot.rag.generator import GeneratedAnswer
from opspilot.rag.retriever import RetrievedChunk


@dataclass(frozen=True)
class Citation:
    document_id: str
    page_number: int


@dataclass(frozen=True)
class CitationEvaluation:
    citations: tuple[Citation, ...]
    valid_citations: tuple[Citation, ...]
    invalid_citations: tuple[Citation, ...]

    @property
    def citation_validity(self) -> float:
        if not self.citations:
            return 0.0

        return len(self.valid_citations) / len(self.citations)


def extract_citations(answer: str) -> tuple[Citation, ...]:
    """Extract citations formatted as [DOCUMENT-ID, page number]."""

    if not isinstance(answer, str):
        raise ValueError("Answer must be a string.")

    answer = unicodedata.normalize("NFKC", answer)
    answer = answer.translate(str.maketrans({"‑": "-", "‐": "-", "‒": "-", "–": "-", "—": "-", "−": "-"}))
    pattern = r"[\[【]([A-Z0-9]+(?:-[A-Z0-9]+)*),\s*(?:page\s+|p\.\s*)(\d+)[\]】]"

    citations = []

    for document_id, page_number in re.findall(
        pattern,
        answer,
        flags=re.IGNORECASE,
    ):
        citations.append(
            Citation(
                document_id=document_id,
                page_number=int(page_number),
            )
        )

    return tuple(citations)


def evaluate_citations(
    answer: GeneratedAnswer,
    retrieved_chunks: list[RetrievedChunk],
) -> CitationEvaluation:
    """Validate answer citations against retrieved evidence."""

    citations = extract_citations(answer.answer)

    available_pages: dict[str, set[int]] = {}

    for chunk in retrieved_chunks:
        pages = available_pages.setdefault(chunk.document_id, set())
        pages.update(range(chunk.page_start, chunk.page_end + 1))

    valid = []
    invalid = []

    for citation in citations:
        if citation.page_number in available_pages.get(
            citation.document_id,
            set(),
        ):
            valid.append(citation)
        else:
            invalid.append(citation)

    return CitationEvaluation(
        citations=citations,
        valid_citations=tuple(valid),
        invalid_citations=tuple(invalid),
    )



ABSTENTION_PHRASES = (
    "available documentation is insufficient",
    "documentation does not contain enough information",
    "could not find relevant documentation",
    "the supplied documentation does not establish",
    "the available documentation does not establish",
    "insufficient information in the available documentation",
    "the provided documents do not specify",
    "the available evidence is insufficient",

    # Additional formulations found during evaluation
    "the supplied documentation does not contain",
    "the available documentation does not provide",
    "cannot be determined",
    "not specified in the supplied documentation",
    "does not contain any information about",
)


def is_abstention(answer: str) -> bool:
    """Determine whether an answer explicitly abstains."""

    if not isinstance(answer, str):
        raise ValueError("Answer must be a string.")

    normalized_answer = unicodedata.normalize(
        "NFKC",
        answer,
    ).casefold()

    return any(
        phrase in normalized_answer
        for phrase in ABSTENTION_PHRASES
    )


@dataclass(frozen=True)
class AbstentionEvaluation:
    true_abstentions: int
    false_abstentions: int
    missed_abstentions: int
    correct_answers: int
    total_questions: int

    @property
    def accuracy(self) -> float:
        if self.total_questions == 0:
            return 0.0

        return (
            self.true_abstentions + self.correct_answers
        ) / self.total_questions


def evaluate_abstention(
    evaluation_questions: list[dict],
    generated_answers: dict[str, GeneratedAnswer],
) -> AbstentionEvaluation:
    """Evaluate deterministic abstention decisions."""

    true_abstentions = 0
    false_abstentions = 0
    missed_abstentions = 0
    correct_answers = 0

    for question in evaluation_questions:
        question_id = question["id"]

        generated = generated_answers.get(question_id)

        if generated is None:
            raise ValueError(
                f"Missing generated answer for {question_id}."
            )

        predicted_abstention = is_abstention(generated.answer)
        expected_abstention = not question["answerable"]

        if expected_abstention and predicted_abstention:
            true_abstentions += 1

        elif not expected_abstention and predicted_abstention:
            false_abstentions += 1

        elif expected_abstention and not predicted_abstention:
            missed_abstentions += 1

        else:
            correct_answers += 1

    return AbstentionEvaluation(
        true_abstentions=true_abstentions,
        false_abstentions=false_abstentions,
        missed_abstentions=missed_abstentions,
        correct_answers=correct_answers,
        total_questions=len(evaluation_questions),
    )


def _normalize_fact(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("**", "")
    text = text.replace("__", "")
    text = text.replace("\u2011", "-")  # Non-breaking hyphen
    text = text.replace("\u2010", "-")  # Hyphen
    text = text.replace("\u2013", "-")  # En dash
    text = text.replace("\u2014", "-")  # Em dash
    text = text.casefold()
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class AnswerCompleteness:
    matched_facts: tuple[str, ...]
    missing_facts: tuple[str, ...]
    completeness: float

    @property
    def is_complete(self) -> bool:
        return not self.missing_facts



def evaluate_answer_completeness(
    answer: str,
    required_facts: list[str],
    fact_aliases: dict[str, list[str]] | None = None,
) -> AnswerCompleteness:
    """Check required facts using deterministic phrase alternatives."""

    if not isinstance(answer, str):
        raise ValueError("Answer must be a string.")

    if not isinstance(required_facts, list):
        raise ValueError("Required facts must be a list.")

    if any(
        not isinstance(fact, str) or not fact.strip()
        for fact in required_facts
    ):
        raise ValueError("Required facts must be non-empty strings.")

    if fact_aliases is not None:
        if not isinstance(fact_aliases, dict):
            raise ValueError("Fact aliases must be a dictionary.")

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
                raise ValueError("Fact aliases must contain non-empty strings.")

    normalized_answer = _normalize_fact(answer)

    matched = []
    missing = []

    for fact in required_facts:
        aliases = (fact_aliases or {}).get(fact, [])
        candidates = [fact, *aliases]

        if any(
            _normalize_fact(candidate) in normalized_answer
            for candidate in candidates
        ):
            matched.append(fact)
        else:
            missing.append(fact)

    total = len(required_facts)

    return AnswerCompleteness(
        matched_facts=tuple(matched),
        missing_facts=tuple(missing),
        completeness=len(matched) / total if total else 1.0,
    )
