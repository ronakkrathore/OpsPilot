
import json
import re
import sys
from pathlib import Path

from opspilot.rag.pdf_extractor import extract_knowledge_base


def normalise(text: str) -> str:
    """Normalise whitespace and known PDF extraction artefacts."""
    text = text.replace("■", "₹")
    text = text.replace("\u00a0", " ")
    text = text.replace("\x7f", " ")
    return re.sub(r"\s+", " ", text).strip()


def main():
    project_root = Path(__file__).resolve().parents[1]

    evaluation_path = (
        project_root / "data/evaluation/rag/rag_evaluation.json"
    )
    knowledge_base_path = project_root / "data/knowledge_base"

    if not evaluation_path.exists():
        print(f"ERROR: Evaluation file not found: {evaluation_path}")
        sys.exit(1)

    if not knowledge_base_path.exists():
        print(f"ERROR: Knowledge base not found: {knowledge_base_path}")
        sys.exit(1)

    print("Loading evaluation dataset...")
    with evaluation_path.open("r", encoding="utf-8") as file:
        evaluation = json.load(file)

    print("Extracting knowledge-base PDFs...")
    documents = extract_knowledge_base(knowledge_base_path)
    doc_map = {doc.document_id: doc for doc in documents}

    errors = []
    warnings = []

    # 1. Check question IDs
    question_ids = [q.get("id") for q in evaluation]
    duplicate_ids = {
        qid for qid in question_ids
        if question_ids.count(qid) > 1
    }

    if duplicate_ids:
        errors.append(f"Duplicate question IDs: {sorted(duplicate_ids)}")

    # 2. Validate each question
    for question in evaluation:
        question_id = question.get("id", "<missing ID>")
        sources = question.get("expected_sources", [])
        passages = question.get("supporting_passages", [])
        answerable = question.get("answerable")

        if not question.get("question"):
            errors.append(f"{question_id}: Missing question text.")

        if not question.get("expected_answer"):
            errors.append(f"{question_id}: Missing expected answer.")

        if answerable and not sources:
            errors.append(
                f"{question_id}: Answerable question has no expected sources."
            )

        if answerable and not passages:
            errors.append(
                f"{question_id}: Answerable question has no supporting passages."
            )

        # 3. Validate source document IDs
        for source in sources:
            if source not in doc_map:
                errors.append(
                    f"{question_id}: Unknown source document '{source}'."
                )

        # 4. Validate supporting passages
        for passage_index, passage in enumerate(passages, start=1):
            document_id = passage.get("document_id")
            start = passage.get("page_start")
            end = passage.get("page_end")
            passage_text = passage.get("text", "")

            # Every passage must identify its own source.
            if not document_id:
                errors.append(
                    f"{question_id}: Passage {passage_index} "
                    "is missing document_id."
                )
                continue

            # The passage source must exist.
            doc = doc_map.get(document_id)

            if doc is None:
                errors.append(
                    f"{question_id}: Passage {passage_index} references "
                    f"unknown document '{document_id}'."
                )
                continue

            # The passage source must be declared for the question.
            if document_id not in sources:
                errors.append(
                    f"{question_id}: Passage {passage_index} source "
                    f"'{document_id}' is not listed in expected_sources."
                )
                continue

            # Validate page numbers.
            if (
                not isinstance(start, int)
                or isinstance(start, bool)
                or not isinstance(end, int)
                or isinstance(end, bool)
            ):
                errors.append(
                    f"{question_id}: Passage {passage_index} "
                    "has invalid page numbers."
                )
                continue

            if start < 1 or end < start or end > doc.page_count:
                errors.append(
                    f"{question_id}: Passage {passage_index} has invalid "
                    f"page range {start}-{end} for {document_id} "
                    f"({doc.page_count} pages)."
                )
                continue

            # Validate passage text.
            if not isinstance(passage_text, str) or not passage_text.strip():
                errors.append(
                    f"{question_id}: Passage {passage_index} has empty text."
                )
                continue

            # Match only against the explicitly identified document.
            page_text = normalise(
                " ".join(doc.pages[start - 1:end])
            )

            if normalise(passage_text) not in page_text:
                errors.append(
                    f"{question_id}: Passage {passage_index} was not found "
                    f"in {document_id}, pages {start}-{end}."
                )

        if not answerable and passages:
            warnings.append(
                f"{question_id}: Unanswerable question has supporting passages. "
                "Check whether this is intentional."
            )

    # 5. Summary
    total = len(evaluation)
    answerable_count = sum(1 for q in evaluation if q.get("answerable"))
    unanswerable_count = total - answerable_count
    passage_count = sum(
        len(q.get("supporting_passages", []))
        for q in evaluation
    )

    print("\n" + "=" * 55)
    print("RAG EVALUATION DATASET VALIDATION")
    print("=" * 55)

    print(f"Questions:             {total}")
    print(f"Answerable:            {answerable_count}")
    print(f"Unanswerable:          {unanswerable_count}")
    print(f"Knowledge-base PDFs:   {len(documents)}")
    print(f"Supporting passages:   {passage_count}")

    print(f"\nErrors:                {len(errors)}")
    for error in errors:
        print(f"  ERROR: {error}")

    print(f"\nWarnings:              {len(warnings)}")
    for warning in warnings:
        print(f"  WARNING: {warning}")

    print("\n" + "=" * 55)

    if errors:
        print("VALIDATION FAILED. Fix the errors before proceeding.")
        sys.exit(1)

    print("VALIDATION PASSED.")
    if warnings:
        print("Review the warnings before treating the dataset as final.")

    sys.exit(0)


if __name__ == "__main__":
    main()

