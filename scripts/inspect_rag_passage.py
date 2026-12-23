
import json
import sys
from pathlib import Path

from opspilot.rag.pdf_extractor import extract_knowledge_base


def main():
    project_root = Path(__file__).resolve().parents[1]
    question_id = sys.argv[1] if len(sys.argv) > 1 else "RAG-001"

    evaluation_path = project_root / "data/evaluation/rag/rag_evaluation.json"
    knowledge_base_path = project_root / "data/knowledge_base"

    with evaluation_path.open(encoding="utf-8") as file:
        evaluation = json.load(file)

    question = next(
        (item for item in evaluation if item["id"] == question_id),
        None,
    )

    if question is None:
        print(f"Question not found: {question_id}")
        sys.exit(1)

    documents = extract_knowledge_base(knowledge_base_path)
    doc_map = {doc.document_id: doc for doc in documents}

    print(f"\nQUESTION: {question['id']}")
    print(question["question"])

    for index, passage in enumerate(question["supporting_passages"], 1):
        print(f"\n{'=' * 65}")
        print(f"SUPPORTING PASSAGE {index}")
        print(f"Expected pages: {passage['page_start']}-{passage['page_end']}")
        print("\nStored passage:")
        print(passage["text"])

        for source in question["expected_sources"]:
            doc = doc_map.get(source)

            if doc is None:
                continue

            start = passage["page_start"]
            end = passage["page_end"]

            if start < 1 or end > doc.page_count:
                continue

            print(f"\n--- PDF SOURCE: {source} ---")

            for page_number in range(start, end + 1):
                print(f"\nPAGE {page_number}")
                print(doc.pages[page_number - 1])


if __name__ == "__main__":
    main()
