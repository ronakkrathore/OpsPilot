# OpsPilot Evaluation

## 1. Overview

OpsPilot treats evaluation as a core part of agent development.

Rather than relying only on whether an answer appears reasonable, the project includes evaluation pipelines and automated tests to assess retrieval quality, answer grounding, and system reliability.

The evaluation strategy covers:

1. RAG retrieval quality.
2. RAG answer quality.
3. Citation validity and source grounding.
4. Abstention behavior.
5. Agent, API, and integration reliability.

## 2. RAG Evaluation Dataset

The RAG evaluation dataset consists of questions designed around the internal Northstar knowledge base.

The knowledge base contains synthetic enterprise documents across departments, including:

- Customer Support
- Finance
- Human Resources
- IT
- Management
- Operations
- Procurement
- Sales

The evaluation questions cover:

- Direct factual questions.
- Questions requiring information from specific sections.
- Questions requiring multiple pieces of evidence.
- Questions involving policies and procedures.
- Unanswerable questions where the knowledge base does not provide sufficient evidence.

Unanswerable questions are important because a reliable RAG system should not invent information when supporting evidence is unavailable.

### Dataset validation

Before running evaluations, validate the dataset:

```bash
uv run python scripts/validate_rag_evaluation.py
```

This checks evaluation data for structural and consistency issues.

## 3. Retrieval Evaluation

**Script:** `scripts/evaluate_rag_retrieval.py`

Retrieval evaluation measures whether the system retrieves relevant document content for a given question.

The retrieval pipeline uses:

1. Query embedding generation.
2. Vector similarity search using pgvector.
3. Candidate passage retrieval.
4. Cross-Encoder reranking.
5. Selection of the final retrieved passages.

The evaluation compares retrieval behavior at different retrieval cutoffs.

The configured evaluation uses:

- Candidate pool: 30
- Retrieval cutoffs: 5, 8, and 10

### Metrics

| Metric | What it measures |
|---|---|
| Document Recall | Whether relevant source documents are retrieved |
| Hit Rate | Whether at least one relevant result is retrieved |
| Page Coverage | Whether relevant source pages are represented |
| Passage Recall | Whether expected relevant passages are retrieved |
| Mean Reciprocal Rank (MRR) | How highly the first relevant result is ranked |

### Running retrieval evaluation

Ensure PostgreSQL, the RAG database schema, and the indexed document collection are available.

Run:

```bash
uv run python scripts/evaluate_rag_retrieval.py
```

Compare results across retrieval cutoffs to understand the trade-off between retrieving more context and keeping the final context focused.

## 4. Answer Evaluation

**Script:** `scripts/evaluate_rag_answers.py`

Retrieval quality alone does not guarantee answer quality. Relevant passages can be retrieved while the generated answer remains incomplete, unsupported, or incorrectly cited.

Answer evaluation therefore examines the generated response against the expected answer and supporting evidence.

### Metrics

| Metric | What it measures |
|---|---|
| Citation Validity | Whether generated citations refer to valid retrieved sources |
| Answer Completeness | Whether the response addresses the expected answer requirements |
| Fact Coverage | How much of the expected factual content is covered |
| Abstention Behavior | Whether the system appropriately declines to answer unsupported questions |

### Running answer evaluation

```bash
uv run python scripts/evaluate_rag_answers.py
```

The detailed evaluation output is saved to:

```text
data/evaluation/rag/answer_evaluation_results.json
```

This artifact can be used to inspect individual evaluation cases in addition to aggregate results.

## 5. Abstention Evaluation

A reliable RAG system must distinguish between questions that can be answered from the knowledge base and questions that cannot.

The evaluation includes unanswerable questions to test whether the system avoids generating unsupported claims.

The evaluation focuses on:

- Recognizing insufficient evidence.
- Avoiding fabricated policy details.
- Avoiding unsupported citations.
- Returning an appropriate abstention response.

Abstention behavior is also covered by automated tests in:

```text
tests/rag/test_abstention_evaluation.py
```

## 6. Analyst and Supervisor Testing

The structured-data and orchestration workflows are evaluated primarily through automated tests.

### Analyst

The Analyst test suite covers:

- Analysis planning.
- Schema inspection.
- SQL generation.
- SQL validation.
- SQL execution.
- Retry behavior.
- Python sandbox execution.
- End-to-end agent workflow behavior.

### Supervisor

The Supervisor test suite covers:

- Routing decisions.
- Clarification handling.
- Combined-question decomposition.
- Concurrent specialist execution.
- Response synthesis.
- Lazy specialist initialization.

### API and persistence

Additional tests cover:

- API request and response schemas.
- Response mapping.
- Query endpoint behavior.
- Conversation creation and retrieval.
- Message persistence.
- Conversation deletion.

## 7. Running the Test Suite

Run all tests:

```bash
uv run python -m pytest
```

Run with coverage:

```bash
uv run python -m pytest --cov=opspilot
```

Integration tests requiring Docker are marked separately.

For local testing, LangSmith tracing can be disabled to avoid generating unnecessary test traces:

```bash
LANGSMITH_TRACING=false uv run python -m pytest
```

## 8. Interpreting Evaluation Results

Evaluation metrics should be interpreted together rather than in isolation.

For example:

- High document recall with low passage recall may indicate that the correct documents are found but the relevant sections are not.
- High retrieval quality with low fact coverage may indicate a generation or context-utilization problem.
- High citation validity does not necessarily mean an answer is factually complete.
- Good answer completeness without reliable abstention may indicate that the system is answering questions beyond its evidence.

Evaluation results should be recorded alongside the relevant model, retrieval configuration, dataset version, and code version.

## 9. Evaluation Limitations

The evaluation dataset is synthetic and based on the Northstar knowledge base. Results demonstrate system behavior on the project's test domain and should not be interpreted as proof of production performance across arbitrary enterprise datasets.

Automated metrics also have limitations:

- Retrieval metrics depend on the quality of expected-source annotations.
- Citation validity does not independently establish factual correctness.
- Completeness and fact coverage depend on the expected answer criteria.
- Results can vary with model and retrieval configuration changes.

## 10. Evaluation Philosophy

The objective is not to optimize a single score.

OpsPilot evaluates multiple dimensions of reliability:

- Retrieval relevance.
- Answer completeness.
- Evidence grounding.
- Appropriate abstention.
- Workflow correctness.
- Regression safety.

This makes evaluation part of the engineering workflow rather than a final demonstration step.