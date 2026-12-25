# OpsPilot Observability

## 1. Overview

OpsPilot integrates LangSmith to provide visibility into multi-agent execution.

Observability is important because an agent workflow involves multiple stages, including routing, planning, retrieval, database operations, and LLM generation.

A final answer alone does not reveal where latency, failures, or incorrect decisions originate.

LangSmith tracing makes these execution paths inspectable.

## 2. Integration

OpsPilot uses LangSmith tracing through environment-based configuration.

Configure the following variables in `.env`:

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_AGENT_ID=opspilot
LANGSMITH_AGENT_ENVIRONMENT=local
```

Do not commit API keys or other credentials to version control.

The application loads environment variables during startup.

## 3. Tracing Strategy

OpsPilot uses two tracing approaches depending on the execution model.

### Native LangGraph tracing

The Supervisor and Analyst are implemented using LangGraph.

LangGraph automatically integrates with LangSmith when tracing is enabled.

This provides visibility into:

- Graph execution.
- Node execution.
- Routing decisions.
- Nested workflow execution.
- Execution latency.

No additional tracing decorators are required for these graph workflows.

### Explicit tracing for RAG

The RAG pipeline uses ordinary Python orchestration rather than a LangGraph workflow.

Explicit `@traceable` instrumentation is therefore used to expose important execution stages.

Instrumented operations include:

| Operation | Trace name |
|---|---|
| RAG execution | RAG Agent |
| Candidate retrieval and reranking wrapper | Rerank Chunks |
| Candidate retrieval | Retrieve Candidates |
| LLM generation | Groq Generation |

This allows RAG execution to appear as nested runs within the broader application trace.

## 4. Understanding a Trace

A combined query can produce an execution hierarchy similar to:

```text
Supervisor Graph
├── Route
├── Route Query
├── Analyst Workflow
│   ├── Schema Inspection
│   ├── Analysis Planning
│   ├── SQL Generation
│   └── SQL Execution
├── RAG Workflow
│   └── RAG Agent
│       ├── Rerank Chunks
│       │   └── Retrieve Candidates
│       └── Groq Generation
└── Response Synthesis
```

The exact hierarchy depends on the question and the execution path.

For example:

- A document-only question does not need to execute the Analyst.
- A structured-data question does not need to execute RAG.
- A combined question can invoke both specialists.

## 5. What to Inspect

### Routing behavior

Inspect Supervisor traces to understand:

- Which route was selected.
- Whether clarification was requested.
- Whether a combined question was decomposed correctly.
- Whether the appropriate specialist workflows were invoked.

### Retrieval behavior

Inspect RAG traces to understand:

- Candidate retrieval latency.
- Reranking latency.
- Whether the retrieval pipeline completed successfully.
- LLM generation latency.

### Analyst behavior

Inspect Analyst graph traces to understand:

- Schema inspection.
- Analysis planning.
- SQL generation and execution.
- Retry behavior.
- Python analysis when required.

### Performance

Use run durations to identify expensive workflow stages.

A slow overall response may be caused by retrieval, reranking, LLM generation, database execution, or multiple stages combined.

## 6. Running Without Tracing

Tracing can be disabled for local tests when trace collection is unnecessary:

```bash
LANGSMITH_TRACING=false uv run python -m pytest
```

This helps prevent test executions from creating large numbers of unnecessary traces.

## 7. Security Considerations

Traces may contain user questions, retrieved document content, generated SQL, and model inputs or outputs.

Therefore:

- Never include API keys or database passwords in prompts.
- Avoid sending sensitive production information to tracing services without appropriate authorization.
- Review LangSmith access permissions.
- Use suitable retention and data-handling settings.
- Disable tracing when required by the deployment environment.

## 8. Design Rationale

OpsPilot uses native LangGraph tracing wherever possible and explicit instrumentation for ordinary Python orchestration.

This approach provides workflow visibility without adding unnecessary tracing abstractions or changing the underlying agent architecture.