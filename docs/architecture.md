# OpsPilot Architecture

## 1. Overview

OpsPilot is a multi-agent enterprise operations intelligence platform. It combines structured database analysis, retrieval-augmented generation (RAG), and workflow orchestration.

The application follows a layered architecture:

1. **Frontend:** Provides the user interface and visualization rendering.
2. **API:** Exposes query and conversation-management endpoints.
3. **Orchestration:** Routes incoming questions to specialist agents.
4. **Specialist agents:** Perform structured analysis or document retrieval.
5. **Data and infrastructure:** Provide database access, vector search, persistence, and isolated Python execution.

## 2. High-Level Architecture

```mermaid
flowchart TD
    UI[Next.js Frontend] --> API[FastAPI]
    API --> SUP[LangGraph Supervisor]

    SUP -->|Structured analysis| AN[Analyst Agent]
    SUP -->|Document question| RAG[RAG Agent]
    SUP -->|Combined question| BOTH[Combined Workflow]

    BOTH --> AN
    BOTH --> RAG

    AN --> DBH[DBHub]
    DBH --> PG[(PostgreSQL Business Data)]
    AN --> PY[Isolated Python Sandbox]

    RAG --> RET[Retriever]
    RET --> VEC[(PostgreSQL + pgvector)]
    RET --> RR[Cross-Encoder Reranker]
    RR --> GEN[RAG Generator]

    AN --> SYN[Response Synthesis]
    GEN --> SYN
    SYN --> API

    API --> PERSIST[(PostgreSQL Conversation Storage)]
    API --> UI

    SUP -.-> LS[LangSmith Tracing]
    AN -.-> LS
    RAG -.-> LS
```

## 3. Frontend Layer

**Technology:** Next.js, React, TypeScript, Recharts.

The frontend provides the conversational interface and renders structured responses from the backend.

Responsibilities include:

- Submitting questions to the API.
- Displaying assistant responses.
- Supporting conversation history.
- Rendering data visualizations returned by the backend.
- Presenting document sources and citations.

The visualization component uses Recharts to render supported chart types.

## 4. API Layer

**Location:** `src/opspilot/api/`

**Technology:** FastAPI.

The API acts as the interface between the frontend and the agent system.

Main responsibilities:

- Validate incoming requests using API schemas.
- Initialize the Supervisor and conversation repository.
- Pass user questions to the Supervisor.
- Map agent results into API response models.
- Persist user and assistant messages.
- Return conversation identifiers for follow-up questions.

### Main endpoints

| Method | Endpoint | Responsibility |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/api/v1/query` | Process a question |
| GET | `/api/v1/conversations` | List conversations |
| GET | `/api/v1/conversations/{id}` | Retrieve conversation history |
| DELETE | `/api/v1/conversations/{id}` | Delete a conversation |

## 5. Supervisor Agent

**Location:** `src/opspilot/supervisor/`

**Technology:** LangGraph.

The Supervisor is the orchestration layer. It determines which specialist workflow should handle an incoming question.

Supported routing paths:

- **Analyst:** Questions requiring structured business-data analysis.
- **RAG:** Questions requiring information from internal documents.
- **Both:** Questions requiring structured analysis and document retrieval.
- **Clarification:** Questions that need additional information before execution.

### Combined workflow

For combined questions, the Supervisor:

1. Decomposes the original question into specialist-specific questions.
2. Executes the Analyst and RAG workflows concurrently.
3. Collects their results.
4. Synthesizes a response using the original question as context.
5. Preserves relevant RAG sources and citations.

Specialist agents are initialized lazily, avoiding unnecessary initialization when a workflow is not required.

## 6. Analyst Agent

**Location:** `src/opspilot/analyst/`

The Analyst handles questions involving structured business data.

### Workflow

```mermaid
flowchart TD
    A[User Question] --> B[Inspect Database Schema]
    B --> C[Plan Analysis]
    C --> D[Generate SQL]
    D --> E[Validate SQL]
    E --> F{Valid?}
    F -->|No| G[Retry SQL Generation]
    G --> D
    F -->|Yes| H[Execute SQL via DBHub]
    H --> I{Further Analysis Needed?}
    I -->|Yes| J[Generate Python Analysis]
    J --> K[Execute in Isolated Sandbox]
    I -->|No| L[Generate Final Answer]
    K --> L
```

### Main responsibilities

- Inspect relevant database schemas and relationships.
- Plan the analytical approach.
- Generate SQL using database schema context.
- Validate generated SQL using SQLGlot.
- Execute read-only SQL through DBHub.
- Retry SQL generation when validation or execution fails, subject to configured limits.
- Perform additional calculations using an isolated Python sandbox when required.
- Generate a final response from the analytical results.

### Execution safeguards

- Read-only database access through DBHub.
- SQL validation before execution.
- Bounded retry behavior.
- Isolated Python execution in Docker.
- Resource and output limits on sandbox execution.

## 7. RAG Agent

**Location:** `src/opspilot/rag/`

The RAG Agent answers questions using internal PDF documents.

### Document ingestion

```mermaid
flowchart TD
    A[PDF Documents] --> B[PDF Extraction]
    B --> C[Metadata Extraction]
    C --> D[Document Chunking]
    D --> E[Embedding Generation]
    E --> F[(PostgreSQL + pgvector)]
```

The ingestion pipeline extracts document content, captures metadata, creates chunks, generates embeddings, and stores searchable representations in PostgreSQL.

### Retrieval and generation

```mermaid
flowchart TD
    A[User Question] --> B[Query Embedding]
    B --> C[Vector Candidate Retrieval]
    C --> D[Cross-Encoder Reranking]
    D --> E[Top Retrieved Chunks]
    E --> F[Grounded Answer Generation]
    F --> G[Answer with Sources]
```

### Main responsibilities

- Extract text from PDF documents.
- Preserve document metadata and page information.
- Split documents into retrieval-friendly chunks.
- Generate embeddings using Sentence Transformers.
- Retrieve candidate passages using pgvector.
- Rerank candidates using a Cross-Encoder.
- Generate answers grounded in retrieved passages.
- Return source references and page information.

The RAG pipeline is implemented as Python orchestration with explicit LangSmith tracing.

## 8. Data and Persistence Layer

OpsPilot uses PostgreSQL for its structured business data, document retrieval infrastructure, and application persistence.

| Area | Responsibility |
|---|---|
| `business` schema | Structured operational data |
| RAG storage | Document chunks, metadata, and vector embeddings |
| `app` schema | Conversations and message history |

### Database access

- **DBHub:** Provides the Analyst with schema inspection and read-only SQL execution.
- **SQLAlchemy:** Provides application persistence connectivity.
- **pgvector:** Supports similarity search over document embeddings.

Separate database credentials are used for different application responsibilities.

## 9. Python Sandbox

**Location:** `src/opspilot/analyst/python_sandbox.py`

The Python sandbox provides controlled execution for analytical tasks that require more than SQL.

Execution takes place in a Docker container with configured resource limits.

The sandbox is designed to restrict execution time, memory, CPU, input size, and output size.

## 10. Observability

OpsPilot integrates LangSmith for workflow tracing.

LangGraph workflows provide native tracing, while ordinary Python orchestration in the RAG pipeline uses explicit tracing instrumentation.

Tracing provides visibility into:

- Supervisor routing.
- Specialist agent execution.
- Retrieval and reranking.
- LLM generation.
- Nested execution paths and latency.

## 11. Evaluation

Evaluation is treated as a separate engineering concern rather than relying only on subjective answer quality.

The project includes:

- SQL and Analyst workflow tests.
- RAG retrieval evaluation.
- RAG answer evaluation.
- Citation and abstention checks.
- Integration and API tests.

See [Evaluation](evaluation.md) for the evaluation methodology.

## 12. Design Principles

- **Separation of concerns:** Each specialist agent has a clearly defined responsibility.
- **Controlled execution:** Database and Python execution have explicit safeguards.
- **Grounded answers:** Document-based responses rely on retrieved evidence.
- **Composable workflows:** LangGraph coordinates independent specialist workflows.
- **Observable execution:** Agent behavior can be inspected through tracing.
- **Measurable quality:** Evaluation pipelines provide measurable quality signals.