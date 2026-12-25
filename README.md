# OpsPilot

**An enterprise operations intelligence platform powered by multi-agent AI.**

OpsPilot combines structured business-data analysis, document-grounded retrieval, and intelligent agent orchestration in a single application. Users can ask operational questions in natural language, retrieve answers from internal documents, analyze business data, and generate visualizations.

## Features

- **Analyst Agent:** Converts natural-language questions into SQL, validates queries, executes read-only database operations, and uses a Python sandbox for deeper analysis.
- **RAG Agent:** Ingests internal PDF documents, creates searchable embeddings, retrieves relevant passages, reranks results, and generates answers grounded in retrieved sources.
- **LangGraph Supervisor:** Routes questions to the appropriate specialist agent, handles combined analytical and document-retrieval questions, and synthesizes responses.
- **Visualization:** Generates structured chart specifications for rendering in the frontend.
- **Conversation Persistence:** Stores conversations and message history in PostgreSQL.
- **Evaluation:** Includes dedicated retrieval and answer-evaluation pipelines for measuring RAG quality.
- **Observability:** Uses LangSmith tracing to inspect agent execution and LLM calls.

## Architecture

```text
                    Next.js Frontend
                           |
                           v
                      FastAPI API
                           |
                           v
                  LangGraph Supervisor
                     /           \
                    /             \
                   v               v
             Analyst Agent      RAG Agent
                   |               |
             DBHub / SQL       PDF Knowledge Base
                   |               |
             PostgreSQL        Embeddings
                   |               |
             Python Sandbox    pgvector + Reranker
                    \             /
                     \           /
                      v         v
                    Response Synthesis
                           |
                           v
                API Response + Visualization
                           |
                           v
                  Conversation Storage
```

### Technology Stack

| Component | Technologies |
|---|---|
| Backend | Python 3.12, FastAPI |
| Agent orchestration | LangGraph |
| LLM provider | Groq |
| Structured data | PostgreSQL, SQLAlchemy, DBHub |
| SQL validation | SQLGlot |
| Document processing | PyPDF |
| Embeddings | Sentence Transformers |
| Vector search | pgvector |
| Retrieval reranking | Cross-Encoder |
| Python execution | Isolated Docker sandbox |
| Frontend | Next.js, React, TypeScript |
| Visualizations | Recharts |
| Observability | LangSmith |
| Testing | Pytest, pytest-asyncio |

## Project Structure

```text
OpsPilot/
├── database/
│   └── schema/
├── data/
│   ├── generated/
│   ├── knowledge_base/
│   └── evaluation/
├── docs/
├── frontend/
│   └── src/
│       ├── app/
│       └── components/
├── sandbox/
├── scripts/
│   ├── data_generation/
│   ├── evaluate_rag_answers.py
│   ├── evaluate_rag_retrieval.py
│   └── validate_rag_evaluation.py
├── src/
│   └── opspilot/
│       ├── analyst/
│       ├── api/
│       ├── llm/
│       ├── persistence/
│       ├── rag/
│       ├── supervisor/
│       ├── tools/
│       └── visualization/
├── tests/
├── docker-compose.yml
├── pyproject.toml
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- Docker and Docker Compose
- Node.js and npm
- Groq API key
- LangSmith API key (for tracing)

### 1. Clone the repository

```bash
git clone <repository-url>
cd OpsPilot
```

### 2. Configure environment variables

Create your local environment file:

```bash
cp .env.example .env
```

Configure the required credentials and settings:

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Groq API authentication |
| `GROQ_MODEL` | Groq model identifier |
| `POSTGRES_DB` | PostgreSQL database name |
| `POSTGRES_USER` | PostgreSQL administrative user |
| `POSTGRES_PASSWORD` | PostgreSQL administrative password |
| `ANALYST_DB_PASSWORD` | Analyst read-only database credential |
| `RAG_DB_PASSWORD` | RAG database credential |
| `APP_DB_PASSWORD` | Application persistence credential |
| `RAG_DB_HOST` | RAG database host |
| `APP_DB_HOST` | Application database host |
| `LANGSMITH_API_KEY` | LangSmith authentication |
| `LANGSMITH_TRACING` | Enable or disable tracing |
| `LANGSMITH_ENDPOINT` | LangSmith API endpoint |
| `LANGSMITH_AGENT_ID` | Agent identifier |
| `LANGSMITH_AGENT_ENVIRONMENT` | Execution environment |

Keep `.env` out of version control.

### 3. Install Python dependencies

```bash
uv sync
```

### 4. Start PostgreSQL

```bash
docker compose up -d postgres
```

The database uses the `pgvector/pgvector:pg16` image.

**Database initialization:** Configure the business schema, application persistence schema, RAG schema, database roles, and required permissions before running the complete application. Check the database initialization instructions in the project before assuming the Compose startup creates all of these objects.

### 5. Configure DBHub

The Analyst Agent uses DBHub to inspect the business database and execute read-only SQL queries.

Configure DBHub using the project's `dbhub.toml` and the appropriate database credentials. Ensure the DBHub service is available before sending Analyst queries.

### 6. Start the backend

```bash
uv run uvicorn opspilot.api.main:app --reload
```

Backend:

```text
http://localhost:8000
```

API documentation:

```text
http://localhost:8000/docs
```

Health check:

```text
http://localhost:8000/health
```

### 7. Start the frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Frontend:

```text
http://localhost:3000
```

## API Endpoints

Base URL: `/api/v1`

| Method | Endpoint | Description |
|---|---|---|
| POST | `/query` | Submit a natural-language question |
| GET | `/conversations` | List conversations |
| GET | `/conversations/{conversation_id}` | Retrieve conversation history |
| DELETE | `/conversations/{conversation_id}` | Delete a conversation |

The query endpoint accepts a question and an optional conversation ID. New conversations are created automatically when no ID is supplied.

## Evaluation

OpsPilot includes evaluation infrastructure for assessing retrieval and answer quality.

### RAG Retrieval Evaluation

Measures retrieval performance using metrics including:

- Document recall
- Hit rate
- Page coverage
- Passage recall
- Mean Reciprocal Rank (MRR)

### RAG Answer Evaluation

Evaluates generated answers using:

- Citation validity
- Answer completeness
- Fact coverage
- Abstention behavior

### Evaluation Commands

Validate the evaluation dataset:

```bash
uv run python scripts/validate_rag_evaluation.py
```

Evaluate retrieval:

```bash
uv run python scripts/evaluate_rag_retrieval.py
```

Evaluate generated answers:

```bash
uv run python scripts/evaluate_rag_answers.py
```

## Observability

OpsPilot integrates LangSmith for tracing agent execution.

Tracing provides visibility into:

- Supervisor routing decisions
- Analyst and RAG execution
- Retrieval and reranking operations
- LLM generation calls
- Execution time and nested agent runs

Configure LangSmith credentials in `.env` and enable tracing with:

```dotenv
LANGSMITH_TRACING=true
```

## Testing

Run the complete test suite:

```bash
uv run python -m pytest
```

Run tests with coverage:

```bash
uv run python -m pytest --cov=opspilot
```

Integration tests requiring Docker are marked separately.

## Design Principles

- **Separation of responsibilities:** Specialist agents handle distinct operational tasks.
- **Controlled execution:** SQL validation and read-only database access help constrain analytical operations.
- **Grounded retrieval:** Document-based answers use retrieved knowledge and source references.
- **Observable workflows:** Agent execution can be inspected through LangSmith.
- **Measurable quality:** Dedicated evaluation pipelines assess retrieval and answer quality.

## Project Status

OpsPilot is an actively developed engineering project. Its core agent workflows, API, persistence, frontend, evaluation infrastructure, and LangSmith tracing have been implemented.

Deployment hardening and documentation are ongoing.

---

## Documentation

- [Architecture](docs/architecture.md)
- [Evaluation](docs/evaluation.md)
- [Observability](docs/observability.md)
- [Deployment](docs/deployment.md)

*Built as a practical exploration of multi-agent orchestration, retrieval-augmented generation, evaluation, and enterprise operations intelligence.*

