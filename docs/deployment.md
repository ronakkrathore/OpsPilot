# OpsPilot Deployment Guide

## 1. Overview

This guide describes how to configure and run OpsPilot locally.

The application consists of:

- FastAPI backend.
- Next.js frontend.
- PostgreSQL with pgvector.
- DBHub for Analyst database access.
- Docker-based Python execution sandbox.
- Groq for LLM inference.
- LangSmith for optional observability.

This guide covers local development. Production deployment requires additional infrastructure and security configuration.

## 2. Prerequisites

Install the following:

| Dependency | Purpose |
|---|---|
| Python 3.12 | Backend runtime |
| uv | Python dependency management |
| Docker | PostgreSQL and sandbox containers |
| Docker Compose | Database service management |
| Node.js and npm | Frontend runtime |
| Groq API key | LLM inference |
| LangSmith API key | Optional tracing |

## 3. Repository Setup

Clone the repository:

```bash
git clone <repository-url>
cd OpsPilot
```

Install backend dependencies:

```bash
uv sync
```

Install frontend dependencies:

```bash
cd frontend
npm install
cd ..
```

## 4. Environment Configuration

Create the local environment file:

```bash
cp .env.example .env
```

Configure the required values.

### Database configuration

```dotenv
POSTGRES_DB=opspilot
POSTGRES_USER=opspilot_admin
POSTGRES_PASSWORD=your_local_admin_password

ANALYST_DB_PASSWORD=your_analyst_reader_password
RAG_DB_PASSWORD=your_rag_service_password

RAG_DB_HOST=127.0.0.1
RAG_DB_PORT=5432

APP_DB_HOST=127.0.0.1
APP_DB_PORT=5432
APP_DB_NAME=opspilot
APP_DB_USER=app_service
APP_DB_PASSWORD=your_app_service_password
```

### LLM configuration

```dotenv
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_groq_model_id
```

### LangSmith configuration

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com
LANGSMITH_AGENT_ID=opspilot
LANGSMITH_AGENT_ENVIRONMENT=local
LANGSMITH_API_KEY=your_langsmith_api_key
```

LangSmith tracing is optional. Set `LANGSMITH_TRACING=false` when tracing is not required.

## 5. PostgreSQL Setup

OpsPilot uses the `pgvector/pgvector:pg16` Docker image.

Start PostgreSQL:

```bash
docker compose up -d postgres
```

Check the container:

```bash
docker compose ps
```

Check PostgreSQL logs:

```bash
docker compose logs postgres
```

### Database initialization

The database requires separate setup for:

1. Business schema and generated business data.
2. RAG schema, vector extension, tables, and permissions.
3. Application persistence schema and database roles.
4. Analyst read-only database access.

The business schema is maintained under:

```text
database/schema/001_business_schema.sql
```

The database initialization and migration process must be configured for the relevant schemas and roles before starting the complete application.

Do not assume that starting the PostgreSQL container automatically creates every application schema or database role.

### Persistent storage

Docker Compose uses a named volume:

```yaml
volumes:
  postgres_data:
```

This preserves PostgreSQL data across normal container restarts and recreation.

To intentionally remove the local database volume:

```bash
docker compose down -v
```

**Warning:** This deletes the persistent database data associated with the Compose project.

## 6. Business Data Setup

The project includes scripts for generating and loading synthetic business data.

Relevant scripts:

```text
scripts/data_generation/
├── generate_data.py
└── load_data.py
```

Generate and load data using the scripts' supported arguments and configured database connection.

The business dataset includes customers, products, orders, order items, inventory, and returns.

## 7. DBHub Setup

The Analyst Agent accesses structured business data through DBHub.

Configure DBHub using:

```text
dbhub.toml
```

Ensure that:

- The configured PostgreSQL connection is correct.
- The Analyst database role has read-only access.
- Schema inspection is available.
- SQL execution is restricted to the intended database permissions.
- DBHub is running before Analyst requests are submitted.

DBHub configuration and credentials should remain local and must not be committed with secrets.

## 8. RAG Setup

The RAG Agent requires:

- PDF knowledge-base documents.
- PostgreSQL with pgvector.
- The configured RAG database role.
- Document extraction and ingestion.
- Embedding generation and vector indexing.

Knowledge-base documents are organized under:

```text
data/knowledge_base/
```

The ingestion pipeline processes documents, creates chunks, generates embeddings, and stores retrieval data.

Run the existing ingestion workflow after the RAG database schema and permissions are ready.

Validate the evaluation dataset:

```bash
uv run python scripts/validate_rag_evaluation.py
```

## 9. Python Sandbox Setup

The Analyst uses Docker for isolated Python execution.

The sandbox configuration is maintained under:

```text
sandbox/
├── Dockerfile
├── requirements.txt
└── runner.py
```

Build the sandbox image:

```bash
docker build -t opspilot-python-sandbox:latest ./sandbox
```

Ensure Docker is available to the backend process and that the configured sandbox resource limits are respected.

## 10. Start the Backend

From the repository root:

```bash
uv run uvicorn opspilot.api.main:app --reload
```

The API is available at:

```text
http://localhost:8000
```

Interactive API documentation:

```text
http://localhost:8000/docs
```

Health endpoint:

```text
http://localhost:8000/health
```

## 11. Start the Frontend

Open another terminal:

```bash
cd frontend
npm run dev
```

The frontend is available at:

```text
http://localhost:3000
```

### Frontend production build

Check the frontend build:

```bash
npm run build
```

Run the production frontend server:

```bash
npm run start
```

## 12. Testing

Run backend tests:

```bash
uv run python -m pytest
```

Run backend tests with coverage:

```bash
uv run python -m pytest --cov=opspilot
```

Run frontend linting:

```bash
cd frontend
npm run lint
```

Build the frontend:

```bash
npm run build
```

## 13. Operational Considerations

### Secrets

- Keep `.env` and `dbhub.toml` out of version control.
- Use separate database credentials for each application responsibility.
- Avoid exposing database passwords or API keys in logs.
- Rotate credentials if they are accidentally exposed.

### Database

- Use persistent storage for PostgreSQL.
- Restrict database network access.
- Maintain backups before schema changes.
- Apply database changes deliberately rather than relying on implicit initialization.

### Python execution

- Keep sandbox execution isolated.
- Maintain resource limits.
- Avoid granting unnecessary container privileges.
- Monitor execution time and output size.

### Observability

- Enable LangSmith tracing when debugging workflows.
- Review trace data for sensitive content.
- Disable tracing when it is not required.

## 14. Production Deployment Considerations

The current configuration is intended for local development.

Before deploying to production, consider:

- Production-grade secrets management.
- Database backups and recovery.
- TLS termination and secure networking.
- Authentication and authorization.
- API rate limiting.
- Database connection and pool management.
- Container resource limits.
- Monitoring and centralized logging.
- Restricted access to internal documents.
- Appropriate retention and handling of trace data.

These considerations are deployment requirements, not claims that all corresponding production controls are currently implemented.