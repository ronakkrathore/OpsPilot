
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI

from opspilot.api.routes import router
from opspilot.persistence.repository import ConversationRepository
from opspilot.supervisor.agent import SupervisorAgent

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)


def create_app(
    supervisor_factory: Callable[[], SupervisorAgent] = SupervisorAgent,
    repository_factory: Callable[[], ConversationRepository] = ConversationRepository,
) -> FastAPI:

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.supervisor = supervisor_factory()
        app.state.conversation_repository = repository_factory()

        try:
            yield
        finally:
            app.state.conversation_repository.close()

    app = FastAPI(
        title="OpsPilot API",
        description="Enterprise operations intelligence API.",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.include_router(router)

    @app.get("/health", tags=["Health"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()

