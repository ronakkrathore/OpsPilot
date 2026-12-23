
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI

from opspilot.api.routes import router
from opspilot.supervisor.agent import SupervisorAgent
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

def create_app(
    supervisor_factory: Callable[[], SupervisorAgent] = SupervisorAgent,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.supervisor = supervisor_factory()
        yield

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
