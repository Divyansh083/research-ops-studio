import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.routers import datasets, research, sandbox, system
from app.core.config import settings
from app.services.dataset_service import DatasetPathError

logger = logging.getLogger(__name__)


def get_allowed_origins() -> list[str]:
    return [
        origin.strip()
        for origin in settings.cors_allowed_origins.split(",")
        if origin.strip()
    ]


class CatchServerErrorsMiddleware:
    """Turn unhandled exceptions into a JSON 500 *inside* the CORS middleware.

    Starlette's own ServerErrorMiddleware sits outside every user middleware,
    so its 500 carried no CORS headers: the browser hid the response and the
    UI could only report a generic network failure.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        response_started = False

        async def send_wrapper(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception as exc:
            logger.exception("Unhandled error on %s %s", scope.get("method"), scope.get("path"))
            if response_started:
                raise
            detail = f"Internal server error: {type(exc).__name__}: {exc}"[:500]
            await JSONResponse({"detail": detail}, status_code=500)(scope, receive, send)


def create_app() -> FastAPI:
    app = FastAPI(title="Multi-Agent Research Assistant API", version="0.3.0")

    # Order matters: the middleware added last is the outermost, so CORS wraps
    # the error catcher and also decorates its 500 responses.
    app.add_middleware(CatchServerErrorsMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=get_allowed_origins(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(DatasetPathError)
    async def dataset_path_error_handler(_request: Request, exc: DatasetPathError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=400)

    app.include_router(system.router, prefix="/api", tags=["system"])
    app.include_router(datasets.router, prefix="/api/datasets", tags=["datasets"])
    app.include_router(research.router, prefix="/api/research", tags=["research"])
    app.include_router(sandbox.router, prefix="/api/sandbox", tags=["sandbox"])

    @app.get("/health", tags=["system"], summary="Legacy health check")
    async def root_health():
        return {"status": "ok"}

    return app


app = create_app()
