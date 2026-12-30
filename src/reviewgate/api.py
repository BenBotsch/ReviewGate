"""Async HTTP API. It has no login and is meant for one machine."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from reviewgate.model import ChatModel
from reviewgate.service import (
    EmptyTextError,
    NotWaitingError,
    Reviews,
    RuleViolationError,
    UnknownReviewError,
    open_reviews,
)
from reviewgate.store import UnknownDocumentError


class NewReview(BaseModel):
    """Request to review a document."""

    document_id: str


class Decision(BaseModel):
    """A person's answer to a proposed change."""

    approve: bool
    text: str | None = None
    force: bool = False


def create_app(directory: Path, model: ChatModel) -> FastAPI:
    """Build the API for one data directory."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with open_reviews(directory, model) as reviews:
            app.state.reviews = reviews
            yield

    app = FastAPI(title="ReviewGate", lifespan=lifespan)

    def reviews() -> Reviews:
        found: Reviews = app.state.reviews
        return found

    async def not_found(_: Request, error: Exception) -> JSONResponse:
        return JSONResponse({"detail": f"not found: {error}"}, status_code=404)

    async def conflict(_: Request, error: Exception) -> JSONResponse:
        return JSONResponse({"detail": f"not waiting for a decision: {error}"}, status_code=409)

    async def unusable(_: Request, error: Exception) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=422)

    app.add_exception_handler(EmptyTextError, unusable)
    app.add_exception_handler(RuleViolationError, unusable)
    app.add_exception_handler(UnknownDocumentError, not_found)
    app.add_exception_handler(UnknownReviewError, not_found)
    app.add_exception_handler(NotWaitingError, conflict)

    @app.post("/reviews", status_code=201)
    async def start(body: NewReview) -> dict[str, Any]:
        return await reviews().start(body.document_id)

    @app.get("/reviews/{review_id}")
    async def show(review_id: str) -> dict[str, Any]:
        return await reviews().get(review_id)

    @app.post("/reviews/{review_id}/decision")
    async def decide(review_id: str, body: Decision) -> dict[str, Any]:
        return await reviews().decide(review_id, body.approve, body.text, body.force)

    return app
