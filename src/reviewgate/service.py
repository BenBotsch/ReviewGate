"""Start, resume and decide reviews. The CLI and the API both use this."""

import asyncio
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from filelock import AsyncFileLock
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from reviewgate.graph import ReviewGraph, build_graph
from reviewgate.model import ChatModel
from reviewgate.profile import Profile
from reviewgate.store import DocumentStore

VISIBLE = (
    "review_id",
    "document_id",
    "status",
    "original",
    "revised",
    "findings",
    "assumptions",
    "removed",
    "open_problems",
)


class UnknownReviewError(KeyError):
    """No review has this id."""


class NotWaitingError(RuntimeError):
    """The review does not wait for a decision."""


class EmptyTextError(ValueError):
    """The reviewer's own wording is empty."""


class RuleViolationError(ValueError):
    """The reviewer's own wording breaks a rule that code checks."""


def _config(review_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": review_id}}


class Reviews:
    """The reviews of one data directory."""

    def __init__(self, graph: ReviewGraph, store: DocumentStore, profile: Profile) -> None:
        self.graph = graph
        self.store = store
        self.profile = profile
        self._deciding = asyncio.Lock()

    async def start(self, document_id: str, review_id: str | None = None) -> dict[str, Any]:
        """Review a document until it needs a person or is finished."""
        self.store.get(document_id)
        review_id = review_id or uuid.uuid4().hex[:8]
        await self.graph.ainvoke(
            {"review_id": review_id, "document_id": document_id}, _config(review_id)
        )
        return await self.get(review_id)

    async def resume(self, review_id: str) -> dict[str, Any]:
        """Continue a review that stopped with an error, from its last saved step."""
        await self.get(review_id)
        await self.graph.ainvoke(None, _config(review_id))
        return await self.get(review_id)

    async def decide(
        self, review_id: str, approve: bool, text: str | None = None, force: bool = False
    ) -> dict[str, Any]:
        """Approve, edit or reject a proposed change.

        Args:
            review_id: Review that waits for a decision.
            approve: Whether to write a change.
            text: The reviewer's own wording instead of the proposal.
            force: Apply ``text`` although it breaks a code rule.

        Raises:
            NotWaitingError: The review does not wait for a decision.
            EmptyTextError: ``text`` holds nothing but blanks.
            RuleViolationError: ``text`` breaks a code rule and ``force`` is not set.
        """
        # One decision at a time, so that two answers cannot both find the review waiting.
        # The asyncio lock covers this process and the file lock covers other processes.
        lock_path = self.store.path.with_name("decide.lock")
        async with self._deciding, AsyncFileLock(lock_path):
            if (await self.get(review_id))["status"] != "awaiting_approval":
                raise NotWaitingError(review_id)
            if not approve:
                text = None
            elif text is not None:
                text = self._checked(text, force)
            await self.graph.ainvoke(
                Command(resume={"approve": approve, "text": text}), _config(review_id)
            )
            return await self.get(review_id)

    def _checked(self, text: str, force: bool) -> str:
        """Return the reviewer's wording if it may be written."""
        text = text.strip()
        if not text:
            raise EmptyTextError("the text is empty")
        broken = self.profile.lint(text)
        if broken and not force:
            problems = "; ".join(
                f"{f['rule']} {f['reason']} {f['evidence']}".strip() for f in broken
            )
            raise RuleViolationError(f"the text breaks: {problems}")
        return text

    async def get(self, review_id: str) -> dict[str, Any]:
        """Return the saved state of a review."""
        values = (await self.graph.aget_state(_config(review_id))).values
        if not values:
            raise UnknownReviewError(review_id)
        return {key: values[key] for key in VISIBLE if key in values}


@asynccontextmanager
async def open_reviews(directory: Path, model: ChatModel) -> AsyncIterator[Reviews]:
    """Open the reviews of a data directory with their checkpoints."""
    profile = Profile.load(directory)
    store = DocumentStore(directory)
    async with AsyncSqliteSaver.from_conn_string(str(directory / "checkpoints.sqlite")) as saver:
        yield Reviews(build_graph(profile, store, model, saver), store, profile)
