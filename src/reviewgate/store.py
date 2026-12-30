"""Documents on disk and the audit log."""

import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

from filelock import FileLock

WORD = re.compile(r"[a-z]{3,}")
STOPWORDS = frozenset({"the", "shall", "and", "for", "when", "with", "system", "that", "than"})


class UnknownDocumentError(KeyError):
    """No document has this id."""


class ConflictError(RuntimeError):
    """The document changed after it was reviewed."""


def digest(text: str) -> str:
    """Return the SHA-256 of a document text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def words(text: str) -> set[str]:
    """Return the words of a text that are useful for search."""
    return set(WORD.findall(text.lower())) - STOPWORDS


class DocumentStore:
    """Documents in ``documents.json`` with an append-only ``audit.jsonl`` next to it.

    Every access holds ``store.lock``, so the command line and the API can share a directory.
    """

    def __init__(self, directory: Path) -> None:
        self.path = directory / "documents.json"
        self.audit_path = directory / "audit.jsonl"
        self.lock = FileLock(directory / "store.lock")

    def all(self) -> dict[str, str]:
        """Return every document as id to text."""
        with self.lock:
            documents: dict[str, str] = json.loads(self.path.read_text(encoding="utf-8"))
        return documents

    def get(self, document_id: str) -> str:
        """Return the text of one document."""
        try:
            return self.all()[document_id]
        except KeyError:
            raise UnknownDocumentError(document_id) from None

    def search(self, query: str, exclude: str = "", limit: int = 3) -> list[dict[str, str]]:
        """Return the documents that share the most words with the query."""
        wanted = words(query)
        scored = sorted(
            (
                (len(wanted & words(text)), document_id, text)
                for document_id, text in self.all().items()
                if document_id != exclude
            ),
            key=lambda item: (-item[0], item[1]),
        )
        return [{"id": i, "text": text} for score, i, text in scored[:limit] if score]

    def replace(self, document_id: str, text: str, expected: str, review_id: str) -> None:
        """Write a new text if the document still has the reviewed content.

        Calling this twice for one review writes once, so a resumed run is safe.

        Args:
            document_id: Document to change.
            text: New text.
            expected: SHA-256 of the text that was reviewed.
            review_id: Review that the change belongs to.

        Raises:
            ConflictError: The document changed in the meantime.
        """
        with self.lock:
            documents = self.all()
            old = self.get(document_id)
            if old != text:
                if digest(old) != expected:
                    raise ConflictError(document_id)
                documents[document_id] = text
                temporary = self.path.with_suffix(".tmp")
                temporary.write_text(json.dumps(documents, indent=2) + "\n", encoding="utf-8")
                os.replace(temporary, self.path)
            if not any(entry["review_id"] == review_id for entry in self.audit()):
                entry = {
                    "time": datetime.now(UTC).isoformat(),
                    "review_id": review_id,
                    "document_id": document_id,
                    "old_sha256": expected,
                    "new_sha256": digest(text),
                }
                with self.audit_path.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(entry) + "\n")

    def audit(self) -> list[dict[str, str]]:
        """Return all audit entries."""
        with self.lock:
            if not self.audit_path.exists():
                return []
            lines = self.audit_path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]
