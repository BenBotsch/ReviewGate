"""The tools a model may call.

There is deliberately no tool that writes. A change is applied by the graph after a person approved
it, so a model cannot talk its way past the approval.
"""

from typing import Any

from reviewgate.store import DocumentStore, UnknownDocumentError


def _tool(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
            },
        },
    }


_TEXT = {"type": "string"}

TOOLS: list[dict[str, Any]] = [
    _tool("search_documents", "Find related documents by words.", {"query": _TEXT}),
    _tool("get_document", "Read one document by its id.", {"document_id": _TEXT}),
    _tool(
        "submit_review",
        "Finish the review. With nothing wrong, pass no findings and the unchanged text.",
        {
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"rule": _TEXT, "reason": _TEXT, "evidence": _TEXT},
                    "required": ["rule", "reason"],
                },
            },
            "revised_text": _TEXT,
        },
    ),
]


def run_read_tool(
    name: str, arguments: dict[str, Any], store: DocumentStore, current: str
) -> tuple[Any, list[str]]:
    """Run a read-only tool.

    Args:
        name: Tool the model asked for.
        arguments: Arguments the model sent.
        store: Documents to read from.
        current: Id of the document under review.

    Returns:
        The result for the model and the texts it has now seen.
    """
    if name == "search_documents":
        found = store.search(str(arguments.get("query", "")), exclude=current)
        return found, [item["text"] for item in found]
    if name == "get_document":
        try:
            text = store.get(str(arguments.get("document_id", "")))
        except UnknownDocumentError:
            return {"error": "no such document"}, []
        return {"text": text}, [text]
    return {"error": f"tool {name!r} is not allowed"}, []
