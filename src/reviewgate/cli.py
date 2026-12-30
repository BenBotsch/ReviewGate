"""Command line."""

import argparse
import asyncio
import json
import shutil
import uuid
from pathlib import Path
from typing import Any

import uvicorn
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

from reviewgate.api import create_app
from reviewgate.model import ChatModel, OllamaModel
from reviewgate.service import open_reviews


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="reviewgate", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".reviewgate"), help="data directory")
    parser.add_argument("--model", default="qwen3:8b", help="Ollama model")
    parser.add_argument("--trace", action="store_true", help="print OpenTelemetry spans")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="copy an example into the data directory").add_argument(
        "example", type=Path
    )
    commands.add_parser("review", help="review a document").add_argument("document_id")
    for name, text in (("show", "show a review"), ("resume", "continue after an error")):
        commands.add_parser(name, help=text).add_argument("review_id")
    commands.add_parser("approve", help="apply the proposed change").add_argument("review_id")
    commands.choices["approve"].add_argument("--text", help="apply your own wording instead")
    commands.add_parser("reject", help="discard the proposed change").add_argument("review_id")
    commands.add_parser("serve", help="run the API on 127.0.0.1:8000")
    return parser


async def _run(args: argparse.Namespace, model: ChatModel) -> dict[str, Any]:
    async with open_reviews(args.data, model) as reviews:
        if args.command == "review":
            review_id = uuid.uuid4().hex[:8]
            print(f"review {review_id}", flush=True)
            return await reviews.start(args.document_id, review_id)
        if args.command == "show":
            return await reviews.get(args.review_id)
        if args.command == "resume":
            return await reviews.resume(args.review_id)
        approve = args.command == "approve"
        return await reviews.decide(args.review_id, approve, getattr(args, "text", None))


def main(argv: list[str] | None = None) -> None:
    """Entry point."""
    args = _parser().parse_args(argv)
    if args.trace:
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        trace.set_tracer_provider(provider)
    if args.command == "init":
        args.data.mkdir(parents=True, exist_ok=True)
        for name in ("profile.json", "documents.json"):
            shutil.copy(args.example / name, args.data / name)
        print(f"copied {args.example} to {args.data}")
        return
    model = OllamaModel(args.model)
    if args.command == "serve":
        uvicorn.run(create_app(args.data, model), host="127.0.0.1", port=8000)
        return
    print(json.dumps(asyncio.run(_run(args, model)), indent=2))
