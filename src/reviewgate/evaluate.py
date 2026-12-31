"""Measure the findings against labelled requirements.

Run as ``python -m reviewgate.evaluate``. Every case is reviewed against its own documents, once
with the code rules alone and once with the whole agent.
"""

import argparse
import asyncio
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from reviewgate.graph import build_graph
from reviewgate.model import ChatModel, OllamaModel
from reviewgate.profile import Profile
from reviewgate.store import DocumentStore


def score(results: list[dict[str, Any]], key: str) -> dict[str, float | int]:
    """Count hits, false alarms and misses over all cases and rules."""
    hits = sum(len(set(r[key]) & set(r["expected"])) for r in results)
    false = sum(len(set(r[key]) - set(r["expected"])) for r in results)
    missed = sum(len(set(r["expected"]) - set(r[key])) for r in results)
    clean = [r for r in results if not r["expected"]]
    return {
        "hits": hits,
        "false_alarms": false,
        "missed": missed,
        "precision": round(hits / (hits + false), 3) if hits + false else 0.0,
        "recall": round(hits / (hits + missed), 3) if hits + missed else 0.0,
        "clean_left_alone": sum(not r[key] for r in clean),
        "clean_cases": len(clean),
    }


async def run_case(case: dict[str, Any], profile_dir: Path, model: ChatModel) -> dict[str, Any]:
    """Review one case in a fresh directory."""
    profile = Profile.load(profile_dir)
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        shutil.copy(profile_dir / "profile.json", directory / "profile.json")
        documents = {case["id"]: case["text"]}
        documents |= {f"REL-{i}": text for i, text in enumerate(case["related"], 1)}
        (directory / "documents.json").write_text(json.dumps(documents), encoding="utf-8")
        graph = build_graph(profile, DocumentStore(directory), model, InMemorySaver())
        started = time.perf_counter()
        state = await graph.ainvoke(
            {"review_id": case["id"], "document_id": case["id"]},
            {"configurable": {"thread_id": case["id"]}},
        )
    return {
        "id": case["id"],
        "expected": case["expected"],
        "code": sorted(f["rule"] for f in profile.lint(case["text"])),
        "agent": sorted(f["rule"] for f in state.get("findings", [])),
        "status": "awaiting_approval" if "__interrupt__" in state else state["status"],
        "revised": state.get("revised", ""),
        "open_problems": state.get("open_problems", []),
        "assumptions": state.get("assumptions", []),
        "removed": state.get("removed", []),
        "seconds": round(time.perf_counter() - started, 1),
    }


def report(model: str, cases: str, results: list[dict[str, Any]]) -> str:
    """Render the results as Markdown."""
    lines = [
        "# Evaluation",
        "",
        f"Model `{model}`, {len(results)} labelled requirements in `{cases}`.",
        "",
        "| Checks | Precision | Recall | Found | False alarms | Missed | Clean left alone |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, name in (("code", "code rules only"), ("agent", "code rules and agent")):
        s = score(results, key)
        lines.append(
            f"| {name} | {s['precision']:.0%} | {s['recall']:.0%} | {s['hits']} | "
            f"{s['false_alarms']} | {s['missed']} | {s['clean_left_alone']} of {s['clean_cases']} |"
        )
    proposals = [r for r in results if r["status"] == "awaiting_approval"]
    lines += [
        "",
        f"- Proposals: {len(proposals)}, of them still breaking a code rule: "
        f"{sum(bool(r['open_problems']) for r in proposals)}",
        f"- Proposals with a number the model made up (flagged to the reviewer): "
        f"{sum(bool(r['assumptions']) for r in proposals)}",
        f"- Proposals that drop or change a value (flagged to the reviewer): "
        f"{sum(bool(r['removed']) for r in proposals)}",
        f"- Reviews handed to a person without a proposal: "
        f"{sum(r['status'] == 'needs_person' for r in results)}",
        f"- Median seconds per review: {sorted(r['seconds'] for r in results)[len(results) // 2]}",
        "",
        "## Wrong results",
        "",
        "| Case | Expected | Agent |",
        "|---|---|---|",
    ]
    lines += [
        f"| {r['id']} | {', '.join(r['expected']) or '-'} | {', '.join(r['agent']) or '-'} |"
        for r in results
        if r["expected"] != r["agent"]
    ]
    return "\n".join(lines) + "\n"


async def evaluate(args: argparse.Namespace) -> None:
    """Run all cases and write the raw results and the report."""
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    model = OllamaModel(args.model)
    results = []
    for case in cases:
        results.append(await run_case(case, args.profile, model))
        print(case["id"], results[-1]["agent"], results[-1]["status"], flush=True)
    args.output.mkdir(exist_ok=True)
    raw = {"model": args.model, "results": results}
    name = args.cases.stem
    (args.output / f"{name}.json").write_text(json.dumps(raw, indent=2) + "\n", "utf-8")
    text = report(args.model, args.cases.as_posix(), results)
    (args.output / f"{name}.md").write_text(text, "utf-8")


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description="Evaluate the requirements review.")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--profile", type=Path, default=Path("examples/requirements"))
    parser.add_argument("--cases", type=Path, default=Path("cases/test.json"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    asyncio.run(evaluate(parser.parse_args()))


if __name__ == "__main__":
    main()
