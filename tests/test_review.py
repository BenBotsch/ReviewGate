import asyncio
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from reviewgate.api import create_app
from reviewgate.cli import main as cli
from reviewgate.evaluate import score
from reviewgate.profile import Profile, new_numbers, removed_values
from reviewgate.service import (
    EmptyTextError,
    NotWaitingError,
    RuleViolationError,
    open_reviews,
)
from reviewgate.store import DocumentStore, digest

EXAMPLES = Path(__file__).parents[1] / "examples"
GOOD = (
    "When the state of charge drops below 15 %, the instrument cluster shall show "
    "a battery warning within 2 s."
)


def call(name: str, **arguments: Any) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
    }


def submit(text: str = GOOD, *rules: str) -> dict[str, Any]:
    findings = [{"rule": rule, "reason": "because"} for rule in rules]
    return call("submit_review", findings=findings, revised_text=text)


class Scripted:
    """A model that replays fixed answers. An exception in the list is raised.

    ``violated`` names the titles of the judged rules that it reports.
    """

    def __init__(self, *answers: Any, violated: tuple[str, ...] = ()) -> None:
        self.answers = list(answers)
        self.violated = violated
        self.seen: list[list[dict[str, Any]]] = []

    async def judge(self, system: str, question: str) -> dict[str, Any]:
        return {"reason": "because", "violated": any(t in system for t in self.violated)}

    async def chat(self, messages: list[dict[str, Any]], tools: Any) -> dict[str, Any]:
        self.seen.append(messages)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def data(tmp_path: Path) -> Path:
    for name in ("profile.json", "documents.json"):
        shutil.copy(EXAMPLES / "requirements" / name, tmp_path / name)
    return tmp_path


def documents(data: Path) -> dict[str, str]:
    return json.loads((data / "documents.json").read_text(encoding="utf-8"))


def run(data: Path, model: Scripted, steps: Any) -> Any:
    async def main() -> Any:
        async with open_reviews(data, model) as reviews:
            return await steps(reviews)

    return asyncio.run(main())


def start(document_id: str = "REQ-002") -> Any:
    return lambda reviews: reviews.start(document_id, "r1")


def test_nothing_is_written_before_approval(data: Path) -> None:
    before = documents(data)
    review = run(data, Scripted(submit()), start())
    assert review["status"] == "awaiting_approval"
    assert documents(data) == before


def test_approval_writes_once_and_survives_a_restart(data: Path) -> None:
    run(data, Scripted(submit()), start())
    review = run(data, Scripted(), lambda r: r.decide("r1", True))
    assert review["status"] == "applied"
    assert documents(data)["REQ-002"] == GOOD
    assert len((data / "audit.jsonl").read_text().splitlines()) == 1
    with pytest.raises(NotWaitingError):
        run(data, Scripted(), lambda r: r.decide("r1", True))


def test_the_reviewer_may_change_the_wording(data: Path) -> None:
    run(data, Scripted(submit()), start())
    run(data, Scripted(), lambda r: r.decide("r1", True, "My own text shall win."))
    assert documents(data)["REQ-002"] == "My own text shall win."


def test_rejection_writes_nothing(data: Path) -> None:
    before = documents(data)
    run(data, Scripted(submit()), start())
    review = run(data, Scripted(), lambda r: r.decide("r1", False))
    assert review["status"] == "rejected"
    assert documents(data) == before


def test_a_changed_document_is_not_overwritten(data: Path) -> None:
    run(data, Scripted(submit()), start())
    changed = documents(data) | {"REQ-002": "Someone else edited this."}
    (data / "documents.json").write_text(json.dumps(changed))
    review = run(data, Scripted(), lambda r: r.decide("r1", True))
    assert review["status"] == "conflict"
    assert documents(data)["REQ-002"] == "Someone else edited this."


def test_model_has_no_way_to_write(data: Path) -> None:
    before = documents(data)
    model = Scripted(call("write_document", document_id="REQ-002", text="x"), submit())
    run(data, model, start())
    assert "not allowed" in model.seen[1][-1]["content"]
    assert documents(data) == before


def test_numbers_from_read_documents_are_not_assumptions(data: Path) -> None:
    model = Scripted(call("get_document", document_id="REQ-001"), submit())
    assert run(data, model, start())["assumptions"] == []


def test_invented_numbers_are_flagged(data: Path) -> None:
    model = Scripted(submit("When it drops below 12 %, the system shall warn within 2 s."))
    assert run(data, model, start())["assumptions"] == ["12"]


def test_judged_rules_are_added_to_the_code_findings(data: Path) -> None:
    model = Scripted(submit(GOOD, "R3"), violated=("Measurable",))
    review = run(data, model, start())
    assert [f["rule"] for f in review["findings"]] == ["R1", "R4"]


def test_a_bad_proposal_is_sent_back_once(data: Path) -> None:
    model = Scripted(submit("It shall warn quickly."), submit("It shall warn fast."))
    review = run(data, model, start())
    assert len(model.seen) == 2
    assert review["status"] == "awaiting_approval"
    assert review["open_problems"] == ["R1 No vague words"]


def test_a_clean_document_needs_no_decision(data: Path) -> None:
    model = Scripted()
    assert run(data, model, start("REQ-001"))["status"] == "clean"
    assert model.seen == []


def test_a_model_that_never_finishes_is_stopped(data: Path) -> None:
    answers = [call("search_documents", query="battery")] * 6
    assert run(data, Scripted(*answers), start())["status"] == "needs_person"


def test_temporary_model_errors_are_retried(data: Path) -> None:
    model = Scripted(httpx.ConnectError("down"), submit())
    assert run(data, model, start())["status"] == "awaiting_approval"


def test_a_failed_review_resumes_at_the_failed_step(data: Path) -> None:
    broken = Scripted(call("get_document", document_id="REQ-001"), RuntimeError("crash"))
    with pytest.raises(RuntimeError):
        run(data, broken, start())
    model = Scripted(submit())
    review = run(data, model, lambda r: r.resume("r1"))
    assert review["status"] == "awaiting_approval"
    assert model.seen[0][-1]["role"] == "tool"


def test_the_second_profile_uses_the_same_graph(tmp_path: Path) -> None:
    for name in ("profile.json", "documents.json"):
        shutil.copy(EXAMPLES / "procurement" / name, tmp_path / name)
    better = "We offer 50 cable sets for 900 EUR, delivery in 2 weeks, payment after 30 days."
    review = run(tmp_path, Scripted(submit(better), violated=("Payment term",)), start("OFF-002"))
    assert [f["rule"] for f in review["findings"]] == ["P1", "P2", "P3"]
    assert "900" in review["assumptions"]


def test_api_review_and_decision(data: Path) -> None:
    with TestClient(create_app(data, Scripted(submit()))) as client:
        review = client.post("/reviews", json={"document_id": "REQ-002"}).json()
        url = f"/reviews/{review['review_id']}"
        assert client.get(url).json()["status"] == "awaiting_approval"
        assert client.post(f"{url}/decision", json={"approve": True}).json()["status"] == "applied"
        assert client.post(f"{url}/decision", json={"approve": True}).status_code == 409
        assert client.get("/reviews/nope").status_code == 404
        assert client.post("/reviews", json={"document_id": "nope"}).status_code == 404


def test_lint_and_new_numbers() -> None:
    profile = Profile.load(EXAMPLES / "requirements")
    assert [f["rule"] for f in profile.lint("It should be easy.")] == ["R1", "R2"]
    assert new_numbers("within 2 s and 5 s", ["within 2 s"]) == ["5"]


def test_score_counts_false_alarms_and_misses() -> None:
    results = [{"expected": ["R1", "R2"], "agent": ["R1", "R3"]}, {"expected": [], "agent": []}]
    found = score(results, "agent")
    assert (found["hits"], found["false_alarms"], found["missed"]) == (1, 1, 1)
    assert found["clean_left_alone"] == 1


@pytest.mark.parametrize("text", ["", "   "])
def test_an_empty_wording_does_not_apply_the_proposal(data: Path, text: str) -> None:
    before = documents(data)
    run(data, Scripted(submit()), start())
    with pytest.raises(EmptyTextError):
        run(data, Scripted(), lambda r: r.decide("r1", True, text))
    assert documents(data) == before
    assert run(data, Scripted(), lambda r: r.get("r1"))["status"] == "awaiting_approval"


def test_a_wording_that_breaks_a_rule_needs_force(data: Path) -> None:
    before = documents(data)
    run(data, Scripted(submit()), start())
    with pytest.raises(RuleViolationError, match="R1"):
        run(data, Scripted(), lambda r: r.decide("r1", True, "It shall warn fast."))
    assert documents(data) == before
    review = run(data, Scripted(), lambda r: r.decide("r1", True, "It shall warn fast.", True))
    assert review["status"] == "applied"
    assert review["open_problems"] == ["R1 No vague words"]
    assert documents(data)["REQ-002"] == "It shall warn fast."


def test_api_refuses_an_unusable_wording(data: Path) -> None:
    with TestClient(create_app(data, Scripted(submit()))) as client:
        review = client.post("/reviews", json={"document_id": "REQ-002"}).json()
        url = f"/reviews/{review['review_id']}/decision"
        assert client.post(url, json={"approve": True, "text": ""}).status_code == 422
        body = {"approve": True, "text": "It shall warn fast."}
        assert client.post(url, json=body).status_code == 422
        assert client.post(url, json=body | {"force": True}).json()["status"] == "applied"


def test_parallel_approvals_keep_both_changes(data: Path) -> None:
    original = (data / "documents.json").read_text(encoding="utf-8")

    async def steps(reviews: Any) -> None:
        for number in range(10):
            (data / "documents.json").write_text(original, encoding="utf-8")
            first, second = f"a{number}", f"b{number}"
            await reviews.start("REQ-002", first)
            await reviews.start("REQ-004", second)
            one, two = f"One shall be {number}.", f"Two shall be {number}."
            results = await asyncio.gather(
                reviews.decide(first, True, one), reviews.decide(second, True, two)
            )
            assert [r["status"] for r in results] == ["applied", "applied"]
            assert documents(data)["REQ-002"] == one
            assert documents(data)["REQ-004"] == two

    run(data, Scripted(*[submit("The cluster shall warn within 2 s.")] * 20), steps)


def test_parallel_writes_to_the_store_lose_nothing(data: Path) -> None:
    store = DocumentStore(data)
    before = store.all()

    def write(document_id: str) -> None:
        store.replace(document_id, f"new {document_id}", digest(before[document_id]), document_id)

    with ThreadPoolExecutor(len(before)) as pool:
        list(pool.map(write, before))
    assert store.all() == {document_id: f"new {document_id}" for document_id in before}
    assert len(store.audit()) == len(before)


def test_one_review_takes_only_one_decision(data: Path) -> None:
    async def steps(reviews: Any) -> list[Any]:
        await reviews.start("REQ-002", "r1")
        return await asyncio.gather(
            reviews.decide("r1", True), reviews.decide("r1", False), return_exceptions=True
        )

    first, second = run(data, Scripted(submit()), steps)
    assert first["status"] == "applied"
    assert isinstance(second, NotWaitingError)


def test_init_keeps_changed_documents_unless_forced(tmp_path: Path) -> None:
    arguments = ["--data", str(tmp_path), "init", str(EXAMPLES / "requirements")]
    cli(arguments)
    (tmp_path / "documents.json").write_text('{"REQ-002": "changed"}', encoding="utf-8")
    with pytest.raises(SystemExit, match="--force"):
        cli(arguments)
    assert documents(tmp_path) == {"REQ-002": "changed"}
    cli([*arguments, "--force"])
    assert documents(tmp_path)["REQ-002"] != "changed"


def test_technical_terms_are_not_vague_words() -> None:
    profile = Profile.load(EXAMPLES / "requirements")
    text = "The high-voltage relay shall open when the High Beam is on."
    assert profile.lint(text) == []
    assert profile.lint("The high beam shall be high.")[0]["evidence"] == "high"


@pytest.mark.parametrize(
    ("revised", "known", "new"),
    [
        ("within 2.0 s", "within 2 s", []),
        ("within 2 seconds", "within 2 s", []),
        ("costs 1,840 EUR", "costs 1840 EUR", []),
        ("costs 1,000 EUR", "1 offer, 000", ["1,000"]),
        ("within 2 ms", "within 2 s", ["2 ms"]),
        ("within 2 s", "2 doors", ["2 s"]),
    ],
)
def test_numbers_are_compared_by_value_and_unit(revised: str, known: str, new: list[str]) -> None:
    assert new_numbers(revised, [known]) == new


@pytest.mark.parametrize(
    ("original", "revised", "removed"),
    [
        ("warn within 2 s", "warn within 2.0 seconds", []),
        ("warn within 2 s", "warn", ["2 s"]),
        ("warn within 2 s", "warn within 300 ms", ["2 s"]),
        ("warn within 2 s", "warn 2 times", ["2 s"]),
        ("keep 10 profiles", "keep 10 s", []),
        ("below 400 lux within 2 s", "below 400 lux", ["2 s"]),
    ],
)
def test_lost_values_are_found(original: str, revised: str, removed: list[str]) -> None:
    assert removed_values(original, revised) == removed


def test_a_dropped_value_is_flagged_until_the_wording_keeps_it(data: Path) -> None:
    changed = documents(data) | {"REQ-002": "The system shall warn quickly within 2 s."}
    (data / "documents.json").write_text(json.dumps(changed), encoding="utf-8")
    proposal = "When the charge drops, the system shall warn within 300 ms."
    review = run(data, Scripted(submit(proposal)), start())
    assert review["removed"] == ["2 s"]
    own = "The system shall warn within 2 s."
    assert run(data, Scripted(), lambda r: r.decide("r1", True, own))["removed"] == []
