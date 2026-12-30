import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from reviewgate.api import create_app
from reviewgate.evaluate import score
from reviewgate.profile import Profile, new_numbers
from reviewgate.service import NotWaitingError, open_reviews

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
