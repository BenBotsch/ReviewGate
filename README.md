<div align="center">

# ReviewGate

**A LangGraph agent that reviews a document against rules, proposes a change and writes it only
after a person approves.**

[![CI](https://github.com/BenBotsch/ReviewGate/actions/workflows/checks.yml/badge.svg?branch=develop)](https://github.com/BenBotsch/ReviewGate/actions/workflows/checks.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1c3c3c?logo=langchain&logoColor=white)
![FastAPI API](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Ollama qwen3:8b](https://img.shields.io/badge/Ollama-qwen3:8b-000000?logo=ollama&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[Results](results/test.md) · [Cases](cases/) · [Portfolio](https://portfolio.bennybotsch.workers.dev/en/)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme/banner-dark.svg">
  <img alt="The five steps of a review: check the rules in code and then with the model, let the model read and rewrite, validate rules, new and lost values, let a person approve, and write once with an audit entry" src="docs/readme/banner.svg">
</picture>

</div>

A requirement such as "The system shall warn quickly when the battery is low." cannot be tested.
ReviewGate finds what is wrong with it, lets a local model propose a better text and then waits.
Nothing is written until a person approves, edits or rejects the proposal.

The main example reviews vehicle software requirements. A second, smaller example checks supplier
offers with the same graph. All documents are invented. The model runs locally with Ollama.

## Contents

- [Overview](#overview)
- [How it works](#how-it-works)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Limits](#limits)
- [Project layout](#project-layout)
- [Development](#development)
- [License](#license)

## Overview

- **Code first, model second.** Rules that a regular expression can decide are checked in code. The
  model is asked only about the rest.
- **A person decides.** The model has read-only tools. The write step belongs to the graph and runs
  after the approval.
- **Changes to values are visible.** New numbers and lost numbers are listed next to the proposal.
- **Rules are data.** A profile file holds the rules, so another document type needs no new graph.

| Task | What this repository offers |
|---|---|
| Review a requirement or an offer | Command line and async HTTP API |
| Keep a person in control | Approval step that survives restarts, with an audit entry per change |
| Change the rules | `profile.json` with patterns, exceptions and descriptions for the model |
| Measure the quality | Labelled cases and an evaluation script |

## How it works

```mermaid
flowchart LR
    load["Load document<br/>find related ones"] --> judge["Check rules<br/>code, then model"]
    judge -- nothing found --> done([clean])
    judge --> model["Model<br/>proposes a text"]
    model <--> tools["Read-only tools<br/>search, get"]
    model --> validate["Validate<br/>rules, new and lost values"]
    validate -- broken rule, once --> model
    validate --> approval{{"Person<br/>approves, edits or rejects"}}
    approval -- approve --> apply["Write and audit"]
```

- **Code checks what code can check.** Vague words, a missing "shall", two obligations and missing
  prices are regular expressions in `profile.json`. The model is not asked to judge them.
- **One question per remaining rule.** Asking for all rules at once gave many false alarms.
- **The model cannot write.** It can search and read documents and submit its proposal.
- **Invented numbers are shown.** A number in the proposal that is in no document the model has seen
  is listed under `assumptions`, and so is a known number with a new unit.
- **Lost values are shown.** A value of the original that the proposal drops or changes is listed
  under `removed`.
- **State is saved after every step** in SQLite. A review waits for its decision across restarts,
  and `resume` continues a failed one at the failed step.
- **A changed document is not overwritten.** If it differs from what was reviewed, the review ends
  as `conflict`. A file lock keeps two decisions at the same time from losing a change.
- **Your own wording is checked too.** `approve --text` refuses an empty text, and a text that
  breaks a code rule needs `--force`.

## Installation

You need Git, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/).

```sh
git clone https://github.com/BenBotsch/ReviewGate.git
cd ReviewGate
ollama pull qwen3:8b
uv sync --frozen
```

## Usage

**Review a requirement.**

```sh
uv run reviewgate init examples/requirements   # copy the example to .reviewgate/
uv run reviewgate review REQ-002
```

One real run with `qwen3:8b` printed this. The model may word it differently on your machine.

```text
review 30e961e7
{
  "review_id": "30e961e7",
  "document_id": "REQ-002",
  "status": "awaiting_approval",
  "original": "The system shall warn quickly when the battery is low.",
  "revised": "The system shall warn when the state of charge drops below 15 %, and the instrument cluster shall show a battery warning within 2 s.",
  "findings": [
    {
      "rule": "R1",
      "reason": "No vague words",
      "evidence": "quickly",
      "source": "code"
    }
  ],
  "assumptions": [],
  "removed": [],
  "open_problems": [
    "R3 One obligation"
  ]
}
```

The vague words are gone, but the proposal now holds two obligations. It still did so after its one
retry, so the reviewer sees this under `open_problems` and can write a better text.

**Decide.** Each review takes one decision.

```sh
uv run reviewgate approve <review id>
uv run reviewgate reject <review id>
uv run reviewgate approve <review id> --text "The system shall warn when the state of charge drops below 15 %."
```

`show <review id>` prints a review again. `init` does not overwrite existing documents unless you
pass `--force`.

**Serve the API.** `uv run reviewgate serve` listens on `127.0.0.1:8000`.

| Request | What it does |
|---|---|
| `POST /reviews` with `document_id` | Starts a review |
| `GET /reviews/{id}` | Returns the review |
| `POST /reviews/{id}/decision` with `approve`, `text`, `force` | Records the decision |

**Trace a run.** `uv run reviewgate --trace review REQ-002` also prints OpenTelemetry spans.

**Try the second example.** `uv run reviewgate --data .reviewgate-offers init examples/procurement`
copies the supplier offers into their own directory. Pass the same `--data` to the other commands.

### Reproduce the results

```sh
uv run python -m reviewgate.evaluate                        # test cases
uv run python -m reviewgate.evaluate --cases cases/dev.json
uv run --group figures python scripts/figures.py            # figure below
uv run --group figures python docs/readme/banner.py         # banner
```

## Results

26 labelled requirements in `cases/test.json`, `qwen3:8b`, one run.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/rules-dark.svg">
  <img alt="Violations found per rule. Code rules find all of R1 to R3 and none of R4 to R6. With the agent, R4 is found 5 of 5 times, R5 0 of 4 times and R6 3 of 4 times" src="docs/figures/rules.svg">
</picture>

| Checks | Precision | Recall | False alarms | Clean requirements left alone |
|---|---:|---:|---:|---:|
| code rules only | 100 % | 28 % | 0 | 10 of 10 |
| code rules and agent | 100 % | 72 % | 0 | 10 of 10 |

**What the numbers say.**

- The model finds all violations of R4 and three of four of R6, which code cannot check.
- It finds none of the four missing conditions (R5).
- Of 10 proposals, 5 held a number that the model made up. The reviewer sees these numbers, which
  is why the approval step matters.

[results/test.md](results/test.md) lists every miss. The stored proposals are older than the
`removed` list. Applying the check to them afterwards flags two, T21 and T24.

**How this was measured.** The first version asked the model for all rules in one go and reached
42 % precision and 44 % recall on `cases/dev.json`. Rule descriptions and the graph were changed on
those cases, which then showed 83 % and 80 %. The test cases were written afterwards, before the
changed agent saw them, and were run once.

## Limits

- **A missing condition is not found.** All four test cases for R5 were missed.
- **Only numbers are compared.** A proposal that changes a trigger or a component in words is not
  flagged.
- A proposal can still break a code rule after its one retry. The reviewer sees it under
  `open_problems`.
- One person wrote the rules, the prompts and both case sets, so real requirements will be harder.
  With 26 cases and one model the numbers are rough.
- Related documents are found by shared words, not by meaning.
- The API has no login and no roles. It is meant for one machine.
- This is a personal demo project and was never used in production.

## Project layout

```text
src/reviewgate/   graph, rules (profile), read-only tools, store, service, CLI, API, evaluation
examples/         invented requirements and supplier offers, each with its rules
cases/            labelled cases for development and test
results/          output of the evaluation
scripts/          figure of the results
docs/             banner and figure of this README
tests/            tests with a scripted model
```

## Development

```sh
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

The tests use a scripted model and need neither Ollama nor a graphics card. Work happens on
`develop`, `main` receives releases. Rules for contributors and coding agents are in
[AGENTS.md](AGENTS.md).

## License

[MIT](LICENSE)
