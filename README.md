# ReviewGate

**A LangGraph agent that reviews a document against rules, proposes a change and writes it only
after a person approves.**

The main example reviews vehicle software requirements such as "The system shall warn quickly when
the battery is low." A second, smaller example checks supplier offers with the same graph. All
documents are invented. The model runs locally with Ollama.

## How it works

```mermaid
flowchart LR
    load["Load document<br/>find related ones"] --> judge["Check rules<br/>code, then model"]
    judge -- nothing found --> done([clean])
    judge --> model["Model<br/>proposes a text"]
    model <--> tools["Read-only tools<br/>search, get"]
    model --> validate["Validate<br/>rules, new numbers"]
    validate -- broken rule, once --> model
    validate --> approval{{"Person<br/>approves, edits or rejects"}}
    approval -- approve --> apply["Write and audit"]
```

- **Code checks what code can check.** Vague words, a missing "shall", two obligations and missing
  prices are regular expressions in `profile.json`. The model is not asked about them.
- **One question per remaining rule.** Asking for all rules at once gave many false alarms.
- **The model cannot write.** Its tools only read. The write step belongs to the graph and runs
  after the approval.
- **Invented numbers are shown.** A number in the proposal that is in no document the model has seen
  is listed as an assumption, and so is a known number with a new unit.
- **Lost values are shown.** A value of the original that the proposal drops or changes is listed
  under `removed`.
- **State is saved after every step** in SQLite. A review waits for its decision across restarts,
  and `resume` continues a failed one at the failed step.
- **A changed document is not overwritten.** If it differs from what was reviewed, the review ends
  as `conflict`. A file lock keeps two decisions at the same time from losing a change.
- **Your own wording is checked too.** `approve --text` refuses an empty text, and a text that
  breaks a code rule needs `--force`.

## Run it

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/).

```sh
ollama pull qwen3:8b
uv sync --frozen
uv run reviewgate init examples/requirements   # copy the example to .reviewgate/
uv run reviewgate review REQ-002               # prints the review id and the proposal
uv run reviewgate approve <review id>          # or: reject, approve --text "..."
```

`init` does not overwrite existing documents unless you pass `--force`.

`--trace` before the command prints OpenTelemetry spans. `uv run reviewgate serve` starts the async
API on `127.0.0.1:8000` with `POST /reviews`, `GET /reviews/{id}` and
`POST /reviews/{id}/decision`. The decision takes `approve`, `text` and `force`.

## Results

26 labelled requirements in `cases/test.json`, `qwen3:8b`, one run.

| Checks | Precision | Recall | False alarms | Clean requirements left alone |
|---|---:|---:|---:|---:|
| code rules only | 100 % | 28 % | 0 | 10 of 10 |
| code rules and agent | 100 % | 72 % | 0 | 10 of 10 |

[results/test.md](results/test.md) lists every miss.

**How this was measured.** The first version asked the model for all rules in one go and reached
42 % precision and 44 % recall on `cases/dev.json`. Rule descriptions and the graph were changed on
those cases, which then showed 83 % and 80 %. The test cases were written afterwards, before the
changed agent saw them, and were run once.

```sh
uv run python -m reviewgate.evaluate                        # test cases
uv run python -m reviewgate.evaluate --cases cases/dev.json
```

## Limits

- **A missing trigger is not found.** All four test cases for this rule were missed.
- A proposal can still break a code rule after its one retry. The reviewer sees it under
  `open_problems`.
- One person wrote the rules, the prompts and both case sets, so real requirements will be harder.
  With 26 cases and one model the numbers are rough.
- Related documents are found by shared words, not by meaning.
- The API has no login and no roles. It is meant for one machine.
- This is a personal demo project and was never used in production.

## Development

```sh
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

The tests use a scripted model and need neither Ollama nor a graphics card.

## License

[MIT](LICENSE)
