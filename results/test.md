# Evaluation

Model `qwen3:8b`, 26 labelled requirements in `cases/test.json`.

| Checks | Precision | Recall | Found | False alarms | Missed | Clean left alone |
|---|---:|---:|---:|---:|---:|---:|
| code rules only | 100% | 28% | 5 | 0 | 13 | 10 of 10 |
| code rules and agent | 100% | 72% | 13 | 0 | 5 | 10 of 10 |

- Proposals: 10, of them still breaking a code rule: 0
- Proposals with a number the model made up (flagged to the reviewer): 5
- Reviews handed to a person without a proposal: 1
- Median seconds per review: 9.8

## Wrong results

| Case | Expected | Agent |
|---|---|---|
| T17 | R5 | - |
| T18 | R5 | - |
| T19 | R5 | - |
| T20 | R5 | - |
| T23 | R6 | - |
