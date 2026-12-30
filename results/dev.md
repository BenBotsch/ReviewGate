# Evaluation

Model `qwen3:8b`, 30 labelled requirements in `cases/dev.json`.

| Checks | Precision | Recall | Found | False alarms | Missed | Clean left alone |
|---|---:|---:|---:|---:|---:|---:|
| code rules only | 100% | 40% | 10 | 0 | 15 | 10 of 10 |
| code rules and agent | 83% | 80% | 20 | 4 | 5 | 9 of 10 |

- Proposals: 11, of them still breaking a code rule: 2
- Proposals with a number the model made up (flagged to the reviewer): 6
- Reviews handed to a person without a proposal: 5
- Median seconds per review: 11.5

## Wrong results

| Case | Expected | Agent |
|---|---|---|
| C10 | R4 | R4, R5 |
| C18 | R4 | - |
| C19 | R5 | - |
| C20 | R5 | - |
| C21 | R5 | - |
| C22 | R5 | - |
| C25 | R6 | R5, R6 |
| C27 | - | R6 |
| C30 | R1, R3, R4 | R1, R3, R4, R5 |
