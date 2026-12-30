# Evaluation

Model `qwen3:8b`, 30 labelled requirements in `cases/requirements.json`.

| Checks | Precision | Recall | Found | False alarms | Missed | Clean left alone |
|---|---:|---:|---:|---:|---:|---:|
| code rules only | 100% | 40% | 10 | 0 | 15 | 10 of 10 |
| code rules and agent | 42% | 44% | 11 | 15 | 14 | 6 of 10 |

- Proposals: 16, of them still breaking a code rule: 0
- Proposals with a number the model made up (flagged to the reviewer): 10
- Reviews handed to a person without a proposal: 1
- Median seconds per review: 6.5

## Wrong results

| Case | Expected | Agent |
|---|---|---|
| C02 | - | R4, R5, R6 |
| C03 | - | R4 |
| C04 | - | R4 |
| C09 | R1, R4 | R1 |
| C10 | R4 | - |
| C12 | R2 | R2, R4 |
| C16 | R4 | - |
| C17 | R4 | - |
| C18 | R4 | - |
| C19 | R5 | R4 |
| C20 | R5 | - |
| C21 | R5 | - |
| C22 | R5 | - |
| C23 | R6 | R4, R5 |
| C25 | R6 | R4, R5 |
| C26 | R6 | R4, R5 |
| C27 | - | R4, R5 |
| C29 | R1, R2, R4 | R1, R2 |
| C30 | R1, R3, R4 | R1, R3 |
