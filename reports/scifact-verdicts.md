# Verdict accuracy: hybrid-20261129-111747

- dataset: scifact
- questions: 300, with a gold label: 300
- answers with a parsed verdict: 300
- **accuracy: 0.723**

| gold \ predicted | SUPPORT | CONTRADICT | NOINFO |
|---|---:|---:|---:|
| SUPPORT | 84 | 9 | 31 |
| CONTRADICT | 2 | 45 | 17 |
| NOINFO | 12 | 12 | 88 |

Unparsed answers are excluded from the matrix and counted above.
