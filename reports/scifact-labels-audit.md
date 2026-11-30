# SciFact label provenance audit

- claims_dev rows: 300
- distinct claim texts: 300, with conflicting labels: 0
- questions: 300, without a gold label: 0
- questions with a gold document missing from the corpus: 0
- repeated question texts: 0
- label distribution: {'NOINFO': 112, 'SUPPORT': 124, 'CONTRADICT': 64}

Join is by normalised claim text; the audit fails if any text maps to two labels.
