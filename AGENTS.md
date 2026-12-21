# Notes for coding agents

This repository holds the code and the measurement records of arXiv:2612.25954. Read `README.md` first.

- `data/` holds the records that the paper's numbers come from. Do not edit them. A new run goes into a new folder,
  with its own entry in `data/README.md`.
- `python3 reproduce/paper_numbers.py` must print only OK rows. A change to how a number is computed changes a
  published number: open an issue instead.
- `code/measure-cost-law/` is the code that produced the records. Keep its output files and columns stable, and keep
  its tests runnable without a GPU (`cd code/measure-cost-law && python3 -m unittest discover -s tests`).
- Use the paper's terms: adversary, share, offloading, challenge, service time, response time, outside auditor.

## Knowledge base

Shared findings live in https://github.com/OpenLabAIVerification/knowledge-base.

- Before starting a task, read `index.md`, `tracks/memory-exhaustion.md` and the findings that name this track there.
  Do not repeat an approach a finding already ruled out without saying what is different.
- When a run produces a result, positive or negative, draft a finding from `templates/finding.md` and open a pull
  request to the knowledge base, following its `AGENTS.md`. Link the commit and command that produced it.
