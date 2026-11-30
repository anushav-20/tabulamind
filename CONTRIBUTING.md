# Contributing to TabulaMind

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only is enough
pip install -e ".[all]"
make check            # ruff + pytest, the same as CI
```

## Ground rules

- **Every claim in the README comes from a script in `scripts/`.** If you change behaviour that affects a reported number, re-run the script and update `docs/results/`.
- **Report negative results.** A method that does not beat the baseline is a finding, not something to hide.
- **No fabricated numbers.** If something cannot run in your environment (e.g. weights that need network access), the code must say so explicitly instead of silently skipping it.
- **Seeds are explicit.** Anything stochastic takes a `seed` argument.
- **Tests check behaviour, not just shapes.** Prefer property tests (invariances, conservation laws, known limits) over snapshots.

## Conventions

- Style: `ruff` (line length 140). Type hints on public functions; short docstrings that say *what the maths is* and cite the paper where relevant.
- Modules are small and single-purpose; research code in `scripts/` only *calls* library code.
- New experiments: add a function to the research module, a section to `docs/results/RESULTS.md` (generated, not hand-edited), and a test for the library code it uses.
- Record non-obvious decisions in `docs/DECISIONS.md` (append new ADRs; never rewrite old ones).

## Pull request checklist

- [ ] `make check` passes
- [ ] New logic has tests, including an edge case
- [ ] Results regenerated if numbers changed (and the README table updated)
- [ ] No notebooks outputs, checkpoints over 5 MB, or secrets committed
- [ ] Docs updated if behaviour or architecture changed
