# Code as Search

Research project on integrating search functions into language models — treating
search (both external tool/web search and dense retrieval) as a callable function
the LM can invoke during generation.

## Environment

Uses `uv`. The env `cas` lives at `/vol/tmp/goldejon/.uv/envs/cas` (Python 3.11).

```bash
uva cas          # activate
uvdeact          # deactivate
```

Installed: `torch` (cu130), `transformers`, `datasets`.

## Directions

- **Web/tool search**: LM calls an external search function mid-generation (agentic tool-use).
- **Dense retrieval as a search tool**: embedding-based retrieval exposed to the LM as a callable search function.

## Layout

```
src/cas/          # package code
scripts/          # entry points / experiments
smoke_test.py     # validates env + a tiny end-to-end path
```

## Smoke test

```bash
uva cas && python smoke_test.py
```
