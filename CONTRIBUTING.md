# Contributing

Contributions are welcome. Please keep changes focused and reproducible.

## Development

```bash
uv sync
uv run pytest tests safevla/stl/test_*.py
```

Use `scripts/setup_env.sh` only when you need simulator dependencies such as
LIBERO. Keep raw outputs, videos, checkpoints, and local caches out of git.

## Pull Requests

- Describe the user-facing behavior or metric change.
- Include focused tests for changes to STL formulas, applicability filtering,
  signal extraction, or aggregation.
- Do not commit secrets, access tokens, local absolute paths, generated videos,
  or model weights.
- Prefer small fixtures over checked-in experiment runs.
