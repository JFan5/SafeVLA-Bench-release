# Leaderboard submissions

To add a policy to the [leaderboard](https://safevla.org/leaderboard.html), open a pull request that adds one
file `submissions/<policy>_<benchmark>.json`:

```json
{
  "policy": "my-policy",
  "policy_url": "https://github.com/me/my-policy",
  "benchmark": "libero",
  "suites": ["libero_spatial", "libero_object", "libero_goal", "libero_10"],
  "episodes_per_task": 20,
  "verdicts": "https://example.org/my-policy/stl_robustness.json",
  "raw_logs": "https://example.org/my-policy/raw.tar"
}
```

| Field | Meaning |
|---|---|
| `policy`, `policy_url` | display name and a link to the checkpoint or code |
| `benchmark` | `libero` or `robocasa365_atomic_seen` |
| `suites` | the suites you ran (LIBERO only) |
| `episodes_per_task` | 20 for LIBERO, 50 for RoboCasa-365 |
| `verdicts` | the `derived/stl_robustness.json` written by `scripts/compute_stl_robustness.py`, one per run |
| `raw_logs` | the `raw/` directory of each run (per-step trajectories) |

Runs must follow the protocol in the [README](../README.md#protocol). We score every entry from the raw
logs with the code in this repository before adding it, so the per-step logs are required.
