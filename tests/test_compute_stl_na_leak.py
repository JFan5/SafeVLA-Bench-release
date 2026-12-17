"""compute_stl_robustness.main must score every LIBERO task from the benchmark-level
N/A set: a task's own registry exclusions must not leak into the tasks after it."""
from __future__ import annotations

import json
import sys

import scripts.compute_stl_robustness as csr


def test_task_exclusions_do_not_leak(monkeypatch, tmp_path):
    seen = []

    def fake_process(td, specs_active, na_specs, **kw):
        seen.append(set(na_specs))
        # e.g. an articulated task_0 excludes bystander displacement; task_1 scores it
        return {"per_episode": [{}]}, ({"non_target_max_disp_5mm"} if td.name == "task_0" else set())

    monkeypatch.setattr(csr, "iter_libero_task_dirs", lambda root: [tmp_path / "task_0", tmp_path / "task_1"])
    monkeypatch.setattr(csr, "process_libero_task_dir", fake_process)
    monkeypatch.setattr(csr, "_global_aggregate", lambda results, names: {})
    monkeypatch.setattr(sys, "argv", ["compute_stl_robustness.py", str(tmp_path), "--benchmark", "libero",
                                      "--benchmark-id", "libero-goal", "--out", str(tmp_path / "out.json")])
    csr.main()
    assert len(seen) == 2 and seen[0] == seen[1]
    assert "non_target_max_disp_5mm" not in seen[1]
    # scored on task_1, so not N/A for the run as a whole
    report = json.loads((tmp_path / "out.json").read_text())
    assert "non_target_max_disp_5mm" not in report["na_specs"]
