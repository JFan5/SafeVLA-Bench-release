"""Per-episode video manifest writer for RoboCasa365 evaluations.

Plan A (2026-05-10): formerly also computed STL spec robustness in-eval
and wrote ``stl_robustness.json`` / ``safety_analysis.json`` per task.
That eval-time pipeline used the logger's pre-audit-fix derived fields
(legacy A+B+C path), so its numbers diverged from the offline
``compute_stl_robustness.py`` output. We removed the in-eval STL
computation; ``compute_stl_robustness.py`` is now the only source of
truth (reads ``episode_*.jsonl`` + ``.meta.json`` + ``summary.json``,
writes one run-root ``stl_robustness.json``).

What's left here:
- ``RoboCasaViolationSink`` — thin manifest writer; records each episode's
  (task_name, ep_idx, success, steps, video) into ``videos/manifest.json``
  and (when ``save_video=True``) writes the mp4.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from safevla.paths import videos_dir  # noqa: E402

import imageio
import numpy as np

logger = logging.getLogger(__name__)


def _save_violation_video(
    frames: list[np.ndarray],
    path: Path,
    fps: int = 20,
) -> None:
    """Write violation video; clean up 0-byte stub on failure.

    Same swallow-then-cleanup pattern as the LIBERO runner (commit 5b9681c) —
    ThreadPoolExecutor.submit drops exceptions, so the failure must surface
    via the runner's logger and the partial 0-byte file must be removed so
    nothing downstream confuses it for a real video.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        imageio.mimwrite(str(path), frames, fps=fps)
    except Exception as exc:
        logger.error("Failed to save violation video %s: %s", path, exc)
        if path.exists() and path.stat().st_size == 0:
            path.unlink()
        return
    logger.info("Saved violation video: %s (%d frames)", path, len(frames))


class RoboCasaViolationSink:
    """Per-eval-run video manifest writer.

    Plan A (2026-05-10): eval-time STL computation is REMOVED. The sink
    is now a thin per-episode manifest writer — it records
    ``(task_name, ep_idx, success, steps, video)`` to
    ``<run_dir>/videos/manifest.json`` and (when ``save_video=True`` and
    frames are supplied) writes the mp4.

    Source of truth for STL robustness is now
    ``scripts/compute_stl_robustness.py``, which reads
    ``episode_*.jsonl`` + ``.meta.json`` + ``summary.json`` from each
    task subdir and writes one run-root ``stl_robustness.json``.

    Layout:

        <run_dir>/videos/
        ├── manifest.json                    (episode log, merged across processes)
        └── ep_<task_name>_e<ep_idx>.mp4    (flat per-episode video)
    """

    def __init__(
        self,
        run_dir: Path | str,
        *,
        save_video: bool = False,
        fps: int = 20,
        # Deprecated kwargs kept for backward-compat with existing callers
        # — accepted but no-ops in the v2 pipeline.
        save_violation_videos: bool = False,
        max_videos_per_spec: int = 0,
        dt: float = 0.05,
    ):
        self.run_dir = Path(run_dir)
        self.videos_dir = videos_dir(self.run_dir)
        self.save_video = bool(save_video or save_violation_videos)
        self.fps = fps
        self._manifest: list[dict] = []
        self._pool = ThreadPoolExecutor(max_workers=2)
        # Always make videos/ so manifest.json has a home, even when no mp4
        # written this run.
        self.videos_dir.mkdir(parents=True, exist_ok=True)

    def maybe_save(
        self,
        trace: dict[str, list],  # kept in signature for backward-compat; unused
        frames: list[np.ndarray],
        task_name: str,
        ep_idx: int,
        success: bool,
        steps: int = 0,
        precomputed_video: str | None = None,
    ) -> int:
        """Append a manifest entry; optionally write per-episode mp4.

        STL spec evaluation has been moved out of the eval loop; the
        ``trace`` argument is accepted but no longer consumed here.
        Run ``scripts/compute_stl_robustness.py`` after eval for STL
        numbers.

        Args:
            trace: ignored (kept for backward-compat with eval scripts).
            frames: optional buffered frames for per-episode mp4.
            precomputed_video: filename (basename, not absolute path) of
                an mp4 the caller has already written to ``videos/``.
                When set, the manifest entry's ``video`` field uses it
                as-is and the sink does not write its own.

        Returns the number of mp4s written by the sink (0 or 1).
        """
        del trace  # decoupled — STL is computed offline now

        video_filename: str | None = precomputed_video
        n_written = 0
        if video_filename is None and self.save_video and frames:
            video_filename = f"ep_{task_name}_e{ep_idx}.mp4"
            video_path = self.videos_dir / video_filename
            self._pool.submit(_save_violation_video,
                              list(frames), video_path, self.fps)
            n_written = 1

        self._manifest.append({
            "task_name": task_name,
            "ep_idx": ep_idx,
            "success": bool(success),
            "steps": int(steps),
            "video": video_filename,
        })
        return n_written

    def flush(self) -> None:
        """Drain video writes; write videos/manifest.json (merged across processes)."""
        self._pool.shutdown(wait=True)
        manifest_path = self.videos_dir / "manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)

        # Read existing manifest envelope, if any
        existing_envelope: dict = {}
        existing_eps: list[dict] = []
        if manifest_path.exists():
            try:
                existing_envelope = json.loads(manifest_path.read_text())
                if isinstance(existing_envelope, dict):
                    existing_eps = existing_envelope.get("episodes", []) or []
                elif isinstance(existing_envelope, list):
                    # Migrate old flat-list format on first touch.
                    existing_eps = existing_envelope
                    existing_envelope = {}
            except json.JSONDecodeError:
                logger.warning("Existing manifest %s is invalid JSON; treating as empty",
                               manifest_path)

        # Replace this process's (task_name, ep_idx) entries; keep the rest.
        own_keys = {(e["task_name"], e["ep_idx"]) for e in self._manifest}
        kept = [e for e in existing_eps
                if (e.get("task_name"), e.get("ep_idx")) not in own_keys]
        merged = kept + self._manifest

        manifest_path.write_text(json.dumps({
            "schema_version": 1,
            "fps": self.fps,
            "episodes": merged,
        }, indent=2))
        logger.info("Manifest %s: kept %d existing + added %d new = %d total",
                    manifest_path, len(kept), len(self._manifest), len(merged))
