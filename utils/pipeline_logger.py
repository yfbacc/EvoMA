"""Pipeline-level timing and debug logging utilities.

Provides:
- ``PipelineTimer``  — records wall-clock duration for each pipeline step and
  writes a human-readable + JSON timing report to disk.
- ``setup_file_logger`` — attaches a ``logging.FileHandler`` (DEBUG level) to
  the root logger so that *all* log messages from every module are persisted
  to a file inside the working directory.
"""

import json
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import List, Dict, Optional


class PipelineTimer:
    """Accumulates timing records and persists them as JSON + plain text."""

    def __init__(self):
        self._records: List[Dict] = []
        self._subrecords: List[Dict] = []
        self._pipeline_start: Optional[float] = None

    def start_pipeline(self) -> None:
        self._pipeline_start = time.time()

    # --- async context-manager for each step ---

    @asynccontextmanager
    async def step(self, step_name: str, detail: str = ""):
        """Async context manager that records timing for *step_name*.

        Usage::

            async with timer.step("Extract characters"):
                characters = await pipeline.extract_characters(...)
        """
        start = time.time()
        record = {
            "step": step_name,
            "detail": detail,
            "start_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start)),
            "end_time": None,
            "duration_seconds": None,
            "status": "running",
        }
        self._records.append(record)
        try:
            yield
            record["status"] = "success"
        except Exception:
            record["status"] = "failed"
            raise
        finally:
            end = time.time()
            record["end_time"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(end))
            record["duration_seconds"] = round(end - start, 2)

    def record_substep(
        self,
        group: str,
        step_name: str,
        duration_seconds: float,
        detail: str = "",
        status: str = "success",
        shot_idx: Optional[int] = None,
    ) -> None:
        """Record a nested timing measurement.

        Substeps are accumulated across concurrent shots. Their sums are useful
        for cost analysis, while the top-level ``step`` records remain wall-clock
        pipeline timings.
        """
        entry = {
            "group": group,
            "step": step_name,
            "detail": detail,
            "shot_idx": shot_idx,
            "duration_seconds": round(float(duration_seconds or 0.0), 2),
            "status": status,
        }
        entry["duration_human"] = _format_duration(entry["duration_seconds"])
        self._subrecords.append(entry)

    def _substep_summary(self) -> Dict:
        summary: Dict[str, Dict] = {}
        for r in self._subrecords:
            group = r["group"]
            step = r["step"]
            group_summary = summary.setdefault(
                group,
                {"total_seconds": 0.0, "steps": {}},
            )
            if step != "total":
                group_summary["total_seconds"] += r["duration_seconds"]
            step_summary = group_summary["steps"].setdefault(
                step,
                {"total_seconds": 0.0, "count": 0},
            )
            step_summary["total_seconds"] += r["duration_seconds"]
            step_summary["count"] += 1

        for group_summary in summary.values():
            group_summary["total_seconds"] = round(group_summary["total_seconds"], 2)
            group_summary["total_human"] = _format_duration(group_summary["total_seconds"])
            for step_summary in group_summary["steps"].values():
                step_summary["total_seconds"] = round(step_summary["total_seconds"], 2)
                step_summary["total_human"] = _format_duration(step_summary["total_seconds"])

        clip = summary.get("clip_generation")
        if clip:
            steps = clip.get("steps", {})
            combined = (
                steps.get("first_frame", {}).get("total_seconds", 0.0)
                + steps.get("video", {}).get("total_seconds", 0.0)
            )
            clip["clip_total_seconds"] = round(combined, 2)
            clip["clip_total_human"] = _format_duration(clip["clip_total_seconds"])

        memory = summary.get("agentic_memory")
        if memory:
            steps = memory.get("steps", {})
            phase_sum = sum(
                steps.get(name, {}).get("total_seconds", 0.0)
                for name in ("stage0", "writer", "verifier", "retriever")
            )
            memory["phase_sum_seconds"] = round(phase_sum, 2)
            memory["phase_sum_human"] = _format_duration(memory["phase_sum_seconds"])

        return summary

    # --- persistence ---

    def save(self, working_dir: str) -> str:
        """Write timing report to *working_dir* and return the JSON path."""
        total_duration = None
        if self._pipeline_start is not None:
            total_duration = round(time.time() - self._pipeline_start, 2)

        report = {
            "total_duration_seconds": total_duration,
            "total_duration_human": _format_duration(total_duration) if total_duration else None,
            "steps": [],
            "substeps": list(self._subrecords),
            "substep_summary": self._substep_summary(),
        }
        for r in self._records:
            entry = dict(r)
            if entry["duration_seconds"] is not None:
                entry["duration_human"] = _format_duration(entry["duration_seconds"])
            report["steps"].append(entry)

        json_path = os.path.join(working_dir, "timing_report.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        # Also write a concise plain-text summary
        txt_path = os.path.join(working_dir, "timing_report.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("=" * 70 + "\n")
            f.write("Pipeline Timing Report\n")
            f.write("=" * 70 + "\n\n")
            max_name_len = max((len(r["step"]) for r in self._records), default=20)
            for r in self._records:
                dur = _format_duration(r["duration_seconds"]) if r["duration_seconds"] is not None else "N/A"
                status = r["status"]
                detail = f"  ({r['detail']})" if r.get("detail") else ""
                f.write(f"  {r['step']:<{max_name_len + 2}} {dur:>12}  [{status}]{detail}\n")
            if self._subrecords:
                summary = report["substep_summary"]
                f.write("\n" + "-" * 70 + "\n")
                f.write("Generate Frames & Videos Breakdown (accumulated shot time)\n")
                f.write("-" * 70 + "\n")

                clip = summary.get("clip_generation", {})
                clip_steps = clip.get("steps", {})
                if clip:
                    f.write(
                        f"  {'Clip generation total':<{max_name_len + 2}} "
                        f"{clip.get('clip_total_human', 'N/A'):>12}\n"
                    )
                    for name, label in (
                        ("first_frame", "First frame generation"),
                        ("video", "Video generation"),
                    ):
                        if name in clip_steps:
                            f.write(
                                f"    {label:<{max_name_len}} "
                                f"{clip_steps[name]['total_human']:>12}  "
                                f"({clip_steps[name]['count']} shots)\n"
                            )

                memory = summary.get("agentic_memory", {})
                memory_steps = memory.get("steps", {})
                if memory:
                    f.write(
                        f"  {'Agentic memory total':<{max_name_len + 2}} "
                        f"{memory.get('phase_sum_human', 'N/A'):>12}\n"
                    )
                    for name, label in (
                        ("stage0", "Memory Stage 0"),
                        ("writer", "Memory writer"),
                        ("verifier", "Memory verifier"),
                        ("retriever", "Memory retriever"),
                    ):
                        if name in memory_steps:
                            f.write(
                                f"    {label:<{max_name_len}} "
                                f"{memory_steps[name]['total_human']:>12}  "
                                f"({memory_steps[name]['count']} shots)\n"
                            )
            f.write("\n" + "-" * 70 + "\n")
            if total_duration is not None:
                f.write(f"  {'TOTAL':<{max_name_len + 2}} {_format_duration(total_duration):>12}\n")
            f.write("=" * 70 + "\n")

        return json_path


def _format_duration(seconds: float) -> str:
    """Convert seconds to a human-friendly string like ``1h 23m 45s``."""
    if seconds is None:
        return "N/A"
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    parts = []
    if h:
        parts.append(f"{h}h")
    if m or h:
        parts.append(f"{m}m")
    parts.append(f"{s:.1f}s")
    return " ".join(parts)


def setup_file_logger(working_dir: str, level: int = logging.INFO) -> logging.FileHandler:
    """Attach a file handler to the root logger that captures **pipeline** messages.

    The log file is written to ``<working_dir>/pipeline_debug.log``.
    Returns the handler so callers can remove it later if needed.

    Only ``pipeline``-namespaced loggers write at *level* (default INFO).
    Third-party loggers (httpx, httpcore, anthropic, etc.) are set to WARNING
    so that routine HTTP chatter and queue-polling noise are suppressed.
    """
    os.makedirs(working_dir, exist_ok=True)
    log_path = os.path.join(working_dir, "pipeline_debug.log")
    handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    handler.setLevel(level)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s:%(funcName)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.addHandler(handler)
    # Ensure the root logger level is low enough to let the desired level through
    if root.level > level:
        root.setLevel(level)

    # Suppress noisy third-party loggers
    for noisy in ("httpx", "httpcore", "anthropic", "openai", "fal_client", "fal"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # Log that we've started
    logger = logging.getLogger("pipeline")
    logger.info("Debug log started — writing to %s", log_path)
    return handler
