from __future__ import annotations

import re

import pandas as pd


ITER_RE = re.compile(r"\biter\.(\d{6})\b")
SYSTEM_RE = re.compile(r"\bsystem\s+(\d+)\b", re.IGNORECASE)
STATUS_COUNT_RE = re.compile(
    r"\b(candidate|accurate|failed)\b\s*[:=]\s*"
    r"(\d+)"
    r"(?:\s*(?:/|in|of)\s*(\d+))?"
    r"(?:[^\d\n]+(\d+(?:\.\d+)?)\s*%)?",
    re.IGNORECASE,
)
STATUS_PERCENT_RE = re.compile(
    r"\b(candidate|accurate|failed)\b(?:\s+ratio)?\s+(\d+(?:\.\d+)?)\s*%",
    re.IGNORECASE,
)
FAILED_TASKS_RE = re.compile(r"failed\s+tasks?", re.IGNORECASE)
COUNT_TOTAL_RE = re.compile(r"(\d+)\s*(?:/|in|of)\s*(\d+)", re.IGNORECASE)
PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def parse_dpgen_run_log(text: str) -> tuple[pd.DataFrame, dict[str, int]]:
    """Extract high-level DP-GEN progress and failure signals from dpgen_run.log."""
    rows = []
    current_iter = None

    issue_counts = {
        "skip_without_normal_termination": 0,
        "no_valid_gaussian_data": 0,
        "too_many_unsuccessful_jobs": 0,
        "aborted_by_walltime": 0,
        "aborted_by_fmax_gate": 0,
    }

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue

        iter_match = ITER_RE.search(line)
        if iter_match:
            current_iter = f"iter.{iter_match.group(1)}"

        lower = line.lower()
        if "skip gaussian output without normal termination" in lower:
            issue_counts["skip_without_normal_termination"] += 1
        if "no valid gaussian data" in lower:
            issue_counts["no_valid_gaussian_data"] += 1
        if "too many unsuccessfully terminated jobs" in lower:
            issue_counts["too_many_unsuccessful_jobs"] += 1
        if "aborted-by-walltime" in lower:
            issue_counts["aborted_by_walltime"] += 1
        if "aborted-by-fmax-gate" in lower:
            issue_counts["aborted_by_fmax_gate"] += 1

        system_match = SYSTEM_RE.search(line)
        system = system_match.group(1) if system_match else None

        if FAILED_TASKS_RE.search(line):
            count_total = COUNT_TOTAL_RE.search(line)
            percent_match = PERCENT_RE.search(line)
            rows.append(
                {
                    "line": line_no,
                    "iteration": current_iter,
                    "system": system,
                    "metric": "failed_tasks",
                    "count": int(count_total.group(1)) if count_total else None,
                    "total": int(count_total.group(2)) if count_total else None,
                    "percent": float(percent_match.group(1)) if percent_match else None,
                    "message": line,
                }
            )
            continue

        for status, count, total, percent in STATUS_COUNT_RE.findall(line):
            rows.append(
                {
                    "line": line_no,
                    "iteration": current_iter,
                    "system": system,
                    "metric": status.lower(),
                    "count": int(count),
                    "total": int(total) if total else None,
                    "percent": float(percent) if percent else None,
                    "message": line,
                }
            )

        for status, percent in STATUS_PERCENT_RE.findall(line):
            if STATUS_COUNT_RE.search(line):
                continue
            rows.append(
                {
                    "line": line_no,
                    "iteration": current_iter,
                    "system": system,
                    "metric": status.lower(),
                    "count": None,
                    "total": None,
                    "percent": float(percent),
                    "message": line,
                }
            )

    if not rows and not any(issue_counts.values()):
        raise ValueError("No DP-GEN run-log signals were found.")

    return pd.DataFrame(rows), issue_counts


def summarize_run_log_events(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return events

    grouped = (
        events.groupby(["iteration", "metric"], dropna=False)
        .agg(
            entries=("metric", "size"),
            count_sum=("count", "sum"),
            max_percent=("percent", "max"),
            mean_percent=("percent", "mean"),
        )
        .reset_index()
    )
    return grouped.sort_values(["iteration", "metric"], na_position="last")
