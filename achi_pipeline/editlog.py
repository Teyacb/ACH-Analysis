"""Append-only log of manual review edits.

One file per signal in derived/participants/<pid>/review/: ``edit_log_ecg.csv``,
``edit_log_eda.csv`` and ``edit_log_segments.csv``. Rows are only ever added: an undo is a new
row that points at the edit it reverses, so the full history stays. The reviewer name is taken
from the ACHI_REVIEWER environment variable, or the computer's user name if it is not set.
"""
from __future__ import annotations

import csv
import getpass
import json
import os
from datetime import datetime

import pandas as pd

from .io_utils import participant_dir

COLUMNS = ["edit_id", "time", "reviewer", "participant_id", "signal", "action", "flag_id", "time_s",
           "before", "after", "notes", "undoes"]


def reviewer_name(name=None) -> str:
    return name or os.environ.get("ACHI_REVIEWER") or getpass.getuser()


def log_path(pid, signal):
    d = participant_dir(pid) / "review"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"edit_log_{signal}.csv"


def read_log(pid, signal) -> pd.DataFrame:
    p = log_path(pid, signal)
    if not p.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(p, keep_default_na=False)


def log_edit(pid, signal, action, flag_id="", time_s="", before=None, after=None, notes="",
             reviewer=None, undoes="") -> int:
    """Add one row; returns its edit_id. ``before`` / ``after`` are dicts (stored as JSON)."""
    p = log_path(pid, signal)
    new = not p.exists()
    edit_id = 0 if new else len(read_log(pid, signal))
    row = {"edit_id": edit_id, "time": datetime.now().isoformat(timespec="seconds"),
           "reviewer": reviewer_name(reviewer), "participant_id": pid, "signal": signal, "action": action,
           "flag_id": flag_id, "time_s": time_s, "before": json.dumps(before) if before is not None else "",
           "after": json.dumps(after) if after is not None else "", "notes": notes, "undoes": undoes}
    with open(p, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
    return edit_id


def last_undoable(pid, signal):
    """The latest 'edit' row that has not been undone, or None."""
    log = read_log(pid, signal)
    if not len(log):
        return None
    undone = set(pd.to_numeric(log["undoes"], errors="coerce").dropna().astype(int))
    edits = log[(log["action"] == "edit") & ~log["edit_id"].astype(int).isin(undone)]
    return edits.iloc[-1] if len(edits) else None
