"""Outline 4: visual check of flagged values and keep / exclude decisions.

Stage 1 writes, per participant, to derived/participants/<pid>/review/:
    flags_ecg.csv           every auto-corrected beat, residual RR flag and flatline span
                            that falls inside an analysis segment
    flags_eda.csv           every EDA artifact span inside a baseline or MIST segment
    segment_decisions.csv   one row per run x segment, with automatic % bad
A flag file is only written for a signal that was recorded. The reviewer fills the
``decision`` / ``new_time_s`` / ``notes`` columns, either by editing the CSVs or with
:class:`ReviewApp` in the notebook. Stage 3 calls :func:`apply_review` to turn the
decisions into final peaks and segment exclusions.

Any flag can be marked ``uncertain``; it counts as undecided (results are blocked) until it is
resolved. If results are forced with ALLOW_UNREVIEWED, uncertain behaves like accept.

ECG decisions:  accept | add_peak | remove_peak | move_peak | exclude_span
                (new_time_s: the new peak time for add/move; for exclude_span either the
                 end time, or "start-end" to exclude an exact range, e.g. "512.4-518.0")
EDA decisions:  accept (= is an artifact, removed) | not_artifact | exclude_span
                (exclude_span: new_time_s = "start-end" for an exact range, or the end time,
                 or blank for the flag's own region. A missed artefact in a segment without
                 any EDA flag is added with add_eda_exclude_span(pid, start_s, end_s).)
                Excluded spans are filled in before the stage-3 tonic / phasic split and
                left out of every EDA measure, like accepted flags.
Segment decisions: keep | exclude, with a reason. ECG segments where artefacts or
corrected beats cover > ECG_EXCLUDE_PCT (20%) of the duration are always excluded.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime

import numpy as np
import pandas as pd

from . import config as C
from . import editlog
from .ecg import diff_peaks
from .io_utils import participant_dir

ECG_DECISIONS = ["", "accept", "uncertain", "add_peak", "remove_peak", "move_peak", "exclude_span"]
EDA_DECISIONS = ["", "accept", "uncertain", "not_artifact", "exclude_span"]
MANUAL_ECG_FLAG = "manual_flag"     # flag type of a reviewer-added ECG row (a problem found in the full check)
MANUAL_EDA_SPAN = "manual_span"      # flag type of a reviewer-added EDA exclude_span row
EDA_SEGMENTS = ("baseline", "task")     # SCL and SCR frequency are not calculated post-task


def review_dir(pid):
    d = participant_dir(pid) / "review"
    d.mkdir(parents=True, exist_ok=True)
    return d


def signals_recorded(pid) -> dict:
    """{"ecg": bool, "eda": bool} as found by stage 1."""
    p = participant_dir(pid) / "stage1.json"
    if not p.exists():
        return {"ecg": False, "eda": False}
    return json.loads(p.read_text())["signals"]


# --------------------------------------------------------------------------
# Stage 1 output
# --------------------------------------------------------------------------
def build_flag_tables(pid, ecg_res, eda_res, segments) -> None:
    """``ecg_res`` / ``eda_res`` are None when that signal was not recorded."""
    d = review_dir(pid)
    if ecg_res is not None:
        rows = []
        for _, c in ecg_res["auto_corrections"].iterrows():
            rows.append({"type": f"auto_{c['action']}", "time_s": c["time_s"], "end_s": np.nan})
        rr = ecg_res["rr"]
        for _, r in rr[rr["artifact_flag"]].iterrows():
            kind = "rr_range" if r["range_flag"] else "rr_jump"
            rows.append({"type": kind, "time_s": r["time_s"], "end_s": np.nan, "rr_ms": r["rr_ms"]})
        for _, f in ecg_res["flatline"].iterrows():
            rows.append({"type": "flatline", "time_s": f["start_s"], "end_s": f["end_s"]})
        ecg_flags = pd.DataFrame(rows, columns=["type", "time_s", "end_s", "rr_ms"])
        ecg_flags = _keep_in_segments(ecg_flags, segments)
        for col in ["decision", "new_time_s", "notes"]:
            ecg_flags[col] = ""
        path = d / "flags_ecg.csv"
        if path.exists():                       # keep problems the reviewer added by hand
            old = pd.read_csv(path, keep_default_na=False)
            manual = old[old["type"] == MANUAL_ECG_FLAG].drop(columns=["flag_id", "group_id"], errors="ignore")
            if len(manual):
                ecg_flags = pd.concat([ecg_flags, manual.reindex(columns=ecg_flags.columns)], ignore_index=True)
        ecg_flags["group_id"] = _group_ids(ecg_flags, C.FLAG_GROUP_GAP_S)
        ecg_flags.insert(0, "flag_id", np.arange(len(ecg_flags)))
        _write_preserving(ecg_flags, path)

    if eda_res is not None:
        eda_flags = eda_res["artifact_spans"].rename(columns={"start_s": "time_s"}).assign(type="eda_artifact")
        eda_flags = _keep_in_segments(eda_flags[["type", "time_s", "end_s"]],
                                      segments[segments["segment"].isin(EDA_SEGMENTS)])
        for col in ["decision", "new_time_s", "notes"]:
            eda_flags[col] = ""
        # keep spans the reviewer added by hand when stage 1 is run again
        path = d / "flags_eda.csv"
        if path.exists():
            old = pd.read_csv(path, keep_default_na=False)
            manual = old[old["type"] == MANUAL_EDA_SPAN].drop(columns="flag_id", errors="ignore")
            if len(manual):
                eda_flags = pd.concat([eda_flags, manual.reindex(columns=eda_flags.columns)], ignore_index=True)
        eda_flags.insert(0, "flag_id", np.arange(len(eda_flags)))
        _write_preserving(eda_flags, path)

    seg = segments[["run_id", "segment", "start_s", "end_s"]].copy()
    ecg = None if ecg_res is None else {"peaks": ecg_res["peaks_auto"], "corrections": ecg_res["auto_corrections"],
                                        "bad_spans": ecg_res["flatline"], "fs": ecg_res["fs"]}
    qc = segment_qc(seg, ecg, eda_res)
    qc["ecg_decision"] = ""
    qc["eda_decision"] = ""
    qc["reason"] = ""
    _write_preserving(qc, d / "segment_decisions.csv", key=["run_id", "segment"],
                      keep_cols=["ecg_decision", "eda_decision", "reason"])
    flags = {"ecg": pd.read_csv(d / "flags_ecg.csv", keep_default_na=False) if ecg_res is not None else None,
             "eda": pd.read_csv(d / "flags_eda.csv", keep_default_na=False) if eda_res is not None else None}
    build_windows(pid, ecg, eda_res, segments, flags)


def _group_ids(flags, gap_s) -> np.ndarray:
    """Group number per flag (in the table's own order): flags less than gap_s apart share a group."""
    if len(flags) == 0:
        return np.array([], int)
    t = pd.to_numeric(flags["time_s"]).to_numpy(float)
    end = pd.to_numeric(flags["end_s"], errors="coerce").fillna(pd.Series(t, index=flags.index)).to_numpy(float)
    order = np.argsort(t, kind="stable")
    reach = np.maximum.accumulate(end[order])
    new_group = np.r_[True, t[order][1:] - reach[:-1] > gap_s]
    gid = np.empty(len(t), int)
    gid[order] = np.cumsum(new_group) - 1
    return gid


# --------------------------------------------------------------------------
# Windows: the full check (every window is looked at, not only the flagged ones)
# --------------------------------------------------------------------------
WINDOW_COLUMNS = ["window_id", "run_id", "segment", "start_s", "end_s", "pct_bad", "n_flags", "quality",
                  "checked", "checked_by", "checked_at", "window_notes"]


def windows_path(pid, signal):
    return review_dir(pid) / f"windows_{signal}.csv"


def _cut_windows(segments, only=None) -> pd.DataFrame:
    rows = []
    for _, s in segments.iterrows():
        if only is not None and s["segment"] not in only:
            continue
        a, b = float(s["start_s"]), float(s["end_s"])
        n = max(1, int(round((b - a) / C.CHECK_WINDOW_S)))
        edges = np.linspace(a, b, n + 1)
        for i in range(n):
            rows.append({"window_id": f"{s['run_id']}|{s['segment']}|{i + 1}", "run_id": str(s["run_id"]),
                         "segment": s["segment"], "start_s": round(float(edges[i]), 3),
                         "end_s": round(float(edges[i + 1]), 3)})
    return pd.DataFrame(rows, columns=["window_id", "run_id", "segment", "start_s", "end_s"])


def quality_label(pct_bad, n_flags) -> str:
    """Flags only: a window is never excluded because of this label."""
    if pd.notna(pct_bad) and pct_bad >= C.QUALITY_POOR_PCT:
        return "poor"
    if (pd.notna(pct_bad) and pct_bad >= C.QUALITY_CHECK_PCT) or n_flags > 0:
        return "check"
    return "good"


def build_windows(pid, ecg, eda_res, segments, flags) -> None:
    """Write windows_ecg.csv / windows_eda.csv with a quality score; checked columns are kept on re-runs."""
    for sig, res, col, only in (("ecg", ecg, "pct_ecg_bad", None), ("eda", eda_res, "pct_eda_removed", EDA_SEGMENTS)):
        if res is None:
            continue
        w = _cut_windows(segments, only)
        qc = segment_qc(w[["run_id", "segment", "start_s", "end_s"]], ecg if sig == "ecg" else None,
                        eda_res if sig == "eda" else None)
        w["pct_bad"] = qc[col].to_numpy() if len(w) else []
        f = flags[sig]
        nf = []
        for _, r in w.iterrows():
            t0 = pd.to_numeric(f["time_s"], errors="coerce")
            t1 = pd.to_numeric(f["end_s"], errors="coerce").fillna(t0)
            nf.append(int(((t0 <= r["end_s"]) & (t1 >= r["start_s"])).sum()) if len(f) else 0)
        w["n_flags"] = nf
        w["quality"] = [quality_label(p, n) for p, n in zip(w["pct_bad"], w["n_flags"])]
        for c in ("checked", "checked_by", "checked_at", "window_notes"):
            w[c] = ""
        _write_preserving(w[WINDOW_COLUMNS], windows_path(pid, sig), key=["window_id", "start_s", "end_s"],
                          keep_cols=["checked", "checked_by", "checked_at", "window_notes"])


def read_windows(pid, signal) -> pd.DataFrame:
    return pd.read_csv(windows_path(pid, signal), keep_default_na=False, dtype={"run_id": str})


def mark_window_checked(pid, signal, window_id, reviewer=None, notes="", checked=True) -> None:
    w = read_windows(pid, signal)
    m = w["window_id"] == window_id
    if not m.any():
        raise KeyError(f"{pid}: no {signal} window {window_id}")
    before = w.loc[m, ["checked", "checked_by", "window_notes"]].iloc[0].to_dict()
    who = editlog.reviewer_name(reviewer)
    w.loc[m, ["checked", "checked_by", "checked_at"]] = (
        ["yes", who, datetime.now().isoformat(timespec="seconds")] if checked else ["", "", ""])
    if notes:
        w.loc[m, "window_notes"] = notes
    w.to_csv(windows_path(pid, signal), index=False)
    editlog.log_edit(pid, signal, "window_checked" if checked else "window_unchecked", flag_id=window_id,
                     before=before, notes=notes, reviewer=reviewer)


def mark_all_windows_checked(pid, reviewer=None, notes="") -> None:
    """Mark every window checked (e.g. the simulated reviewer on practice data)."""
    for sig, on in signals_recorded(pid).items():
        if on and windows_path(pid, sig).exists():
            w = read_windows(pid, sig)
            todo = w["checked"].astype(str) != "yes"
            who = editlog.reviewer_name(reviewer)
            w.loc[todo, ["checked", "checked_by", "checked_at"]] = ["yes", who, datetime.now().isoformat(timespec="seconds")]
            w.to_csv(windows_path(pid, sig), index=False)
            editlog.log_edit(pid, sig, "all_windows_checked", after={"n_windows": int(todo.sum())},
                             notes=notes, reviewer=reviewer)


def windows_missing(pid) -> list:
    """Recorded signals whose windows file does not exist (stage 1 was run with an older version)."""
    return [s for s, on in signals_recorded(pid).items() if on and not windows_path(pid, s).exists()]


def review_state_hash(pid) -> str:
    """Fingerprint of everything a reviewer can change and of the segment times, so results can be marked outdated."""
    h = hashlib.sha256()
    for p in (review_dir(pid) / "flags_ecg.csv", review_dir(pid) / "flags_eda.csv",
              review_dir(pid) / "segment_decisions.csv", participant_dir(pid) / "segments.csv"):
        h.update(p.name.encode())
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()


def _keep_in_segments(flags, segments):
    if len(flags) == 0:
        flags = flags.copy()
        flags["run_id"] = []
        flags["segment"] = []
        return flags
    end = flags["end_s"].fillna(flags["time_s"])
    keep, runs, segs = [], [], []
    for t0, t1 in zip(flags["time_s"], end):
        hit = segments[(segments["start_s"] <= t1) & (segments["end_s"] >= t0)]
        keep.append(len(hit) > 0)
        runs.append(";".join(hit["run_id"].astype(str)) if len(hit) else None)
        segs.append(";".join(hit["segment"]) if len(hit) else None)
    flags = flags.assign(run_id=runs, segment=segs)[keep].reset_index(drop=True)
    return flags


def _write_preserving(new, path, key=("type", "time_s"), keep_cols=("decision", "new_time_s", "notes")):
    """Re-running stage 1 must not wipe decisions already entered."""
    key = list(key)
    if path.exists():
        old = pd.read_csv(path, keep_default_na=False)
        keep_cols = [c for c in keep_cols if c in old.columns and c in new.columns]
        if keep_cols and all(k in old.columns for k in key):
            for k in key:
                if k == "time_s":
                    old[k] = pd.to_numeric(old[k]).round(3)
                    new[k] = new[k].round(3)
                else:
                    old[k] = old[k].astype(str)
                    new[k] = new[k].astype(str)
            new = new.drop(columns=keep_cols).merge(old[key + keep_cols], on=key, how="left")
            for c in keep_cols:
                new[c] = new[c].fillna("")
    new.to_csv(path, index=False)


# --------------------------------------------------------------------------
# QC numbers per segment
# --------------------------------------------------------------------------
def _covered_s(starts, ends, a, b) -> float:
    """Seconds of [a, b] covered by the union of the intervals."""
    s = np.clip(np.asarray(starts, float), a, b)
    e = np.clip(np.asarray(ends, float), a, b)
    keep = e > s
    s, e = s[keep], e[keep]
    if len(s) == 0:
        return 0.0
    order = np.argsort(s)
    total, cur_s, cur_e = 0.0, s[order[0]], e[order[0]]
    for i in order[1:]:
        if s[i] > cur_e:
            total += cur_e - cur_s
            cur_s, cur_e = s[i], e[i]
        else:
            cur_e = max(cur_e, e[i])
    return float(total + cur_e - cur_s)


def corrected_beat_spans(peaks, corrections, fs) -> pd.DataFrame:
    """The RR intervals touching each corrected beat: from the beat before to the beat after."""
    tp = np.sort(np.asarray(peaks)) / fs
    rows = []
    for t in corrections["time_s"].to_numpy(dtype=float) if len(corrections) else []:
        before, after = tp[tp < t - 1e-3], tp[tp > t + 1e-3]
        rows.append({"start_s": before[-1] if len(before) else t, "end_s": after[0] if len(after) else t})
    return pd.DataFrame(rows, columns=["start_s", "end_s"])


def segment_qc(seg, ecg=None, eda_res=None, eda_ignore=None, eda_exclude=None) -> pd.DataFrame:
    """% of each segment that is unusable.

    ecg: {"peaks", "corrections", "bad_spans", "fs"} or None. pct_ecg_bad = % of the
    duration covered by corrected-beat intervals, signal loss and excluded spans.
    eda_res: stage-1 EDA result or None. pct_eda_removed = % of samples flagged
    (baseline and task only), after the reviewer's not_artifact / exclude_span decisions.
    """
    rows = []
    if ecg is not None:
        t_peaks = np.asarray(ecg["peaks"]) / ecg["fs"]
        corr = ecg["corrections"]
        cspans = corrected_beat_spans(ecg["peaks"], corr, ecg["fs"])
        bad = pd.concat([cspans, ecg["bad_spans"][["start_s", "end_s"]]], ignore_index=True)
    if eda_res is not None:
        eda_df = eda_res["eda"]
        eda_t = eda_df["time_s"].to_numpy()
        eda_bad = eda_df["artifact"].to_numpy().copy()
        if eda_ignore is not None:
            for _, s in eda_ignore.iterrows():
                eda_bad[(eda_t >= s["time_s"]) & (eda_t <= s["end_s"])] = False
        if eda_exclude is not None:
            for _, s in eda_exclude.iterrows():
                eda_bad[(eda_t >= s["start_s"]) & (eda_t <= s["end_s"])] = True
    for _, s in seg.iterrows():
        a, b = s["start_s"], s["end_s"]
        dur = max(b - a, 1e-9)
        r = {**s.to_dict()}
        if ecg is not None:
            in_seg = (corr["time_s"] >= a) & (corr["time_s"] <= b) if len(corr) else np.array([], bool)
            src = corr.loc[in_seg, "source"] if len(corr) else pd.Series(dtype=str)
            n_beats = int(((t_peaks >= a) & (t_peaks <= b)).sum())
            n_corr = int(in_seg.sum())
            r.update({"n_beats": n_beats, "n_beats_corrected_auto": int((src == "auto").sum()),
                      "n_beats_corrected_manual": int((src == "manual").sum()),
                      "pct_beats_corrected": round(100 * n_corr / n_beats, 2) if n_beats else 100.0,
                      "pct_time_signal_loss": round(100 * _covered_s(ecg["bad_spans"]["start_s"],
                                                                     ecg["bad_spans"]["end_s"], a, b) / dur, 2),
                      "pct_ecg_bad": round(100 * _covered_s(bad["start_s"], bad["end_s"], a, b) / dur, 2)})
        else:
            r.update({"n_beats": np.nan, "pct_beats_corrected": np.nan, "pct_ecg_bad": np.nan})
        if eda_res is not None and s["segment"] in EDA_SEGMENTS:
            m = (eda_t >= a) & (eda_t <= b)
            r["pct_eda_removed"] = round(100 * float(eda_bad[m].mean()), 2) if m.any() else 100.0
        else:
            r["pct_eda_removed"] = np.nan
        rows.append(r)
    if not rows:            # no segments (e.g. no recording): empty table with the usual columns
        return pd.DataFrame(columns=list(seg.columns) + ["n_beats", "pct_beats_corrected", "pct_ecg_bad",
                                                          "pct_eda_removed"])
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Stage 3 input
# --------------------------------------------------------------------------
def review_status(pid) -> dict:
    """{flag file: (n decided, n flags)} and {windows_<signal>: (n checked, n windows)} per recorded signal.
    An "uncertain" flag is not decided."""
    d = review_dir(pid)
    out = {}
    for sig, on in signals_recorded(pid).items():
        p = d / f"flags_{sig}.csv"
        if on and p.exists():
            df = pd.read_csv(p, keep_default_na=False)
            dec = df["decision"].astype(str)
            out[f"flags_{sig}"] = (int(((dec != "") & (dec != "uncertain")).sum()), len(df))
        if on and C.REQUIRE_WINDOW_CHECK and windows_path(pid, sig).exists():
            w = read_windows(pid, sig)
            out[f"windows_{sig}"] = (int((w["checked"].astype(str) == "yes").sum()), len(w))
    return out


def is_reviewed(pid) -> bool:
    """True when stage 1 has run, every flag has a decision (not "uncertain") and every window is checked."""
    if not (participant_dir(pid) / "stage1.json").exists():
        return False
    if C.REQUIRE_WINDOW_CHECK and windows_missing(pid):
        return False
    return all(done == total for done, total in review_status(pid).values())


def apply_review(pid, ecg, eda_res, segments):
    """Apply decisions. ``ecg`` = {"peaks_auto", "auto_corrections", "flatline", "fs"} or None.

    Returns (final_peaks or None, bad_spans, all_corrections, segment_qc_table).
    """
    d = review_dir(pid)
    peaks, bad_spans, all_corr, ecg_qc = None, pd.DataFrame(columns=["start_s", "end_s"]), None, None
    if ecg is not None:
        fs = ecg["fs"]
        peaks_auto = np.asarray(ecg["peaks_auto"], int)
        ecg_flags = pd.read_csv(d / "flags_ecg.csv", keep_default_na=False)
        peaks, bad_spans = corrected_peaks(ecg_flags, peaks_auto, ecg["flatline"], fs, pid=pid)
        manual = diff_peaks(peaks_auto[~_inside(peaks_auto / fs, bad_spans)], peaks, fs, source="manual")
        all_corr = pd.concat([ecg["auto_corrections"], manual], ignore_index=True)
        ecg_qc = {"peaks": peaks, "corrections": all_corr, "bad_spans": bad_spans, "fs": fs}

    eda_ignore = eda_exclude = None
    if eda_res is not None:
        eda_ignore, eda_exclude = eda_review_spans(pid)
    qc = segment_qc(segments[["run_id", "segment", "start_s", "end_s"]], ecg_qc, eda_res, eda_ignore, eda_exclude)

    # merge reviewer segment decisions; automatic rules always apply
    sd_path = d / "segment_decisions.csv"
    sd = pd.read_csv(sd_path, keep_default_na=False) if sd_path.exists() else pd.DataFrame(columns=["run_id", "segment"])
    sd["run_id"] = sd["run_id"].astype(str)
    qc["run_id"] = qc["run_id"].astype(str)
    qc = qc.merge(sd[[c for c in ["run_id", "segment", "ecg_decision", "eda_decision", "reason"] if c in sd]],
                  on=["run_id", "segment"], how="left")
    reason = qc["reason"].fillna("").astype(str) if "reason" in qc else pd.Series([""] * len(qc))
    rules = {"ecg": ("pct_ecg_bad", C.ECG_EXCLUDE_PCT, ecg is not None),
             "eda": ("pct_eda_removed", C.EDA_EXCLUDE_PCT, eda_res is not None)}
    for sig, (col, limit, recorded) in rules.items():
        rev = qc.get(f"{sig}_decision", pd.Series([""] * len(qc))).fillna("").astype(str).str.strip()
        auto_ex = (qc[col] > limit) if limit is not None else pd.Series(False, index=qc.index)
        used = qc["segment"].isin(EDA_SEGMENTS) if sig == "eda" else pd.Series(True, index=qc.index)
        qc[f"{sig}_keep"] = recorded & used & ~(auto_ex | (rev == "exclude"))
        qc[f"{sig}_exclusion_reason"] = np.where(
            ~pd.Series(recorded, index=qc.index), "not recorded",
            np.where(auto_ex, f">{limit}% of segment unusable",
                     np.where(rev == "exclude", reason.where(reason != "", "reviewer"), "")))
    qc.to_csv(participant_dir(pid) / "segment_qc_final.csv", index=False)
    return peaks, bad_spans, all_corr, qc


def corrected_peaks(ecg_flags, peaks_auto, flatline, fs, pid="") -> tuple[np.ndarray, pd.DataFrame]:
    """Peaks and excluded spans after applying the decisions in ``ecg_flags``. Writes nothing.

    The review graphs and the results both call this, so what is drawn is what is analysed.
    """
    peaks_auto = np.asarray(peaks_auto, int)
    peaks = np.sort(peaks_auto)
    bad = [flatline[["start_s", "end_s"]]]
    tol = int(0.15 * fs)  # 150 ms to find the peak a decision refers to
    for _, f in ecg_flags.iterrows():
        dec = str(f["decision"]).strip()
        t = float(f["time_s"])
        raw_new = str(f["new_time_s"]).strip()
        if dec in ("", "accept", "uncertain"):
            continue
        if dec == "exclude_span" and "-" in raw_new[1:]:      # "start-end"
            a_s, b_s = raw_new.split("-", 1) if not raw_new.startswith("-") else raw_new[1:].split("-", 1)
            bad.append(pd.DataFrame({"start_s": [float(a_s)], "end_s": [float(b_s)]}))
            continue
        new_t = float(raw_new) if raw_new not in ("", "nan") else np.nan
        if dec == "add_peak":
            peaks = np.unique(np.append(peaks, int(round((new_t if np.isfinite(new_t) else t) * fs))))
        elif dec == "remove_peak":
            peaks = _remove_near(peaks, int(round(t * fs)), tol)
        elif dec == "move_peak":
            if not np.isfinite(new_t):
                raise ValueError(f"{pid}: flag {f['flag_id']} move_peak needs new_time_s")
            peaks = _remove_near(peaks, int(round(t * fs)), tol)
            peaks = np.unique(np.append(peaks, int(round(new_t * fs))))
        elif dec == "exclude_span":
            end = new_t if np.isfinite(new_t) else (float(f["end_s"]) if str(f["end_s"]) not in ("", "nan") else t + 1)
            bad.append(pd.DataFrame({"start_s": [min(t, end)], "end_s": [max(t, end)]}))
        else:
            raise ValueError(f"{pid}: unknown ECG decision '{dec}' (flag {f['flag_id']})")
    bad_spans = pd.concat(bad, ignore_index=True)
    # beats inside excluded spans are not usable
    peaks = peaks[~_inside(peaks / fs, bad_spans)]
    return peaks, bad_spans


def eda_review_spans(pid) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(not_artifact flags as time_s / end_s, exclude_span ranges as start_s / end_s) from flags_eda.csv."""
    flags = pd.read_csv(review_dir(pid) / "flags_eda.csv", keep_default_na=False)
    if "new_time_s" not in flags:                   # sheet written before exclude_span existed
        flags["new_time_s"] = ""
    dec = flags["decision"].astype(str).str.strip()
    unknown = sorted(set(dec) - set(EDA_DECISIONS))
    if unknown:
        raise ValueError(f"{pid}: unknown EDA decision(s) {unknown} in flags_eda.csv")
    ignore = flags[dec == "not_artifact"][["time_s", "end_s"]]
    spans = []
    for _, f in flags[dec == "exclude_span"].iterrows():
        t = float(f["time_s"])
        raw_new = str(f["new_time_s"]).strip()
        if "-" in raw_new[1:]:                                       # "start-end"
            a_s, b_s = raw_new.split("-", 1) if not raw_new.startswith("-") else raw_new[1:].split("-", 1)
            a, b = float(a_s), float(b_s)
        elif raw_new not in ("", "nan"):                              # end time
            a, b = t, float(raw_new)
        else:                                                         # the flag's own region
            a, b = t, (float(f["end_s"]) if str(f["end_s"]) not in ("", "nan") else t + 1)
        spans.append({"start_s": min(a, b), "end_s": max(a, b)})
    return ignore, pd.DataFrame(spans, columns=["start_s", "end_s"])


def add_eda_exclude_span(pid, start_s: float, end_s: float, notes: str = "") -> None:
    """Add an EDA region to exclude that has no flag (e.g. a jump the slope rule missed)."""
    path = review_dir(pid) / "flags_eda.csv"
    flags = pd.read_csv(path, keep_default_na=False)
    if "new_time_s" not in flags:
        flags["new_time_s"] = ""
    segs = pd.read_csv(participant_dir(pid) / "segments.csv", dtype={"run_id": str})
    hit = segs[(segs["start_s"] <= end_s) & (segs["end_s"] >= start_s) & segs["segment"].isin(EDA_SEGMENTS)]
    row = {"flag_id": len(flags), "type": MANUAL_EDA_SPAN, "time_s": float(start_s), "end_s": float(end_s),
           "run_id": ";".join(hit["run_id"].astype(str)), "segment": ";".join(hit["segment"]),
           "decision": "exclude_span", "new_time_s": f"{start_s}-{end_s}", "notes": notes}
    flags = pd.concat([flags, pd.DataFrame([row])], ignore_index=True)
    flags.to_csv(path, index=False)


def _inside(t, spans):
    m = np.zeros(len(t), bool)
    for _, s in spans.iterrows():
        m |= (t >= s["start_s"]) & (t <= s["end_s"])
    return m


def _remove_near(peaks, target, tol):
    if len(peaks) == 0:
        return peaks
    j = np.argmin(np.abs(peaks - target))
    if abs(peaks[j] - target) <= tol:
        return np.delete(peaks, j)
    print(f"  no peak within tolerance of sample {target}; nothing removed")
    return peaks


# --------------------------------------------------------------------------
# Notebook reviewer (adapted from inspo/01_verify_inputs.ipynb)
# --------------------------------------------------------------------------
class ReviewApp:
    """Interactive reviewer for one participant. Use in Jupyter:

        app = ReviewApp("ACHI_2026_003")                  # edit mode
        app = ReviewApp("ACHI_2026_003", mode="view")     # look only, nothing can be saved
        app.show("ecg")            # step through the flags (flags in the same group are shaded together)
        app.show_windows("ecg")    # step through every window and mark it checked
        app.plot_quality("ecg")    # quality score per window
        app.undo("ecg")            # reverse the last edit

    Every edit is added to review/edit_log_<signal>.csv (who, when, before, after). The reviewer
    name comes from ``reviewer=`` or the ACHI_REVIEWER environment variable. The recording itself
    is never changed. Graphs show the peaks after your corrections, the same ones the results use.
    """

    def __init__(self, pid, padding_s=4.0, mode="edit", reviewer=None):
        from .io_utils import participant_dir as pdir
        if mode not in ("edit", "view"):
            raise ValueError("mode must be 'edit' or 'view'")
        self.pid = pid
        self.mode = mode
        self.reviewer = reviewer
        self.dir = pdir(pid)
        self.padding_s = padding_s
        self.signals = signals_recorded(pid)
        if self.signals["ecg"]:
            arr = np.load(self.dir / "ecg_arrays.npz")
            self.fs = float(arr["fs"])
            self.ecg_raw, self.ecg_clean, self.peaks = arr["ecg_raw"], arr["ecg_clean"], arr["peaks_auto"]
            self.flatline = pd.read_csv(self.dir / "ecg_flatline_spans.csv")
        if self.signals["eda"]:
            e = np.load(self.dir / "eda_arrays.npz")
            self.eda_t, self.eda_raw, self.eda_clean, self.scl = e["time_s"], e["eda_raw"], e["eda_clean"], e["scl"]
        self.rdir = review_dir(pid)
        self.tables = {k: pd.read_csv(self.rdir / f"flags_{k}.csv", keep_default_na=False)
                       for k in ("ecg", "eda") if self.signals[k]}
        self.segdec = pd.read_csv(self.rdir / "segment_decisions.csv", keep_default_na=False)

    # -- guards and saving -------------------------------------------------
    def _need_edit(self):
        if self.mode != "edit":
            raise PermissionError("view mode: reopen with mode='edit' to change anything")

    def _save_table(self, kind):
        self.tables[kind].to_csv(self.rdir / f"flags_{kind}.csv", index=False)

    def _fields(self, kind, i):
        r = self.tables[kind].iloc[i]
        return {c: str(r[c]) for c in ("decision", "new_time_s", "notes") if c in r.index}

    def set_decision(self, kind, i, decision, new_time_s="", notes=""):
        """Save one flag decision and log it."""
        self._need_edit()
        opts = ECG_DECISIONS if kind == "ecg" else EDA_DECISIONS
        if decision not in opts or decision == "":
            raise ValueError(f"decision must be one of {opts[1:]}")
        tab = self.tables[kind]
        before = self._fields(kind, i)
        tab.loc[i, "decision"] = decision
        if "new_time_s" in tab:
            tab.loc[i, "new_time_s"] = new_time_s
        tab.loc[i, "notes"] = notes
        self._save_table(kind)
        editlog.log_edit(self.pid, kind, "edit", flag_id=int(tab.loc[i, "flag_id"]), time_s=tab.loc[i, "time_s"],
                         before=before, after=self._fields(kind, i), notes=notes, reviewer=self.reviewer)

    def undo(self, kind):
        """Reverse the last edit of this signal (it stays in the log; the undo is logged as a new row)."""
        self._need_edit()
        last = editlog.last_undoable(self.pid, kind)
        if last is None:
            print("Nothing to undo.")
            return
        import json as _json
        tab = self.tables[kind]
        i = tab.index[tab["flag_id"].astype(str) == str(last["flag_id"])]
        if len(i) == 0:
            print("The flag of the last edit no longer exists.")
            return
        before, after = _json.loads(last["before"]), self._fields(kind, i[0])
        for c, v in before.items():
            tab.loc[i[0], c] = v
        self._save_table(kind)
        editlog.log_edit(self.pid, kind, "undo", flag_id=last["flag_id"], time_s=last["time_s"], before=after,
                         after=before, undoes=int(last["edit_id"]), reviewer=self.reviewer)
        print(f"Undid edit {int(last['edit_id'])} (flag {last['flag_id']}).")

    def add_flag(self, kind, time_s, end_s=None, decision="exclude_span", new_time_s="", notes=""):
        """Add a problem the automatic flags missed (found in the full check) and decide it at once."""
        self._need_edit()
        if kind == "eda":
            end = float(end_s if end_s is not None else time_s + 1)
            add_eda_exclude_span(self.pid, time_s, end, notes)
            self.tables["eda"] = pd.read_csv(self.rdir / "flags_eda.csv", keep_default_na=False)
            editlog.log_edit(self.pid, "eda", "add_flag", time_s=time_s, after={"end_s": end}, notes=notes,
                             reviewer=self.reviewer)
            return
        tab = self.tables["ecg"]
        segs = pd.read_csv(self.dir / "segments.csv", dtype={"run_id": str})
        end = float(end_s) if end_s is not None else float(time_s)
        hit = segs[(segs["start_s"] <= end) & (segs["end_s"] >= time_s)]
        row = {"flag_id": len(tab), "type": MANUAL_ECG_FLAG, "time_s": float(time_s),
               "end_s": end if end_s is not None else np.nan, "rr_ms": np.nan, "run_id": ";".join(hit["run_id"].astype(str)),
               "segment": ";".join(hit["segment"]), "group_id": -1, "decision": decision, "new_time_s": new_time_s,
               "notes": notes}
        tab = pd.concat([tab, pd.DataFrame([row]).reindex(columns=tab.columns)], ignore_index=True)
        tab["group_id"] = _group_ids(tab, C.FLAG_GROUP_GAP_S)
        self.tables["ecg"] = tab
        self._save_table("ecg")
        editlog.log_edit(self.pid, "ecg", "add_flag", flag_id=len(tab) - 1, time_s=time_s,
                         after={"decision": decision, "new_time_s": new_time_s}, notes=notes, reviewer=self.reviewer)

    # -- drawing -----------------------------------------------------------
    def corrected(self):
        """(peaks, excluded spans) after the decisions saved so far."""
        return corrected_peaks(self.tables["ecg"], self.peaks, self.flatline, self.fs, pid=self.pid)

    def _plot_range(self, kind, a, b, marks=None, title="", show=True):
        import matplotlib.pyplot as plt
        marks = marks if marks is not None else []
        if kind == "ecg":
            sa, sb = max(0, int(a * self.fs)), min(len(self.ecg_raw), int(b * self.fs))
            t = np.arange(sa, sb) / self.fs
            peaks, excl = self.corrected()
            pk = peaks[(peaks >= sa) & (peaks < sb)]
            auto = self.peaks[(self.peaks >= sa) & (self.peaks < sb)]
            fig, ax = plt.subplots(2, 1, figsize=(15, 6), sharex=True)
            ax[0].plot(t, self.ecg_raw[sa:sb], lw=0.8, color="steelblue")
            ax[0].set_ylabel("Raw ECG")
            ax[1].plot(t, self.ecg_clean[sa:sb], lw=0.8, color="black")
            ax[1].scatter(auto / self.fs, self.ecg_clean[auto], facecolors="none", edgecolors="grey", s=60,
                          label="automatic peaks")
            ax[1].scatter(pk / self.fs, self.ecg_clean[pk], color="red", s=25, zorder=3, label="peaks after your corrections")
            for x in ax:
                for _, e in excl.iterrows():
                    x.axvspan(e["start_s"], e["end_s"], color="grey", alpha=0.35)
                for t0, t1 in marks:
                    x.axvspan(t0 - 0.02, t1 + 0.02, color="orange", alpha=0.25)
            ax[1].set_ylabel("Clean ECG")
            for p, r in zip(pk[1:], np.diff(pk) / self.fs * 1000):
                ax[1].annotate(f"{r:.0f}", (p / self.fs, ax[1].get_ylim()[1]), fontsize=7, ha="right", va="top")
            ax[1].legend(loc="lower right")
        else:
            m = (self.eda_t >= a - 20) & (self.eda_t <= b + 20)
            fig, axx = plt.subplots(1, 1, figsize=(15, 4))
            axx.plot(self.eda_t[m], self.eda_raw[m], lw=0.8, alpha=0.6, label="raw")
            axx.plot(self.eda_t[m], self.eda_clean[m], lw=1, color="black", label="1 Hz low-pass")
            axx.plot(self.eda_t[m], self.scl[m], lw=1, color="green", label="SCL")
            for k, (t0, t1) in enumerate(marks):
                axx.axvspan(t0, t1, color="orange", alpha=0.25, label="flagged" if k == 0 else None)
            axx.set_ylabel("µS")
            axx.legend()
        fig.suptitle(title)
        plt.xlabel("Time (s)")
        plt.tight_layout()
        if show:
            plt.show()
        return fig

    def plot_flag(self, kind, i, show=True):
        tab = self.tables[kind]
        f = tab.iloc[i]
        t0 = float(f["time_s"])
        t1 = float(f["end_s"]) if str(f["end_s"]) not in ("", "nan") else t0
        marks, a, b = [(t0, t1)], t0, t1
        extra = ""
        if kind == "ecg" and "group_id" in tab:          # show the whole group of nearby flags
            g = tab[tab["group_id"] == f["group_id"]]
            ends = pd.to_numeric(g["end_s"], errors="coerce").fillna(pd.to_numeric(g["time_s"]))
            marks = list(zip(pd.to_numeric(g["time_s"]), ends))
            a, b = float(pd.to_numeric(g["time_s"]).min()), float(ends.max())
            extra = f" | group {int(f['group_id'])}: {len(g)} flag(s) shaded"
        return self._plot_range(kind, max(0, a - self.padding_s), b + self.padding_s, marks,
                                f"{self.pid} | {kind.upper()} flag {i + 1}/{len(tab)} | {f['type']} | "
                                f"run {f['run_id']} {f['segment']} | t = {t0:.3f} s{extra}", show)

    def plot_window(self, kind, k, show=True):
        w = read_windows(self.pid, kind).iloc[k]
        tab = self.tables[kind]
        t0 = pd.to_numeric(tab["time_s"], errors="coerce")
        t1 = pd.to_numeric(tab["end_s"], errors="coerce").fillna(t0)
        inside = tab[(t0 <= w["end_s"]) & (t1 >= w["start_s"])]
        marks = list(zip(pd.to_numeric(inside["time_s"]),
                         pd.to_numeric(inside["end_s"], errors="coerce").fillna(pd.to_numeric(inside["time_s"]))))
        return self._plot_range(kind, float(w["start_s"]), float(w["end_s"]), marks,
                                f"{self.pid} | {kind.upper()} window {k + 1} | run {w['run_id']} {w['segment']} | "
                                f"{w['quality']} ({w['pct_bad']}% unusable, {w['n_flags']} flag(s)) | "
                                f"checked: {w['checked'] or 'no'}", show)

    def plot_quality(self, kind="ecg", show=True):
        """Quality score (% unusable) of every window along the recording, coloured by label."""
        import matplotlib.pyplot as plt
        w = read_windows(self.pid, kind)
        col = {"good": "tab:green", "check": "tab:orange", "poor": "tab:red"}
        fig, ax = plt.subplots(figsize=(15, 3))
        mid = (w["start_s"].astype(float) + w["end_s"].astype(float)) / 2
        wid = (w["end_s"].astype(float) - w["start_s"].astype(float)) * 0.9
        ax.bar(mid, pd.to_numeric(w["pct_bad"]).fillna(0), width=wid, color=[col[q] for q in w["quality"]])
        done = w["checked"].astype(str) == "yes"
        ax.scatter(mid[done], np.full(int(done.sum()), -1.0), marker="s", color="black", s=12, label="checked")
        if kind == "ecg":
            for _, e in self.corrected()[1].iterrows():
                ax.axvspan(e["start_s"], e["end_s"], color="grey", alpha=0.3)
        ax.set_ylabel("% unusable")
        ax.set_xlabel("Time (s)")
        ax.set_title(f"{self.pid} {kind.upper()} quality (green good, orange check, red poor; grey = excluded)")
        ax.legend(loc="upper right")
        plt.tight_layout()
        if show:
            plt.show()
        return fig

    # -- widgets -----------------------------------------------------------
    def show(self, kind="ecg"):
        import ipywidgets as w
        from IPython.display import display, clear_output
        if kind not in self.tables:
            print(f"No {kind.upper()} recorded for {self.pid}.")
            return
        tab = self.tables[kind]
        if len(tab) == 0:
            print(f"No {kind.upper()} flags for {self.pid}.")
            return
        opts = ECG_DECISIONS if kind == "ecg" else EDA_DECISIONS
        slider = w.IntSlider(0, 0, len(tab) - 1, description="Flag", continuous_update=False)
        dec = w.Dropdown(options=opts, description="Decision")
        new_t = w.Text(description="new time s", placeholder="add/move: peak time | exclude_span: end, or start-end")
        notes = w.Text(description="Notes")
        save = w.Button(description="Save & next", button_style="success")
        undo = w.Button(description="Undo last edit")
        prev, nxt = w.Button(description="Previous"), w.Button(description="Next")
        out, status = w.Output(), w.Output()
        help_ = {"accept": "keep as is / confirm it is an artefact", "uncertain": "unsure: must be resolved before results",
                 "add_peak": "put a peak at new time s", "remove_peak": "delete the peak at this flag",
                 "move_peak": "move this peak to new time s", "exclude_span": "exclude a stretch (end, or start-end)",
                 "not_artifact": "EDA only: genuine signal, keep it"}
        hint = w.HTML()

        def refresh(_=None):
            r = tab.iloc[slider.value]
            dec.value = r["decision"] if r["decision"] in opts else ""
            new_t.value = str(r.get("new_time_s", ""))
            notes.value = str(r["notes"])
            with out:
                clear_output(wait=True)
                self.plot_flag(kind, slider.value)

        def on_dec(_=None):
            hint.value = f"<i>{help_.get(dec.value, '')}</i>"

        def do_save(_=None):
            i = slider.value
            with status:
                clear_output()
                if dec.value == "":
                    print("Choose a decision first.")
                    return
                self.set_decision(kind, i, dec.value, new_t.value, notes.value)
                st = review_status(self.pid)[f"flags_{kind}"]
                print(f"Saved flag {i + 1}: {dec.value}   ({st[0]}/{st[1]} decided)")
            if i < slider.max:
                slider.value += 1
            else:
                refresh()

        def do_undo(_=None):
            with status:
                clear_output()
                self.undo(kind)
            refresh()

        slider.observe(refresh, names="value")
        dec.observe(on_dec, names="value")
        save.on_click(do_save)
        undo.on_click(do_undo)
        prev.on_click(lambda _: setattr(slider, "value", max(0, slider.value - 1)))
        nxt.on_click(lambda _: setattr(slider, "value", min(slider.max, slider.value + 1)))
        if self.mode == "edit":
            items = [slider, out, dec, hint, new_t, notes, w.HBox([prev, save, nxt, undo]), status]
        else:
            items = [slider, out, w.HBox([prev, nxt]), w.HTML("<b>View mode: nothing can be saved.</b>")]
        display(w.VBox(items))
        refresh()

    def show_windows(self, kind="ecg"):
        """Step through every window (start at the first unchecked one) and mark each checked."""
        import ipywidgets as w
        from IPython.display import display, clear_output
        if kind not in self.tables:
            print(f"No {kind.upper()} recorded for {self.pid}.")
            return
        wins = read_windows(self.pid, kind)
        todo = np.flatnonzero(wins["checked"].astype(str) != "yes")
        slider = w.IntSlider(int(todo[0]) if len(todo) else 0, 0, len(wins) - 1, description="Window", continuous_update=False)
        notes = w.Text(description="Notes")
        ok = w.Button(description="Checked, next", button_style="success")
        prev, nxt = w.Button(description="Previous"), w.Button(description="Next")
        out, status = w.Output(), w.Output()

        def refresh(_=None):
            with out:
                clear_output(wait=True)
                self.plot_window(kind, slider.value)

        def do_ok(_=None):
            with status:
                clear_output()
                wid = read_windows(self.pid, kind).iloc[slider.value]["window_id"]
                mark_window_checked(self.pid, kind, wid, self.reviewer, notes.value)
                st = review_status(self.pid)[f"windows_{kind}"]
                print(f"Checked {wid}  ({st[0]}/{st[1]} windows). A problem the flags missed? "
                      f"Use app.add_flag('{kind}', start_s, end_s, ...) then re-open this window.")
            notes.value = ""
            if slider.value < slider.max:
                slider.value += 1
            else:
                refresh()

        slider.observe(refresh, names="value")
        ok.on_click(do_ok)
        prev.on_click(lambda _: setattr(slider, "value", max(0, slider.value - 1)))
        nxt.on_click(lambda _: setattr(slider, "value", min(slider.max, slider.value + 1)))
        if self.mode == "edit":
            items = [slider, out, notes, w.HBox([prev, ok, nxt]), status]
        else:
            items = [slider, out, w.HBox([prev, nxt]), w.HTML("<b>View mode: nothing can be saved.</b>")]
        display(w.VBox(items))
        refresh()

    def add_eda_exclude_span(self, start_s, end_s, notes=""):
        """Exclude an EDA region that has no flag (e.g. a jump the slope rule missed)."""
        self.add_flag("eda", start_s, end_s, notes=notes)

    def accept_all_remaining(self, kind):
        """Mark every un-reviewed flag as 'accept' (use only after scanning them)."""
        self._need_edit()
        tab = self.tables[kind]
        todo = tab["decision"].astype(str) == ""
        tab.loc[todo, "decision"] = "accept"
        self._save_table(kind)
        editlog.log_edit(self.pid, kind, "accept_all_remaining", after={"n_flags": int(todo.sum())},
                         reviewer=self.reviewer)

    def segment_table(self):
        return self.segdec

    def set_segment_decision(self, run_id, segment, signal, decision, reason):
        """signal: 'ecg' or 'eda'; decision: 'keep' or 'exclude'."""
        self._need_edit()
        m = (self.segdec["run_id"].astype(str) == str(run_id)) & (self.segdec["segment"] == segment)
        if not m.any():
            raise KeyError(f"No segment {run_id}/{segment}")
        before = self.segdec.loc[m, [f"{signal}_decision", "reason"]].iloc[0].to_dict()
        self.segdec.loc[m, f"{signal}_decision"] = decision
        self.segdec.loc[m, "reason"] = reason
        self.segdec.to_csv(self.rdir / "segment_decisions.csv", index=False)
        editlog.log_edit(self.pid, "segments", "segment_decision", flag_id=f"{run_id}|{segment}",
                         before=before, after={f"{signal}_decision": decision, "reason": reason}, notes=reason,
                         reviewer=self.reviewer)
