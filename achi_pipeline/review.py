"""Outline 4: visual check of the signal and keep / exclude decisions.

Stage 1 writes, per participant, to derived/participants/<pid>/review/:
    flags_ecg.csv           every auto-corrected beat, residual RR flag and flatline span
                            that falls inside an analysis segment
    flags_eda.csv           every EDA artifact span inside a baseline or MIST segment
    segment_decisions.csv   one row per run x segment, with automatic % bad
A flag file is only written for a signal that was recorded. The reviewer fills the
``decision`` / ``new_time_s`` / ``notes`` columns, either by editing the CSVs or with
:class:`ReviewApp` in the notebook. Stage 3 calls :func:`apply_review` to turn the
decisions into final peaks and segment exclusions.

ReviewApp goes window by window (REVIEW_WINDOW_S in config: 10 s ECG, 60 s EDA):
    "Flagged windows"  only windows that contain a flag (do these first)
    "All windows"      every window of every analysis segment, to check unflagged signal too
In any window you can add your own edit where nothing was flagged; it is saved as an extra
row (type manual_edit for ECG, manual_span for EDA). Every change is logged in
decision_log.csv, so decisions can be overridden or undone step by step; windows you have
looked at in "All windows" mode are recorded in windows_checked_<signal>.csv.

ECG decisions (heart beats):  accept | add_peak | remove_peak | move_peak | exclude_span
                (new_time_s: the new peak time for add/move; for exclude_span either the
                 end time, or "start-end" to exclude an exact range, e.g. "512.4-518.0")
EDA decisions (skin conductance):  is_artifact (removed) | not_artifact (kept) | exclude_span
                (sheets saved before this rename may say 'accept'; it is read as is_artifact)
                (exclude_span: new_time_s = "start-end" for an exact range, or the end time,
                 or blank for the flag's own region. A missed artefact in a segment without
                 any EDA flag is added with add_eda_exclude_span(pid, start_s, end_s).)
                Excluded spans are filled in before the stage-3 tonic / phasic split and
                left out of every EDA measure, like is_artifact flags.
Segment decisions: keep | exclude, with a reason. ECG segments where artefacts or
corrected beats cover > ECG_EXCLUDE_PCT (20%) of the duration are always excluded.
"""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd

from . import config as C
from .ecg import diff_peaks
from .io_utils import participant_dir

ECG_DECISIONS = ["", "accept", "add_peak", "remove_peak", "move_peak", "exclude_span"]
EDA_DECISIONS = ["", "is_artifact", "not_artifact", "exclude_span"]
EDA_OLD_NAMES = {"accept": "is_artifact"}   # EDA "accept" was renamed is_artifact (Dec 2026)
MANUAL_EDA_SPAN = "manual_span"      # flag type of a reviewer-added EDA exclude_span row
MANUAL_ECG_EDIT = "manual_edit"      # flag type of a reviewer-added ECG decision (unflagged spot)
MANUAL_TYPE = {"ecg": MANUAL_ECG_EDIT, "eda": MANUAL_EDA_SPAN}
# decisions that can be added where nothing was flagged
MANUAL_DECISIONS = {"ecg": ["add_peak", "remove_peak", "move_peak", "exclude_span"], "eda": ["exclude_span"]}
SIGNAL_NAME = {"ecg": "ECG: heart beats (R-peaks, RR intervals, RMSSD)",
               "eda": "EDA: skin conductance (SCL, SCRs)"}
DECISION_HELP = {
    "ecg": {
        "accept": "detection / automatic correction here is right; change nothing",
        "add_peak": "a heartbeat was missed: add an R-peak at the given time",
        "remove_peak": "a detected peak is not a heartbeat: delete the peak nearest the time (within 150 ms)",
        "move_peak": "a peak is off the R wave: move it from its time to the new time",
        "exclude_span": "ECG too noisy to fix beat by beat: drop this stretch (its beats are not used)",
    },
    "eda": {
        "is_artifact": "it is an artefact: removed from SCL / SCR measures",
        "not_artifact": "it is real skin-conductance activity (e.g. a large SCR): keep it",
        "exclude_span": "remove this stretch of the signal, from a start time to an end time that you "
                        "choose. You need it when the computer flagged an artefact but didn't cover all "
                        "of it, or didn't flag it at all.",
    },
}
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
        ecg_flags = _with_manual_rows(ecg_flags, path, MANUAL_ECG_EDIT)
        ecg_flags.insert(0, "flag_id", np.arange(len(ecg_flags)))
        _write_preserving(ecg_flags, path)

    if eda_res is not None:
        eda_flags = eda_res["artifact_spans"].rename(columns={"start_s": "time_s"}).assign(type="eda_artifact")
        eda_flags = _keep_in_segments(eda_flags[["type", "time_s", "end_s"]],
                                      segments[segments["segment"].isin(EDA_SEGMENTS)])
        for col in ["decision", "new_time_s", "notes"]:
            eda_flags[col] = ""
        path = d / "flags_eda.csv"
        eda_flags = _with_manual_rows(eda_flags, path, MANUAL_EDA_SPAN)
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


def _with_manual_rows(flags, path, manual_type):
    """Keep the rows the reviewer added by hand when stage 1 is run again."""
    if path.exists():
        old = pd.read_csv(path, keep_default_na=False)
        manual = old[old["type"] == manual_type].drop(columns="flag_id", errors="ignore")
        if len(manual):
            flags = pd.concat([flags, manual.reindex(columns=flags.columns)], ignore_index=True)
    return flags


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
    """{flag file: (n reviewed, n flags)} for each recorded signal."""
    d = review_dir(pid)
    out = {}
    for sig, on in signals_recorded(pid).items():
        p = d / f"flags_{sig}.csv"
        if on and p.exists():
            df = pd.read_csv(p, keep_default_na=False)
            out[f"flags_{sig}"] = (int((df["decision"].astype(str) != "").sum()), len(df))
    return out


def is_reviewed(pid) -> bool:
    """True when stage 1 has run and every flag of every recorded signal has a decision."""
    if not (participant_dir(pid) / "stage1.json").exists():
        return False
    return all(done == total for done, total in review_status(pid).values())


def apply_ecg_decisions(peaks_auto, ecg_flags, fs, base_bad, pid="", quiet=False):
    """(peaks after the ECG decisions, bad spans = base_bad + exclude_span ranges). Peaks inside
    bad spans are kept here; apply_review drops them."""
    peaks = np.sort(np.asarray(peaks_auto, int))
    bad = [base_bad[["start_s", "end_s"]].astype(float)]
    tol = int(0.15 * fs)  # 150 ms to find the peak a decision refers to
    for _, f in ecg_flags.iterrows():
        dec = str(f["decision"]).strip()
        t = float(f["time_s"])
        raw_new = str(f["new_time_s"]).strip()
        if dec in ("", "accept"):
            continue
        if dec == "exclude_span" and "-" in raw_new[1:]:      # "start-end"
            a_s, b_s = raw_new.split("-", 1) if not raw_new.startswith("-") else raw_new[1:].split("-", 1)
            bad.append(pd.DataFrame({"start_s": [float(a_s)], "end_s": [float(b_s)]}))
            continue
        new_t = float(raw_new) if raw_new not in ("", "nan") else np.nan
        if dec == "add_peak":
            peaks = np.unique(np.append(peaks, int(round((new_t if np.isfinite(new_t) else t) * fs))))
        elif dec == "remove_peak":
            peaks = _remove_near(peaks, int(round(t * fs)), tol, quiet)
        elif dec == "move_peak":
            if not np.isfinite(new_t):
                raise ValueError(f"{pid}: flag {f['flag_id']} move_peak needs new_time_s")
            peaks = _remove_near(peaks, int(round(t * fs)), tol, quiet)
            peaks = np.unique(np.append(peaks, int(round(new_t * fs))))
        elif dec == "exclude_span":
            end = new_t if np.isfinite(new_t) else (float(f["end_s"]) if str(f["end_s"]) not in ("", "nan") else t + 1)
            bad.append(pd.DataFrame({"start_s": [min(t, end)], "end_s": [max(t, end)]}))
        else:
            raise ValueError(f"{pid}: unknown ECG decision '{dec}' (flag {f['flag_id']})")
    return peaks, pd.concat(bad, ignore_index=True)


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
        peaks, bad_spans = apply_ecg_decisions(peaks_auto, ecg_flags, fs, ecg["flatline"], pid=pid)
        # beats inside excluded spans are not usable
        peaks = peaks[~_inside(peaks / fs, bad_spans)]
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


def eda_review_spans(pid) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(not_artifact flags as time_s / end_s, exclude_span ranges as start_s / end_s) from flags_eda.csv."""
    flags = pd.read_csv(review_dir(pid) / "flags_eda.csv", keep_default_na=False)
    if "new_time_s" not in flags:                   # sheet written before exclude_span existed
        flags["new_time_s"] = ""
    dec = flags["decision"].astype(str).str.strip().replace(EDA_OLD_NAMES)
    unknown = sorted(set(dec) - set(EDA_DECISIONS))
    if unknown:
        raise ValueError(f"{pid}: unknown EDA decision(s) {unknown} in flags_eda.csv")
    ignore = flags[dec == "not_artifact"][["time_s", "end_s"]]
    spans = [dict(zip(("start_s", "end_s"), exclude_span_range(f)))
             for _, f in flags[dec == "exclude_span"].iterrows()]
    return ignore, pd.DataFrame(spans, columns=["start_s", "end_s"])


def _inside(t, spans):
    m = np.zeros(len(t), bool)
    for _, s in spans.iterrows():
        m |= (t >= s["start_s"]) & (t <= s["end_s"])
    return m


def _remove_near(peaks, target, tol, quiet=False):
    if len(peaks) == 0:
        return peaks
    j = np.argmin(np.abs(peaks - target))
    if abs(peaks[j] - target) <= tol:
        return np.delete(peaks, j)
    if not quiet:
        print(f"  no peak within tolerance of sample {target}; nothing removed")
    return peaks


# --------------------------------------------------------------------------
# Editing decisions: save / override / clear / add by hand, with an undo log
# --------------------------------------------------------------------------
EDIT_COLS = ["decision", "new_time_s", "notes"]
LOG_COLS = ["logged_at", "signal", "action", "flag_id", "before", "after", "window", "undone_at"]


def _check_kind(kind) -> str:
    k = str(kind).lower().strip()
    if k not in ("ecg", "eda"):
        raise ValueError(f"signal must be 'ecg' or 'eda', not {kind!r}")
    return k


def _flags_path(pid, kind):
    return review_dir(pid) / f"flags_{_check_kind(kind)}.csv"


def read_flags(pid, kind) -> pd.DataFrame:
    """A review sheet as text, exactly as stored, with the edit columns present."""
    f = pd.read_csv(_flags_path(pid, kind), keep_default_na=False, dtype=str)
    for c in ["flag_id", "type", "time_s", "end_s", "run_id", "segment"] + EDIT_COLS:
        if c not in f:
            f[c] = ""
    if _check_kind(kind) == "eda":
        f["decision"] = f["decision"].replace(EDA_OLD_NAMES)
    return f


def _num(x) -> float:
    try:
        v = float(str(x).strip())
    except ValueError:
        return np.nan
    return v if np.isfinite(v) else np.nan


def _parse_range(raw):
    """'512.4-518.0' -> (512.4, 518.0); anything else -> None."""
    raw = str(raw).strip()
    i = raw.find("-", 1)
    if i < 0:
        return None
    a, b = _num(raw[:i]), _num(raw[i + 1:])
    return (min(a, b), max(a, b)) if np.isfinite(a) and np.isfinite(b) else None


def exclude_span_range(row) -> tuple[float, float]:
    """(start, end) a row's exclude_span covers: new_time_s "start-end", or the end time, or
    blank for the flag's own region (1 s for a flag without an end)."""
    t = float(row["time_s"])
    raw_new = str(row.get("new_time_s", "")).strip()
    rng = _parse_range(raw_new)
    if rng is not None:
        return rng
    end = _num(raw_new)
    if not np.isfinite(end):
        end = _num(row.get("end_s", ""))
        end = end if np.isfinite(end) else t + 1
    return min(t, end), max(t, end)


def check_decision(kind, decision, new_time_s="", manual=False, time_s=None) -> None:
    """Raise ValueError with a plain message when a decision can't be saved as given."""
    kind = _check_kind(kind)
    allowed = MANUAL_DECISIONS[kind] if manual else [d for d in (ECG_DECISIONS if kind == "ecg" else EDA_DECISIONS) if d]
    other = "eda" if kind == "ecg" else "ecg"
    other_only = set(ECG_DECISIONS if other == "ecg" else EDA_DECISIONS) - set(ECG_DECISIONS if kind == "ecg" else EDA_DECISIONS)
    if decision not in allowed:
        if decision in other_only:
            raise ValueError(f"'{decision}' is an {other.upper()} decision; it can't be used on the {kind.upper()}. "
                             f"{kind.upper()} decisions: {', '.join(allowed)}")
        where = " where nothing was flagged" if manual else ""
        raise ValueError(f"'{decision or '(blank)'}' is not a {kind.upper()} decision{where}. "
                         f"Choose one of: {', '.join(allowed)}")
    nt = str(new_time_s).strip()
    if manual and not np.isfinite(_num(time_s)):
        raise ValueError("Type the time in seconds (the 'time s' box).")
    if decision == "move_peak" and not np.isfinite(_num(nt)):
        raise ValueError("move_peak needs the time to move the peak to, in seconds.")
    if decision == "add_peak" and nt and not np.isfinite(_num(nt)):
        raise ValueError("The new peak time must be a number of seconds.")
    if decision == "exclude_span":
        if manual and not nt:
            raise ValueError("exclude_span needs the end of the span, in seconds.")
        if nt and not np.isfinite(_num(nt)) and _parse_range(nt) is None:
            raise ValueError("For exclude_span type an end time (e.g. 518.0) or start-end (e.g. 512.4-518.0).")


def _segments_at(pid, kind, a, b) -> tuple[str, str]:
    segs = pd.read_csv(participant_dir(pid) / "segments.csv", dtype={"run_id": str})
    if kind == "eda":
        segs = segs[segs["segment"].isin(EDA_SEGMENTS)]
    hit = segs[(segs["start_s"] <= b) & (segs["end_s"] >= a)]
    return ";".join(hit["run_id"].astype(str)), ";".join(hit["segment"])


def _manual_extent(decision, time_s, new_time_s) -> tuple[float, float]:
    t = float(time_s)
    if decision == "exclude_span":
        rng = _parse_range(new_time_s)
        return rng if rng is not None else (min(t, float(new_time_s)), max(t, float(new_time_s)))
    if decision == "move_peak":
        n = float(new_time_s)
        return min(t, n), max(t, n)
    return t, t


def _row_dict(row) -> dict:
    return {k: ("" if (isinstance(v, float) and np.isnan(v)) else str(v)) for k, v in dict(row).items()}


def _log(pid, kind, action, flag_id="", before=None, after=None, window=None) -> None:
    path = review_dir(pid) / "decision_log.csv"
    row = {"logged_at": datetime.now().isoformat(timespec="seconds"), "signal": kind, "action": action,
           "flag_id": str(flag_id), "before": json.dumps(before) if before is not None else "",
           "after": json.dumps(after) if after is not None else "",
           "window": json.dumps(window) if window is not None else "", "undone_at": ""}
    pd.DataFrame([row], columns=LOG_COLS).to_csv(path, mode="a", header=not path.exists(), index=False)


def _read_log(pid) -> pd.DataFrame:
    path = review_dir(pid) / "decision_log.csv"
    if not path.exists():
        return pd.DataFrame(columns=LOG_COLS)
    return pd.read_csv(path, keep_default_na=False, dtype=str)


def save_decision(pid, kind, flag_id, decision, new_time_s="", notes="", time_s=None) -> None:
    """Set or override the decision of one row of a review sheet (logged, so it can be undone).
    time_s may only be changed on a row you added by hand."""
    kind = _check_kind(kind)
    if kind == "eda":
        decision = EDA_OLD_NAMES.get(decision, decision)
    flags = read_flags(pid, kind)
    m = flags["flag_id"] == str(flag_id)
    if not m.any():
        raise KeyError(f"No {kind.upper()} flag {flag_id} for {pid}")
    i = flags.index[m][0]
    manual = flags.at[i, "type"] == MANUAL_TYPE[kind]
    t = str(time_s).strip() if (manual and time_s not in (None, "")) else flags.at[i, "time_s"]
    nt = str(new_time_s).strip()
    if decision in ("accept", "is_artifact", "not_artifact", "remove_peak"):
        nt = ""                                      # not used by these decisions
    check_decision(kind, decision, nt, manual, t)
    before = _row_dict(flags.loc[i])
    flags.loc[i, EDIT_COLS] = [decision, nt, str(notes)]
    if manual:
        a, b = _manual_extent(decision, t, nt)
        run, seg = _segments_at(pid, kind, a, b)
        flags.loc[i, ["time_s", "end_s", "run_id", "segment"]] = [str(float(t)), str(b) if b != a else "", run, seg]
    after = _row_dict(flags.loc[i])
    if after == before:
        return
    flags.to_csv(_flags_path(pid, kind), index=False)
    _log(pid, kind, "override" if before["decision"] else "decide", flag_id, before, after)


def clear_decision(pid, kind, flag_id) -> None:
    """Back to undecided; a row you added by hand is deleted instead. Logged, so it can be undone."""
    kind = _check_kind(kind)
    flags = read_flags(pid, kind)
    m = flags["flag_id"] == str(flag_id)
    if not m.any():
        raise KeyError(f"No {kind.upper()} flag {flag_id} for {pid}")
    i = flags.index[m][0]
    before = _row_dict(flags.loc[i])
    if before["type"] == MANUAL_TYPE[kind]:
        flags = flags.drop(index=i)
        flags.to_csv(_flags_path(pid, kind), index=False)
        _log(pid, kind, "delete", flag_id, before, None)
        return
    if not any(before[c] for c in EDIT_COLS):
        return
    flags.loc[i, EDIT_COLS] = ["", "", ""]
    flags.to_csv(_flags_path(pid, kind), index=False)
    _log(pid, kind, "clear", flag_id, before, _row_dict(flags.loc[i]))


def add_manual_decision(pid, kind, decision, time_s, new_time_s="", notes="") -> int:
    """Add a decision where nothing was flagged. Returns its flag_id.

    ECG: add_peak (time_s = new peak), remove_peak (time_s = the peak), move_peak (time_s = the
    peak, new_time_s = where it goes), exclude_span (time_s = start, new_time_s = end or start-end).
    EDA: exclude_span only.
    """
    kind = _check_kind(kind)
    nt = str(new_time_s).strip()
    check_decision(kind, decision, nt, manual=True, time_s=time_s)
    flags = read_flags(pid, kind)
    ids = pd.to_numeric(flags["flag_id"], errors="coerce")
    fid = int(ids.max()) + 1 if ids.notna().any() else 0
    a, b = _manual_extent(decision, time_s, nt)
    run, seg = _segments_at(pid, kind, a, b)
    row = {c: "" for c in flags.columns}
    row.update({"flag_id": str(fid), "type": MANUAL_TYPE[kind], "time_s": str(float(time_s)),
                "end_s": str(b) if b != a else "", "run_id": run, "segment": seg,
                "decision": decision, "new_time_s": nt, "notes": str(notes)})
    flags = pd.concat([flags, pd.DataFrame([row])], ignore_index=True)
    flags.to_csv(_flags_path(pid, kind), index=False)
    _log(pid, kind, "add", fid, None, row)
    return fid


def add_eda_exclude_span(pid, start_s: float, end_s: float, notes: str = "") -> None:
    """Add an EDA region to exclude that has no flag (e.g. a jump the slope rule missed)."""
    add_manual_decision(pid, "eda", "exclude_span", float(start_s), f"{float(start_s)}-{float(end_s)}", notes)


def _checked_path(pid, kind):
    return review_dir(pid) / f"windows_checked_{_check_kind(kind)}.csv"


def _read_checked(pid, kind) -> pd.DataFrame:
    p = _checked_path(pid, kind)
    cols = ["run_id", "segment", "start_s", "end_s", "checked_at"]
    return pd.read_csv(p, keep_default_na=False, dtype=str) if p.exists() else pd.DataFrame(columns=cols)


def _win_key(df):
    return df["run_id"].astype(str) + "|" + df["segment"].astype(str) + "|" + \
        df["start_s"].map(lambda v: f"{_num(v):.3f}")


def _write_checked(pid, kind, win: dict, checked: bool) -> None:
    tab = _read_checked(pid, kind)
    key = f"{win['run_id']}|{win['segment']}|{float(win['start_s']):.3f}"
    tab = tab[_win_key(tab) != key] if len(tab) else tab
    if checked:
        tab = pd.concat([tab, pd.DataFrame([{"run_id": str(win["run_id"]), "segment": win["segment"],
                                             "start_s": f"{float(win['start_s']):.3f}",
                                             "end_s": f"{float(win['end_s']):.3f}",
                                             "checked_at": datetime.now().isoformat(timespec="seconds")}])],
                        ignore_index=True)
    tab.to_csv(_checked_path(pid, kind), index=False)


def set_window_checked(pid, kind, win, checked=True) -> None:
    """Record that a window has been looked at and needs no change (or take that back)."""
    kind = _check_kind(kind)
    win = {k: win[k] for k in ("run_id", "segment", "start_s", "end_s")}
    win = {k: (float(v) if k in ("start_s", "end_s") else str(v)) for k, v in win.items()}
    _write_checked(pid, kind, win, checked)
    _log(pid, kind, "check" if checked else "uncheck", window=win)


def _find_row(flags, row: dict):
    # times can be rounded to the ms when stage 1 is re-run, so match within 2 ms
    m = (flags["type"] == row["type"]) & ((flags["time_s"].map(_num) - _num(row["time_s"])).abs() <= 0.002)
    idx = list(flags.index[m])
    if len(idx) > 1:
        same = [i for i in idx if flags.at[i, "flag_id"] == row.get("flag_id")]
        idx = same or idx
    return idx[0] if idx else None


def _describe(e, before, after) -> str:
    K = e["signal"].upper()
    if e["action"] in ("check", "uncheck"):
        w = json.loads(e["window"])
        return f"{K} window {w['start_s']:.1f}-{w['end_s']:.1f} s ({w['run_id']} {w['segment']}) " \
               f"{'checked' if e['action'] == 'check' else 'unchecked'}"
    r = after or before
    dec = lambda x: (x or {}).get("decision") or "undecided"  # noqa: E731
    what = {"add": "added", "delete": "deleted", "clear": "cleared"}.get(e["action"], "set")
    return f"{K} #{e['flag_id']} ({r['type']} at {_num(r['time_s']):.2f} s) {what}: {dec(before)} -> {dec(after)}"


def undo_last(pid, kind) -> dict:
    """Undo the most recent change to this signal's review that has not been undone yet.
    Call again to go further back. Returns {"message": str, "time_s": float or None}."""
    kind = _check_kind(kind)
    log = _read_log(pid)
    cand = log[(log["signal"] == kind) & (log["action"] != "undo") & (log["undone_at"] == "")]
    if not len(cand):
        return {"message": f"Nothing to undo for the {kind.upper()}.", "time_s": None}
    j = cand.index[-1]
    e = log.loc[j]
    before = json.loads(e["before"]) if e["before"] else None
    after = json.loads(e["after"]) if e["after"] else None
    t = None
    if e["action"] in ("check", "uncheck"):
        win = json.loads(e["window"])
        _write_checked(pid, kind, win, e["action"] == "uncheck")
        t = float(win["start_s"])
    else:
        flags = read_flags(pid, kind)
        if after is None:                                    # a deleted row: put it back
            row = dict(before)
            if row.get("flag_id") in set(flags["flag_id"]):
                ids = pd.to_numeric(flags["flag_id"], errors="coerce")
                row["flag_id"] = str(int(ids.max()) + 1)
            flags = pd.concat([flags, pd.DataFrame([row]).reindex(columns=flags.columns).fillna("")],
                              ignore_index=True)
        else:
            i = _find_row(flags, after)
            if i is None:
                raise RuntimeError(f"Can't undo {_describe(e, before, after)}: that row is no longer in "
                                   f"flags_{kind}.csv (was stage 1 re-run?).")
            if before is None:                               # an added row: remove it
                flags = flags.drop(index=i)
            else:
                for c, v in before.items():
                    if c in flags.columns and c != "flag_id":
                        flags.at[i, c] = v
        flags.to_csv(_flags_path(pid, kind), index=False)
        t = _num((before or after)["time_s"])
    msg = "Undone: " + _describe(e, before, after)
    log.loc[j, "undone_at"] = datetime.now().isoformat(timespec="seconds")
    log.to_csv(review_dir(pid) / "decision_log.csv", index=False)
    _log(pid, kind, "undo", e["flag_id"], after, before, json.loads(e["window"]) if e["window"] else None)
    return {"message": msg, "time_s": t}


def decision_history(pid, kind=None) -> pd.DataFrame:
    """Every change made in the review, oldest first (undone ones have undone_at set)."""
    log = _read_log(pid)
    if kind is not None:
        log = log[log["signal"] == _check_kind(kind)]
    get = lambda s, c: s.map(lambda x: json.loads(x).get(c, "") if x else "")  # noqa: E731
    out = log[["logged_at", "signal", "action", "flag_id"]].copy()
    out["type"] = get(log["after"], "type").where(get(log["after"], "type") != "", get(log["before"], "type"))
    out["time_s"] = get(log["after"], "time_s").where(get(log["after"], "time_s") != "", get(log["before"], "time_s"))
    out["decision_before"] = get(log["before"], "decision")
    out["decision_after"] = get(log["after"], "decision")
    out["undone_at"] = log["undone_at"]
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------
# Review windows
# --------------------------------------------------------------------------
def review_windows(pid, kind, flags=None) -> pd.DataFrame:
    """Each analysis segment cut into equal windows of about REVIEW_WINDOW_S[kind] seconds.

    n_flags   flags found by stage 1 in the window;  n_todo  of those still undecided
    n_edits   decisions you added by hand;  checked  marked as looked at ("All windows" mode)
    status    "to do" = an undecided flag, or no flag/edit and not checked yet
    """
    kind = _check_kind(kind)
    segs = pd.read_csv(participant_dir(pid) / "segments.csv", dtype={"run_id": str})
    if kind == "eda":
        segs = segs[segs["segment"].isin(EDA_SEGMENTS)]
    w = float(C.REVIEW_WINDOW_S[kind])
    rows = []
    for s in segs.itertuples():
        a, b = _num(s.start_s), _num(s.end_s)
        if not (np.isfinite(a) and np.isfinite(b)) or b <= a:
            continue
        edges = np.linspace(a, b, max(1, int(round((b - a) / w))) + 1)
        for k in range(len(edges) - 1):
            rows.append({"run_id": str(s.run_id), "segment": s.segment, "start_s": float(edges[k]),
                         "end_s": float(edges[k + 1]), "last": k == len(edges) - 2})
    win = pd.DataFrame(rows, columns=["run_id", "segment", "start_s", "end_s", "last"])
    win = win.sort_values(["start_s", "end_s"], kind="stable").reset_index(drop=True)
    if flags is None:
        flags = read_flags(pid, kind) if _flags_path(pid, kind).exists() else pd.DataFrame(
            columns=["flag_id", "type", "time_s", "end_s"] + EDIT_COLS)
    t0 = flags["time_s"].map(_num).to_numpy(float)
    t1 = flags["end_s"].map(_num).to_numpy(float)
    t1 = np.where(np.isfinite(t1), t1, t0)
    manual = (flags["type"] == MANUAL_TYPE[kind]).to_numpy()
    todo = (flags["decision"].astype(str).str.strip() == "").to_numpy()
    ids = flags["flag_id"].astype(str).to_numpy()
    n_flags, n_todo, n_edits, flag_ids = [], [], [], []
    for r in win.itertuples():
        inw = ((t0 < r.end_s) | (r.last & (t0 <= r.end_s))) & (t1 >= r.start_s)
        n_flags.append(int((inw & ~manual).sum()))
        n_todo.append(int((inw & ~manual & todo).sum()))
        n_edits.append(int((inw & manual).sum()))
        flag_ids.append(list(ids[inw]))
    win["n_flags"], win["n_todo"], win["n_edits"], win["flag_ids"] = n_flags, n_todo, n_edits, flag_ids
    checked = set(_win_key(_read_checked(pid, kind)))
    win["checked"] = _win_key(win).isin(checked).to_numpy() if len(win) else []
    done = (win["n_todo"] == 0) & ((win["n_flags"] > 0) | (win["n_edits"] > 0) | win["checked"])
    win["status"] = np.where(done, "done", "to do")
    win.insert(0, "window", np.arange(1, len(win) + 1))
    return win.drop(columns="last")


# --------------------------------------------------------------------------
# Notebook reviewer (adapted from inspo/01_verify_inputs.ipynb)
# --------------------------------------------------------------------------
_COLOR = {"ecg": "#b22222", "eda": "#1f7a7a"}


def _field_hints(kind, dec, manual):
    """(time box label, new-time box label or None when that box is not used)."""
    if manual:
        return {("ecg", "add_peak"): ("new peak at (s)", None),
                ("ecg", "remove_peak"): ("peak at (s)", None),
                ("ecg", "move_peak"): ("peak now at (s)", "move to (s)"),
                ("ecg", "exclude_span"): ("span start (s)", "span end (s)"),
                ("eda", "exclude_span"): ("span start (s)", "span end (s)")}.get((kind, dec), ("time (s)", None))
    return {"add_peak": ("flag time (s)", "new peak at (s), blank = flag time"),
            "move_peak": ("flag time (s)", "move to (s), required"),
            "exclude_span": ("flag time (s)", "end (s) or start-end, blank = the flag's own span")
            }.get(dec, ("flag time (s)", None))


class ReviewApp:
    """Window-by-window reviewer for one participant. Use in Jupyter:

        app = ReviewApp("ACHI_2026_003")
        app.show("ecg")               # flagged windows first
        app.show("ecg", mode="all")   # every window, to check unflagged signal too
        app.show("eda")

    Other helpers: app.decisions("ecg"), app.history("ecg"), app.undo("ecg"),
    app.windows("ecg"), app.segment_table(), app.set_segment_decision(...).
    """

    def __init__(self, pid, padding_s=None):
        from .io_utils import participant_dir as pdir
        self.pid = pid
        self.dir = pdir(pid)
        self.context = dict(C.REVIEW_CONTEXT_S)
        if padding_s is not None:                     # old argument: context for both signals
            self.context = {"ecg": padding_s, "eda": padding_s}
        self.signals = signals_recorded(pid)
        if self.signals["ecg"]:
            arr = np.load(self.dir / "ecg_arrays.npz")
            self.fs = float(arr["fs"])
            self.ecg_raw, self.ecg_clean, self.peaks = arr["ecg_raw"], arr["ecg_clean"], arr["peaks_auto"]
        if self.signals["eda"]:
            e = np.load(self.dir / "eda_arrays.npz")
            self.eda_t, self.eda_raw, self.eda_clean, self.scl = e["time_s"], e["eda_raw"], e["eda_clean"], e["scl"]
        self.rdir = review_dir(pid)

    # ---- tables -------------------------------------------------------------
    def flags(self, kind) -> pd.DataFrame:
        return read_flags(self.pid, kind)

    def windows(self, kind, mode="all") -> pd.DataFrame:
        win = review_windows(self.pid, kind)
        return win[win["n_flags"] > 0].reset_index(drop=True) if mode == "flagged" else win

    def decisions(self, kind) -> pd.DataFrame:
        """Every row of the sheet with a decision (flags and your own edits)."""
        f = self.flags(kind)
        return f[f["decision"].str.strip() != ""].reset_index(drop=True)

    def history(self, kind=None) -> pd.DataFrame:
        return decision_history(self.pid, kind)

    def undo(self, kind) -> None:
        print(undo_last(self.pid, kind)["message"])

    @property
    def tables(self) -> dict:
        return {k: self.flags(k) for k in ("ecg", "eda") if self.signals[k] and _flags_path(self.pid, k).exists()}

    # ---- plots ----------------------------------------------------------------
    def plot_window(self, kind, win, selected=None, title=""):
        import matplotlib.pyplot as plt
        kind = _check_kind(kind)
        flags = self.flags(kind)
        ws, we = float(win["start_s"]), float(win["end_s"])
        ctx = self.context[kind]
        a, b = max(0.0, ws - ctx), we + ctx
        t0 = flags["time_s"].map(_num)
        t1 = flags["end_s"].map(_num).fillna(t0)
        near = flags[(t0 <= b) & (t1 >= a)]

        if kind == "ecg":
            fl = flags[flags["type"] == "flatline"]
            base = pd.DataFrame({"start_s": fl["time_s"].map(_num), "end_s": fl["end_s"].map(_num)})
            try:
                final, bad = apply_ecg_decisions(self.peaks, flags, self.fs, base, quiet=True)
            except ValueError as err:
                print("Could not preview the decisions:", err)
                final, bad = np.sort(self.peaks), base
            sa, sb = int(a * self.fs), min(len(self.ecg_raw), int(b * self.fs))
            t = np.arange(sa, sb) / self.fs
            fig, ax = plt.subplots(2, 1, figsize=(15, 6), sharex=True)
            ax[0].plot(t, self.ecg_raw[sa:sb], lw=0.8, color="steelblue")
            ax[0].set_ylabel("Raw ECG")
            ax[1].plot(t, self.ecg_clean[sa:sb], lw=0.8, color="black")
            inr = lambda p: p[(p >= sa) & (p < sb)]  # noqa: E731
            auto, fin = inr(np.asarray(self.peaks, int)), inr(np.asarray(final, int))
            kept, added, removed = np.intersect1d(auto, fin), np.setdiff1d(fin, auto), np.setdiff1d(auto, fin)
            ax[1].scatter(kept / self.fs, self.ecg_clean[kept], color="red", s=25, zorder=3, label="R-peaks")
            if len(added):
                ax[1].scatter(added / self.fs, self.ecg_clean[added], marker="^", color="limegreen", s=80,
                              edgecolor="black", zorder=4, label="added / moved by your decision")
            if len(removed):
                ax[1].scatter(removed / self.fs, self.ecg_clean[removed], marker="x", color="black", s=70,
                              zorder=4, label="removed by your decision")
            for p, r in zip(fin[1:], np.diff(fin) / self.fs * 1000):
                ax[1].annotate(f"{r:.0f}", (p / self.fs, 1), xycoords=("data", "axes fraction"),
                               fontsize=7, ha="right", va="top")
            for _, s in bad.iterrows():
                if s["end_s"] >= a and s["start_s"] <= b:
                    for x in ax:
                        x.axvspan(s["start_s"], s["end_s"], color="grey", alpha=0.35, hatch="//",
                                  label="excluded (signal loss / exclude_span)")
            ax[1].set_ylabel("Clean ECG")
            label_ax, axes = ax[0], ax
        else:
            m = (self.eda_t >= a) & (self.eda_t <= b)
            fig, label_ax = plt.subplots(1, 1, figsize=(15, 4))
            axes = [label_ax]
            label_ax.plot(self.eda_t[m], self.eda_raw[m], lw=0.8, alpha=0.6, label="raw")
            label_ax.plot(self.eda_t[m], self.eda_clean[m], lw=1, color="black", label="1 Hz low-pass")
            label_ax.plot(self.eda_t[m], self.scl[m], lw=1, color="green", label="SCL")
            label_ax.set_ylabel("µS")

        # flags and your own edits, coloured by their decision
        placed = []                                    # label x positions, to stagger close labels
        for _, f in near.sort_values("time_s", key=lambda c: c.map(_num)).iterrows():
            f0 = _num(f["time_s"])
            f1 = _num(f["end_s"]) if np.isfinite(_num(f["end_s"])) else f0
            dec = f["decision"].strip()
            if kind == "eda" and dec == "exclude_span":
                f0, f1 = exclude_span_range(f)
            style = {"": ("orange", 0.35, "flag: to do"),
                     "not_artifact": ("limegreen", 0.2, "kept: not an artefact"),
                     "exclude_span": ("grey", 0.35, "excluded by you")}.get(
                dec, ("tab:blue", 0.18, "removed: is_artifact" if kind == "eda" else "flag: decided"))
            if kind == "ecg" and dec == "exclude_span":
                style = ("tab:blue", 0.18, "flag: decided")   # the grey span is drawn above
            pad = 0.03 if kind == "ecg" else 0.3
            for x in axes:
                x.axvspan(f0 - pad, f1 + pad, color=style[0], alpha=style[1], label=style[2],
                          ec="black" if f["flag_id"] == selected else None,
                          lw=2 if f["flag_id"] == selected else 0)
            mark = "your edit" if f["type"] == MANUAL_TYPE[kind] else f["type"]
            x0 = max(f0, a)
            level = sum(abs(x0 - x) < 0.18 * (b - a) for x in placed[-3:])
            placed.append(x0)
            label_ax.text(x0, 1.01 + 0.09 * level, f"#{f['flag_id']} {mark}: {dec or 'TO DO'}",
                          transform=label_ax.get_xaxis_transform(), fontsize=8, va="bottom",
                          fontweight="bold" if f["flag_id"] == selected else "normal",
                          color="darkorange" if not dec else "black")
        for x in axes:
            x.axvline(ws, ls="--", color="grey", lw=1)
            x.axvline(we, ls="--", color="grey", lw=1)
            x.axvspan(a, ws, color="grey", alpha=0.07)
            x.axvspan(we, b, color="grey", alpha=0.07)
            x.set_xlim(a, b)
        h, lab = axes[-1].get_legend_handles_labels()
        h0, lab0 = label_ax.get_legend_handles_labels()
        uniq = dict(zip(lab0 + lab, h0 + h))
        axes[-1].legend(uniq.values(), uniq.keys(), loc="lower right", fontsize=8)
        fig.suptitle(title or f"{self.pid} | {kind.upper()} | run {win['run_id']} {win['segment']} | "
                     f"{ws:.1f}-{we:.1f} s   (shaded edges = context outside the window)", y=1.1)
        plt.xlabel("Time (s)")
        plt.tight_layout()
        plt.show()

    def plot_flag(self, kind, i):
        """Plot the window that holds row i of the flag sheet."""
        f = self.flags(kind).iloc[i]
        win = review_windows(self.pid, kind)
        hit = win[win["flag_ids"].map(lambda ids: f["flag_id"] in ids)]
        if not len(hit):
            print(f"Flag {f['flag_id']} is outside every review window.")
            return
        self.plot_window(kind, hit.iloc[0], selected=f["flag_id"])

    # ---- the widget -------------------------------------------------------------
    def show(self, kind="ecg", mode="flagged"):
        import ipywidgets as w
        from IPython.display import display, clear_output
        kind = _check_kind(kind)
        K = kind.upper()
        if not self.signals.get(kind) or not _flags_path(self.pid, kind).exists():
            print(f"No {K} recorded for {self.pid}.")
            return
        no_flags = False
        if mode == "flagged" and not (review_windows(self.pid, kind)["n_flags"] > 0).any():
            mode, no_flags = "all", True               # nothing flagged: go window by window through all
        color = _COLOR[kind]
        all_decs =[d for d in (ECG_DECISIONS if kind == "ecg" else EDA_DECISIONS) if d]
        new_label = "➕ New artifact" if kind == "eda" else f"➕ New {K} edit here"
        help_items = "".join(f"<li><code>{d}</code>: {DECISION_HELP[kind][d]}</li>" for d in all_decs)
        header = w.HTML(
            f"<div style='border-left:8px solid {color};padding:6px 12px;background:#f6f6f6'>"
            f"<span style='color:{color};font-size:16px;font-weight:bold'>{K} review</span> "
            f"&nbsp;{SIGNAL_NAME[kind]}<br><span style='font-size:12px'>Decisions made in this panel only "
            f"change the {K}. {K} decisions:</span><ul style='margin:2px 0;font-size:12px'>{help_items}</ul>"
            f"<span style='font-size:12px'>Where nothing is flagged you can add: "
            f"{', '.join(MANUAL_DECISIONS[kind])} (choose <i>{new_label}</i> in Edit).</span></div>")
        wide, lab = w.Layout(width="820px"), {"description_width": "150px"}
        mode_w = w.ToggleButtons(options=[("Flagged windows", "flagged"), ("All windows", "all")],
                                 value=mode, description="Show", style={"description_width": "50px"})
        slider = w.IntSlider(min=1, max=1, value=1, description="Window", continuous_update=False,
                             layout=w.Layout(width="500px"))
        prev_b, next_b = w.Button(description="◀ Previous"), w.Button(description="Next ▶")
        todo_b = w.Button(description="Next to do ▶▶", tooltip="next window with an undecided flag "
                                                                "(or, in All windows mode, not checked yet)")
        progress, info, table = w.HTML(), w.HTML(), w.HTML()
        plot_out, status = w.Output(), w.Output()
        target = w.Dropdown(description="Edit", layout=wide, style=lab)
        dec_w = w.Dropdown(description=f"{K} decision", layout=wide, style=lab)
        time_w = w.Text(description="time (s)", layout=wide, style=lab)
        new_w = w.Text(description="new time (s)", layout=wide, style=lab)
        notes_w = w.Text(description="Notes", layout=wide, style=lab)
        save_b = w.Button(description="Save decision", button_style="success", icon="check")
        clear_b = w.Button(description="Clear this decision", button_style="warning",
                           tooltip="back to undecided (a row you added is deleted)")
        check_b = w.Button(description="Mark window checked", icon="eye")
        undo_b = w.Button(description=f"Undo last {K} change", button_style="danger", icon="undo",
                          tooltip="go back one change; press again to go further back")
        st = {"wins": None, "busy": False, "flags": None}
        NEW = "__new__"

        def cur_win():
            wins = st["wins"]
            return None if wins is None or not len(wins) else wins.iloc[slider.value - 1]

        def is_manual(sel):
            if sel == NEW:
                return True
            f = st["flags"]
            r = f[f["flag_id"] == sel]
            return len(r) and r.iloc[0]["type"] == MANUAL_TYPE[kind]

        def set_hints(*_):
            sel = target.value
            t_lab, n_lab = _field_hints(kind, dec_w.value, is_manual(sel))
            time_w.description = t_lab
            time_w.disabled = not is_manual(sel)
            new_w.disabled = n_lab is None
            new_w.description = "new time (s)" if n_lab is None else n_lab.split(",")[0]
            new_w.placeholder = "" if n_lab is None else n_lab
            if n_lab is None:
                new_w.value = ""

        def fill_form(*_):
            if st["busy"]:
                return
            st["busy"] = True
            sel = target.value
            manual = is_manual(sel)
            opts = MANUAL_DECISIONS[kind] if manual else all_decs
            dec_w.options = [("— choose —", "")] + [(d if kind == "eda" else f"{d}  ({DECISION_HELP[kind][d]})", d)
                                                   for d in opts]
            if sel == NEW or sel is None:
                dec_w.value, time_w.value, new_w.value, notes_w.value = "", "", "", ""
            else:
                r = st["flags"][st["flags"]["flag_id"] == sel].iloc[0]
                dec_w.value = r["decision"] if r["decision"] in opts else ""
                time_w.value, new_w.value, notes_w.value = r["time_s"], r["new_time_s"], r["notes"]
            clear_b.disabled = sel == NEW
            st["busy"] = False
            set_hints()

        def redraw(select=None, replot=True):
            st["busy"] = True
            st["flags"] = flags = self.flags(kind)
            allw = review_windows(self.pid, kind, flags)
            wins = allw[allw["n_flags"] > 0].reset_index(drop=True) if mode_w.value == "flagged" else allw
            st["wins"] = wins
            auto = flags[flags["type"] != MANUAL_TYPE[kind]]
            n_dec = int((auto["decision"].str.strip() != "").sum())
            fl = allw[allw["n_flags"] > 0]
            progress.value = (
                f"<b style='color:{color}'>{K} progress</b>: flags decided {n_dec}/{len(auto)} &nbsp;·&nbsp; "
                f"flagged windows done {int((fl['status'] == 'done').sum())}/{len(fl)} &nbsp;·&nbsp; "
                f"all windows done {int((allw['status'] == 'done').sum())}/{len(allw)}"
                f" &nbsp;·&nbsp; your own edits: {int((flags['type'] == MANUAL_TYPE[kind]).sum())}")
            if no_flags and not len(fl):
                progress.value += (f"<br><i>Nothing was flagged in the {K}, so all windows are shown. Look "
                                   f"through each one and press <b>Mark window checked</b>.</i>")
            slider.max = max(len(wins), 1)
            slider.value = min(slider.value, slider.max)
            st["busy"] = False
            win = cur_win()
            if win is None:
                info.value = (f"<b>No flagged {K} windows.</b> Switch to <i>All windows</i> to look through "
                              f"the whole signal.")
                table.value, target.options = "", []
                with plot_out:
                    clear_output()
                return
            mode_txt = "flagged windows" if mode_w.value == "flagged" else "all windows"
            state = ("<span style='color:darkorange'><b>to do</b></span>" if win["status"] == "to do"
                     else "<span style='color:green'><b>done</b></span>")
            info.value = (f"<b>Window {slider.value} of {len(wins)}</b> ({mode_txt}) &nbsp;·&nbsp; run "
                          f"{win['run_id']} {win['segment']} &nbsp;·&nbsp; {win['start_s']:.1f}-{win['end_s']:.1f} s"
                          f" &nbsp;·&nbsp; flags: {win['n_flags']} ({win['n_todo']} to do) &nbsp;·&nbsp; "
                          f"your edits: {win['n_edits']} &nbsp;·&nbsp; {'checked ✓' if win['checked'] else 'not checked'}"
                          f" &nbsp;·&nbsp; {state}")
            check_b.description = "Unmark window checked" if win["checked"] else "Mark window checked"
            rows = flags[flags["flag_id"].isin(win["flag_ids"])]
            if len(rows):
                show_t = rows[["flag_id", "type", "time_s", "end_s", "decision", "new_time_s", "notes"]].copy()
                show_t["decision"] = show_t["decision"].replace("", "TO DO")
                table.value = (f"<b>Decisions in this window ({K})</b>" +
                               show_t.to_html(index=False, border=0, classes="table"))
            else:
                table.value = f"<i>Nothing flagged in this window. If the {K} looks fine, mark it checked; " \
                              f"otherwise add one with {new_label}.</i>"
            opts = [(f"#{r.flag_id}  {'your edit' if r.type == MANUAL_TYPE[kind] else r.type} at "
                     f"{_num(r.time_s):.2f} s   [{r.decision or 'TO DO'}]", r.flag_id) for r in rows.itertuples()]
            opts.append((new_label if kind == "eda" else f"{new_label} (where nothing is flagged)", NEW))
            st["busy"] = True
            target.options = opts
            ids = [v for _, v in opts]
            if select not in ids:
                todo = [r.flag_id for r in rows.itertuples() if not r.decision and r.type != MANUAL_TYPE[kind]]
                select = todo[0] if todo else ids[0]
            target.value = select
            st["busy"] = False
            fill_form()
            if replot:
                with plot_out:
                    clear_output(wait=True)
                    self.plot_window(kind, win, selected=target.value)

        def go_to_time(t):
            wins = st["wins"]
            if t is None or wins is None or not len(wins):
                return
            hit = np.flatnonzero((wins["start_s"] <= t + 1e-6).to_numpy() & (wins["end_s"] >= t - 1e-6).to_numpy())
            if len(hit):
                st["busy"] = True
                slider.value = int(hit[0]) + 1
                st["busy"] = False

        def on_slider(_):
            if not st["busy"]:
                with status:
                    clear_output()
                redraw()

        def on_mode(_):
            win = cur_win()
            st["busy"] = True
            slider.value = 1
            st["busy"] = False
            redraw(replot=False)
            if win is not None:
                go_to_time(float(win["start_s"]))
            redraw()

        def on_target(_):
            if st["busy"]:
                return
            fill_form()
            win = cur_win()
            if win is not None:
                with plot_out:
                    clear_output(wait=True)
                    self.plot_window(kind, win, selected=target.value)

        def do_save(_):
            sel = target.value
            with status:
                clear_output()
                try:
                    if sel == NEW:
                        fid = add_manual_decision(self.pid, kind, dec_w.value, time_w.value, new_w.value,
                                                  notes_w.value)
                        print(f"Added your {K} edit #{fid}: {dec_w.value}")
                        sel = str(fid)
                    else:
                        before = st["flags"][st["flags"]["flag_id"] == sel].iloc[0]["decision"]
                        save_decision(self.pid, kind, sel, dec_w.value, new_w.value, notes_w.value,
                                      time_s=time_w.value)
                        verb = f"overrode '{before}' with" if before and before != dec_w.value else "saved"
                        print(f"{K} #{sel}: {verb} '{dec_w.value}'")
                except (ValueError, KeyError) as err:
                    print("Not saved:", err)
                    return
            # move on to the next undecided flag in this window, if any
            redraw(select=None if sel != NEW and not is_manual(sel) else sel)
            win = cur_win()
            if win is not None and win["status"] == "done":
                with status:
                    print("This window is done. Press 'Next to do ▶▶' to continue.")

        def do_clear(_):
            sel = target.value
            if sel in (None, NEW):
                return
            with status:
                clear_output()
                manual = is_manual(sel)
                clear_decision(self.pid, kind, sel)
                print(f"{K} #{sel}: {'your edit deleted' if manual else 'decision cleared (undecided again)'}")
            redraw()

        def do_check(_):
            win = cur_win()
            if win is None:
                return
            set_window_checked(self.pid, kind, win, not win["checked"])
            with status:
                clear_output()
                print(f"{K} window {win['start_s']:.1f}-{win['end_s']:.1f} s "
                      f"{'unmarked' if win['checked'] else 'marked as checked'}.")
            redraw(select=target.value, replot=False)

        def do_undo(_):
            with status:
                clear_output()
                try:
                    res = undo_last(self.pid, kind)
                except RuntimeError as err:
                    print(err)
                    return
                print(res["message"])
            redraw(replot=False)
            go_to_time(res["time_s"])
            redraw()

        def step(d):
            slider.value = min(slider.max, max(1, slider.value + d))

        def next_todo(_):
            wins = st["wins"]
            if wins is None or not len(wins):
                return
            todo = np.flatnonzero((wins["status"] == "to do").to_numpy()) + 1
            if not len(todo):
                with status:
                    clear_output()
                    print(f"No {K} windows left to do in this mode.")
                return
            later = todo[todo > slider.value]
            slider.value = int(later[0] if len(later) else todo[0])

        slider.observe(on_slider, names="value")
        mode_w.observe(on_mode, names="value")
        target.observe(on_target, names="value")
        dec_w.observe(set_hints, names="value")
        save_b.on_click(do_save)
        clear_b.on_click(do_clear)
        check_b.on_click(do_check)
        undo_b.on_click(do_undo)
        prev_b.on_click(lambda _: step(-1))
        next_b.on_click(lambda _: step(1))
        todo_b.on_click(next_todo)

        display(w.VBox([header, mode_w, progress, w.HBox([slider, prev_b, next_b, todo_b]), info, plot_out,
                        table, target, dec_w, time_w, new_w, notes_w,
                        w.HBox([save_b, clear_b, check_b, undo_b]), status]))
        redraw()

    # ---- other helpers -----------------------------------------------------------
    def add_eda_exclude_span(self, start_s, end_s, notes=""):
        """Exclude an EDA region that has no flag (e.g. a jump the slope rule missed)."""
        add_eda_exclude_span(self.pid, start_s, end_s, notes)

    def accept_all_remaining(self, kind):
        """Mark every undecided flag as 'accept' (ECG) or 'is_artifact' (EDA); use only after
        scanning them. Each is logged."""
        f = self.flags(kind)
        dec = "is_artifact" if _check_kind(kind) == "eda" else "accept"
        for fid in f.loc[f["decision"].str.strip() == "", "flag_id"]:
            save_decision(self.pid, kind, fid, dec, notes="accepted in bulk")

    def segment_table(self):
        return pd.read_csv(self.rdir / "segment_decisions.csv", keep_default_na=False)

    def set_segment_decision(self, run_id, segment, signal, decision, reason):
        """signal: 'ecg' or 'eda'; decision: 'keep' or 'exclude'."""
        signal = _check_kind(signal)
        if decision not in ("keep", "exclude", ""):
            raise ValueError("segment decision must be 'keep' or 'exclude'")
        segdec = self.segment_table()
        m = (segdec["run_id"].astype(str) == str(run_id)) & (segdec["segment"] == segment)
        if not m.any():
            raise KeyError(f"No segment {run_id}/{segment}")
        segdec.loc[m, f"{signal}_decision"] = decision
        segdec.loc[m, "reason"] = reason
        segdec.to_csv(self.rdir / "segment_decisions.csv", index=False)
