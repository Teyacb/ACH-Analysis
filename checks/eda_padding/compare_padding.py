"""EDA artefact padding check: how much data does 5 s padding remove, compared with 2 s?

For every participant this re-runs the EDA steps from the recording (1 Hz low-pass,
artefact flags, tonic / phasic split, SCRs) and saves, in
derived/participants/<id>/eda_padding/:

  padding_comparison.csv   one row per segment and padding: % of the segment removed,
                           number of artefact regions, mean SCL, SCRs per artefact-free
                           minute, phasic area per artefact-free minute
  rise_times.csv           one row per segment and padding: rise time (onset to peak) of
                           the counted SCRs (median, 90th, 99th percentile), % of rise
                           times at the 5 s look-back limit, % of gaps between SCR peaks < 5 s
  stress_mist_<run>.png    the stress MIST segment: raw EDA, tonic, phasic, SCR onsets and
                           peaks, and artefact regions, one pair of panels per padding
  artefact_closeups.png    up to 10 flagged artefacts, ~20 s centred on each: cleaned EDA,
                           tonic and phasic, with the 5 s and 2 s padded regions shaded
                           differently (does the signal settle within 2 s?)

Segments: baseline, stress MIST and non-stress MIST (the task segment of each run).
Only the AUTOMATIC artefact flags are used (no reviewer decisions), so 5 s and 2 s are
compared on equal terms. Nothing in the main pipeline outputs is changed.

Stage 1 (pipeline.preprocess) must have run first: segments.csv and runs.csv come from it.

Run from ACHI_analysis/:
    python checks/eda_padding/compare_padding.py --compare-padding               # real data, 5 s and 2 s
    python checks/eda_padding/compare_padding.py --compare-padding --synthetic   # synthetic data
    python checks/eda_padding/compare_padding.py                                 # configured padding only
    python checks/eda_padding/compare_padding.py --compare-padding --method highpass   # sensitivity check
Options: --pids ACHI_2026_901 ACHI_2026_902 (only these participants).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

PROJECT = Path(__file__).resolve().parents[2]      # ACHI_analysis/
sys.path.insert(0, str(PROJECT))
from achi_pipeline import config as C  # noqa: E402
from achi_pipeline import eda, measures  # noqa: E402
from achi_pipeline.io_utils import discover_participants, load_recording, participant_dir  # noqa: E402

COMPARE_PADDINGS_S = (5.0, 2.0)
SEGMENT_LABELS = {"stress": "stress MIST", "non-stress": "non-stress MIST"}
MAX_CLOSEUPS = 10          # artefact close-up plots per participant
CLOSEUP_WINDOW_S = 20.0    # width of each close-up, centred on the artefact


def analysis_segments(pid: str) -> pd.DataFrame:
    """Baseline plus the task segment of every stress / non-stress run, from stage 1."""
    d = participant_dir(pid)
    segs = pd.read_csv(d / "segments.csv", dtype={"run_id": str})
    runs = pd.read_csv(d / "runs.csv", dtype={"run_id": str})
    base = segs[segs["segment"] == "baseline"].head(1).assign(label="baseline")
    task = segs[segs["segment"] == "task"].merge(runs[["run_id", "run_type"]], on="run_id", how="left")
    task = task[task["run_type"].isin(SEGMENT_LABELS)]
    task = task.assign(label=task["run_type"].map(SEGMENT_LABELS))
    return pd.concat([base, task], ignore_index=True)[["run_id", "label", "start_s", "end_s"]]


def counted_scrs(scrs: pd.DataFrame, fs: float, a: float, b: float, bad: np.ndarray) -> pd.DataFrame:
    """The SCRs the pipeline counts in [a, b]: peak inside the segment, and neither the
    onset nor the peak in a flagged region (same rule as measures.scr_frequency)."""
    if scrs.empty:
        return scrs
    inside = (scrs["peak_s"] >= a) & (scrs["peak_s"] <= b)
    i_on = np.clip(np.round(scrs["onset_s"] * fs).astype(int), 0, len(bad) - 1)
    i_pk = np.clip(np.round(scrs["peak_s"] * fs).astype(int), 0, len(bad) - 1)
    return scrs[inside & ~bad[i_on] & ~bad[i_pk]]


def n_artefacts(spans: pd.DataFrame, a: float, b: float) -> int:
    """Artefact regions (after padding and merging) that overlap [a, b]."""
    return int(((spans["start_s"] < b) & (spans["end_s"] > a)).sum())


def rise_time_row(s: pd.DataFrame, fs: float) -> dict:
    """Rise-time summary of the counted SCRs in one segment."""
    rise = (s["peak_s"] - s["onset_s"]).to_numpy()
    gaps = np.diff(np.sort(s["peak_s"].to_numpy()))
    # The onset search stops 5 s before the peak, so no rise time can be longer than 5 s.
    # A rise time AT the limit (within one sample) means the true onset may be earlier.
    at_limit = rise >= C.SCR_MAX_RISE_S - 1 / fs
    return {
        "n_scr": len(rise),
        "rise_median_s": np.median(rise) if len(rise) else np.nan,
        "rise_p90_s": np.percentile(rise, 90) if len(rise) else np.nan,
        "rise_p99_s": np.percentile(rise, 99) if len(rise) else np.nan,
        "pct_rise_at_5s_limit": 100 * at_limit.mean() if len(rise) else np.nan,
        "n_gaps": len(gaps),
        "pct_gaps_under_5s": 100 * (gaps < C.SCR_MAX_RISE_S).mean() if len(gaps) else np.nan,
    }


def plot_stress_segment(pid, run_id, a, b, method, results, out_path):
    """Raw EDA + tonic (top) and phasic with SCR onsets / peaks (bottom), for each padding.
    Grey = artefact region; filled markers = counted SCRs, hollow = left out (in an artefact)."""
    fig = Figure(figsize=(16, 3.2 * 2 * len(results)))
    axes = fig.subplots(2 * len(results), 1, sharex=True)
    for k, (pad_s, res) in enumerate(results.items()):
        df, scrs = res["df"], res["scrs"]
        m = (df["time_s"] >= a) & (df["time_s"] <= b)
        t = df["time_s"][m]
        ax_top, ax_ph = axes[2 * k], axes[2 * k + 1]
        ax_top.plot(t, df["eda_raw"][m], lw=0.6, color="0.5", label="raw EDA")
        ax_top.plot(t, df["scl"][m], lw=1.2, color="tab:orange", label="tonic (SCL)")
        ax_top.set_ylabel("µS")
        ax_top.set_title(f"padding {pad_s:g} s: {res['pct']:.1f}% removed, {res['n_art']} artefact region(s), "
                         f"{len(res['counted'])} SCRs counted", fontsize=10, loc="left")
        ax_ph.plot(t, df["scr"][m], lw=0.8, color="black", label=f"phasic ({method})")
        all_s = scrs[(scrs["peak_s"] >= a) & (scrs["peak_s"] <= b)]
        kept = all_s.index.isin(res["counted"].index)
        for sel, fill, lab in ((kept, True, ""), (~kept, False, " (in artefact, not counted)")):
            s = all_s[sel]
            if s.empty:
                continue
            face = None if fill else "none"
            ax_ph.scatter(s["onset_s"], np.interp(s["onset_s"], df["time_s"], df["scr"]), s=18,
                          color="tab:blue", facecolors=face, label="onset" + lab, zorder=3)
            ax_ph.scatter(s["peak_s"], np.interp(s["peak_s"], df["time_s"], df["scr"]), s=22, marker="v",
                          color="tab:red", facecolors=face, label="peak" + lab, zorder=3)
        ax_ph.set_ylabel("µS")
        for ax in (ax_top, ax_ph):
            for _, sp in res["spans"].iterrows():
                if sp["end_s"] > a and sp["start_s"] < b:
                    ax.axvspan(max(sp["start_s"], a), min(sp["end_s"], b), color="0.3", alpha=0.25, lw=0)
            ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Time in recording (s)")
    fig.suptitle(f"{pid} {run_id}: stress MIST (grey = artefact region)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)


def pick_closeup_artefacts(raw_spans: pd.DataFrame, segs: pd.DataFrame) -> pd.DataFrame:
    """Up to MAX_CLOSEUPS flagged artefacts (before padding): those inside a baseline / MIST
    segment first, then the others, each group in time order."""
    in_seg = np.zeros(len(raw_spans), bool)
    for _, s in segs.iterrows():
        in_seg |= ((raw_spans["start_s"] < s["end_s"]) & (raw_spans["end_s"] > s["start_s"])).to_numpy()
    order = pd.concat([raw_spans[in_seg], raw_spans[~in_seg]])
    return order.head(MAX_CLOSEUPS)


def plot_closeups(pid, method, raw_spans, segs, results, out_path):
    """One row per artefact, a ~20 s window centred on it (wider if the artefact plus 5 s
    padding does not fit). Left: cleaned EDA and tonic; right: phasic. Lines: solid = run
    with 5 s padding, dashed = run with 2 s padding. Shading: red = flagged samples
    themselves, orange = 5 s padded region, blue hatched = 2 s padded region."""
    arts = pick_closeup_artefacts(raw_spans, segs)
    if arts.empty:
        return
    fig = Figure(figsize=(14, 2.6 * len(arts)))
    axes = fig.subplots(len(arts), 2, squeeze=False)
    styles = {5.0: dict(ls="-", lw=1.2), 2.0: dict(ls="--", lw=1.0)}
    shade = {5.0: dict(color="tab:orange", alpha=0.2), 2.0: dict(facecolor="none", edgecolor="tab:blue",
                                                                  hatch="///", alpha=0.6)}
    for row, (_, art) in enumerate(arts.iterrows()):
        mid = (art["start_s"] + art["end_s"]) / 2
        half = max(CLOSEUP_WINDOW_S, (art["end_s"] - art["start_s"]) + 2 * max(results) + 4) / 2
        a, b = mid - half, mid + half
        ax_eda, ax_ph = axes[row]
        for pad_s, res in results.items():
            df = res["df"]
            m = (df["time_s"] >= a) & (df["time_s"] <= b)
            st = styles.get(pad_s, dict(ls=":", lw=1.0))
            if pad_s == max(results):       # cleaned EDA is the same for both paddings: draw once
                ax_eda.plot(df["time_s"][m], df["eda_clean"][m], color="black", lw=0.9, label="cleaned EDA")
            ax_eda.plot(df["time_s"][m], df["scl"][m], color="tab:orange" if pad_s == 5.0 else "tab:blue",
                        label=f"tonic ({pad_s:g} s run)", **st)
            ax_ph.plot(df["time_s"][m], df["scr"][m], color="tab:orange" if pad_s == 5.0 else "tab:blue",
                       label=f"phasic ({pad_s:g} s run)", **st)
            for _, sp in res["spans"].iterrows():
                if sp["end_s"] > a and sp["start_s"] < b:
                    for ax in (ax_eda, ax_ph):
                        ax.axvspan(max(sp["start_s"], a), min(sp["end_s"], b), lw=0,
                                   label=f"{pad_s:g} s padded region",
                                   **shade.get(pad_s, dict(color="0.5", alpha=0.2)))
        for ax in (ax_eda, ax_ph):
            ax.axvspan(art["start_s"], art["end_s"], color="tab:red", alpha=0.3, lw=0, label="flagged samples")
            ax.set_xlim(a, b)
            ax.set_ylabel("µS")
        ax_eda.set_title(f"artefact at {art['start_s']:.1f}-{art['end_s']:.1f} s", fontsize=9, loc="left")
        if row == 0:
            for ax in (ax_eda, ax_ph):
                h, lab = ax.get_legend_handles_labels()
                keep = dict(zip(lab, h))                  # one legend entry per label
                ax.legend(keep.values(), keep.keys(), loc="upper right", fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Time in recording (s)")
    fig.suptitle(f"{pid}: artefact close-ups ({method}); does the signal settle within 2 s of the flagged samples?")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)


def run_participant(pid: str, files: dict, paddings, method: str) -> pd.DataFrame | None:
    if not (participant_dir(pid) / "segments.csv").exists():
        print(f"[{pid}] no stage-1 output (segments.csv); run pipeline.preprocess first. Skipped.")
        return None
    if not files.get("acq"):
        print(f"[{pid}] no recording found. Skipped.")
        return None
    rec, fs_raw = load_recording(files["acq"][0])
    if "EDA" not in rec:
        print(f"[{pid}] no EDA channel (looked for {C.EDA_CHANNEL_CANDIDATES}). Skipped.")
        return None
    segs = analysis_segments(pid)
    out = participant_dir(pid) / "eda_padding"
    out.mkdir(parents=True, exist_ok=True)

    # The full EDA steps run once per padding: the padding decides which samples are left
    # out, and also which samples set the mean / SD used to z-score the signal for cvxEDA.
    comp_rows, rise_rows, results = [], [], {}
    for pad_s in paddings:
        t0 = time.perf_counter()
        res = eda.process_eda(rec["EDA"].to_numpy(dtype=float), fs_raw, pad_s=pad_s, method=method)
        print(f"[{pid}] EDA steps ({method}, padding {pad_s:g} s) took {time.perf_counter() - t0:.1f} s")
        df, fs = res["eda"], res["fs"]
        bad = df["artifact"].to_numpy()                  # automatic flags, this padding
        spans = res["artifact_spans"]
        scrs = eda.find_scrs(df["scr"].to_numpy(), fs)   # on the phasic part
        results[pad_s] = {"df": df, "scrs": scrs, "bad": bad, "spans": spans}
        for _, s in segs.iterrows():
            a, b = float(s["start_s"]), float(s["end_s"])
            in_seg = (df["time_s"] >= a) & (df["time_s"] <= b)
            n, clean_min, freq = measures.scr_frequency(scrs, df, fs, a, b, bad)
            key = {"participant_id": pid, "run_id": s["run_id"], "segment": s["label"], "padding_s": pad_s,
                   "method": method}
            comp_rows.append({**key,
                              "duration_s": b - a,
                              "pct_removed": 100 * float(bad[in_seg].mean()) if in_seg.any() else np.nan,
                              "n_artefacts": n_artefacts(spans, a, b),
                              "artefact_free_min": clean_min,
                              "mean_scl_us": measures.mean_scl(df, a, b, bad),
                              "n_scr": n,
                              "scr_per_min": freq,
                              "phasic_area_per_min": measures.phasic_area_per_min(df, fs, a, b, bad)})
            rise_rows.append({**key, **rise_time_row(counted_scrs(scrs, fs, a, b, bad), fs)})

    comp = pd.DataFrame(comp_rows)
    comp.to_csv(out / "padding_comparison.csv", index=False)
    pd.DataFrame(rise_rows).to_csv(out / "rise_times.csv", index=False)

    for _, s in segs[segs["label"] == "stress MIST"].iterrows():
        a, b = float(s["start_s"]), float(s["end_s"])
        for pad_s, r in results.items():
            m = ((r["df"]["time_s"] >= a) & (r["df"]["time_s"] <= b)).to_numpy()
            r.update(n_art=n_artefacts(r["spans"], a, b),
                     pct=100 * float(r["bad"][m].mean()) if m.any() else np.nan,
                     counted=counted_scrs(r["scrs"], fs, a, b, r["bad"]))
        plot_stress_segment(pid, s["run_id"], a, b, method, results, out / f"stress_mist_{s['run_id']}.png")

    # flagged artefacts BEFORE padding (the same for every padding)
    df0 = results[paddings[0]]["df"]
    raw_spans = eda._mask_to_spans((df0["out_of_range"] | df0["too_fast"]).to_numpy(), fs)
    plot_closeups(pid, method, raw_spans, segs, results, out / "artefact_closeups.png")
    print(f"[{pid}] saved to {out}")
    return comp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare-padding", action="store_true",
                    help=f"run with {' s and '.join(f'{p:g}' for p in COMPARE_PADDINGS_S)} s padding "
                         f"(default: only config.EDA_ARTIFACT_PAD_S = {C.EDA_ARTIFACT_PAD_S:g} s)")
    ap.add_argument("--synthetic", action="store_true", help="use synthetic_data / synthetic_derived")
    ap.add_argument("--method", default=None, help=f"tonic / phasic split (default config: {C.EDA_DECOMPOSITION})")
    ap.add_argument("--pids", nargs="*", default=None, help="only these participants")
    args = ap.parse_args()

    if args.synthetic:
        C.use_synthetic()
    method = args.method or C.EDA_DECOMPOSITION
    paddings = COMPARE_PADDINGS_S if args.compare_padding else (C.EDA_ARTIFACT_PAD_S,)
    found = discover_participants()
    pids = args.pids or list(found)
    tables = [run_participant(pid, found.get(pid, {}), paddings, method) for pid in pids]
    tables = [t for t in tables if t is not None]
    if not tables:
        print("No participants processed.")
        return
    allc = pd.concat(tables, ignore_index=True)
    res_dir = C.DERIVED_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    allc.to_csv(res_dir / "eda_padding_comparison.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nMean over participants (per segment and padding):")
    print(allc.groupby(["segment", "padding_s"])[["pct_removed", "n_artefacts", "mean_scl_us", "scr_per_min",
                                                 "phasic_area_per_min"]].mean().round(3).to_string())
    print(f"\nAll participants: {res_dir / 'eda_padding_comparison.csv'}")


if __name__ == "__main__":
    main()
