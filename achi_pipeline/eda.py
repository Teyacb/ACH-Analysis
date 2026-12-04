"""Outline 3: clean EDA, flag artifacts (Kleckner et al., 2018), split SCL / SCR, count SCRs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import neurokit2 as nk
from scipy.signal import find_peaks

from . import config as C


def process_eda(eda_raw: np.ndarray, fs: float, pad_s: float | None = None, method: str | None = None) -> dict:
    """Return a DataFrame at EDA_TARGET_FS with columns time_s, eda_raw, eda_clean,
    scl, scr, artifact (bool), plus the artifact spans.

    pad_s: artefact padding in seconds (default config.EDA_ARTIFACT_PAD_S).
    method: tonic / phasic split (default config.EDA_DECOMPOSITION).
    Both can be changed here so the padding comparison can run the same steps with 2 s.
    """
    pad_s = C.EDA_ARTIFACT_PAD_S if pad_s is None else pad_s
    method = C.EDA_DECOMPOSITION if method is None else method
    eda_raw = np.asarray(eda_raw, dtype=float)
    # 1 Hz low-pass on the whole recording (4th-order Butterworth, zero phase)
    eda_lp = nk.signal_filter(eda_raw, sampling_rate=fs, highcut=C.EDA_LOWPASS_HZ,
                              method="butterworth", order=4)
    # downsample: content is < 1 Hz, so 50 Hz keeps everything
    step = max(1, int(round(fs / C.EDA_TARGET_FS)))
    fs_d = fs / step
    raw_d = eda_raw[::step]
    clean = eda_lp[::step]
    t = np.arange(len(clean)) / fs_d

    # Kleckner rules
    out_of_range = clean < C.EDA_MIN_US
    if C.EDA_MAX_US is not None:
        out_of_range |= clean > C.EDA_MAX_US
    slope = np.abs(np.gradient(clean) * fs_d)
    too_fast = slope > C.EDA_MAX_SLOPE_US_PER_S
    flagged = pad_flags(out_of_range | too_fast, pad_s, fs_d)

    # tonic / phasic split, with the flagged samples filled in first (see split_tonic_phasic).
    # Stage 3 repeats this split with the reviewer's decisions.
    scl, scr = split_tonic_phasic(clean, fs_d, flagged, method)

    df = pd.DataFrame({"time_s": t, "eda_raw": raw_d.astype(np.float32), "eda_clean": clean.astype(np.float32),
                       "scl": scl.astype(np.float32), "scr": scr.astype(np.float32), "artifact": flagged,
                       "out_of_range": out_of_range, "too_fast": too_fast})
    spans = _mask_to_spans(flagged, fs_d)
    return {"eda": df, "fs": fs_d, "artifact_spans": spans}


def pad_flags(flagged: np.ndarray, pad_s: float, fs: float) -> np.ndarray:
    """Every flagged sample also flags pad_s seconds before and after it.

    Sliding a window of ones over the flags does this in one step, and regions that come
    closer than 2 * pad_s merge into one region automatically.
    """
    flagged = np.asarray(flagged, dtype=bool)
    pad = int(round(pad_s * fs))
    if pad and flagged.any():
        kernel = np.ones(2 * pad + 1)
        flagged = np.convolve(flagged.astype(float), kernel, mode="same") > 0
    return flagged


def fill_flagged(x: np.ndarray, flagged: np.ndarray) -> np.ndarray:
    """Replace flagged samples with a straight line between the good samples on either side
    (before the first / after the last good sample: that sample's value, held flat)."""
    x = np.asarray(x, dtype=float).copy()
    flagged = np.asarray(flagged, dtype=bool)
    if flagged.any() and not flagged.all():
        i = np.arange(len(x))
        x[flagged] = np.interp(i[flagged], i[~flagged], x[~flagged])
    return x


def split_tonic_phasic(clean: np.ndarray, fs: float, flagged: np.ndarray,
                       method: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Tonic (SCL) and phasic parts of the clean EDA, with artefacts filled in first.

    An artefact left in the signal does not stay inside its flagged region: cvxEDA explains
    a sudden jump with a huge phasic burst plus a tonic level far below zero, spread over
    ~15-20 s on each side (and the 0.05 Hz high-pass rings around it too). Filling the
    flagged samples with straight lines first keeps the split clean next to the artefact.
    The filled samples are only a bridge: they stay flagged and are left out of every measure.
    Both methods get the same filling, so the high-pass sensitivity check stays comparable.
    """
    method = C.EDA_DECOMPOSITION if method is None else method
    filled = fill_flagged(clean, flagged)
    try:
        return _decompose(filled, fs, method, flagged)
    except ImportError:
        raise  # e.g. cvxopt not installed: stop rather than silently report zero SCRs
    except Exception as err:  # keep going; SCL falls back to the clean signal
        print(f"  EDA decomposition failed ({err}); using low-passed EDA as SCL")
        return filled, np.zeros_like(filled)


def check_split(scl: np.ndarray, scr: np.ndarray, time_s: np.ndarray, bad: np.ndarray,
                segments: pd.DataFrame, real_scr: np.ndarray | None = None) -> pd.DataFrame:
    """Impossible tonic / phasic values inside the analysed segments, outside excluded samples.

    Tonic below 0 µS cannot happen in skin conductance, and phasic above PHASIC_MAX_US is far
    larger than a normal SCR; both mean the split went wrong (usually an artefact that was
    not flagged). segments: run_id, segment, start_s, end_s of the segments that are used.
    real_scr: samples the reviewer marked not_artifact (a genuine large SCR). The phasic
    limit is not applied there, because the reviewer has already looked at it; the tonic
    < 0 check still is. Returns one row per problem stretch (empty = all fine).
    """
    too_big = scr > C.PHASIC_MAX_US
    if real_scr is not None:
        too_big &= ~np.asarray(real_scr, dtype=bool)
    problem = ((scl < 0) | too_big) & ~np.asarray(bad, dtype=bool)
    fs = 1 / (time_s[1] - time_s[0]) if len(time_s) > 1 else 1.0
    rows = []
    for _, s in segments.iterrows():
        in_seg = (time_s >= s["start_s"]) & (time_s <= s["end_s"])
        for _, sp in _mask_to_spans(problem & in_seg, fs).iterrows():
            m = (time_s >= sp["start_s"]) & (time_s < sp["end_s"])
            rows.append({"run_id": s["run_id"], "segment": s["segment"], "start_s": round(sp["start_s"], 1),
                         "end_s": round(sp["end_s"], 1), "tonic_min_us": round(float(scl[m].min()), 2),
                         "phasic_max_us": round(float(scr[m].max()), 2)})
    return pd.DataFrame(rows, columns=["run_id", "segment", "start_s", "end_s", "tonic_min_us", "phasic_max_us"])


def _decompose(clean: np.ndarray, fs: float, method: str, flagged: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split the clean EDA into tonic (SCL) and phasic parts, both at the input rate fs.

    flagged: artefact samples (after padding); only used for the cvxEDA z-score.
    """
    if method.lower() != "cvxeda":
        # e.g. "highpass": fast enough to run at the full 50 Hz
        comp = nk.eda_phasic(clean, sampling_rate=fs, method=method)
        return comp["EDA_Tonic"].to_numpy(), comp["EDA_Phasic"].to_numpy()
    # cvxEDA: keep every k-th sample to reach EDA_CVXEDA_FS. The signal is already
    # low-passed at 1 Hz, so nothing is lost by taking samples at 10 Hz or more.
    k = max(1, int(round(fs / C.EDA_CVXEDA_FS)))
    t = np.arange(len(clean)) / fs
    t_k = t[::k]
    x = np.asarray(clean, dtype=float)[::k]          # cvxopt needs float64
    ok = ~np.asarray(flagged, dtype=bool)[::k]       # samples outside artefact regions
    # z-score first, as in Greco et al.'s (2016) example: cvxEDA's penalty settings (how
    # few responses, how smooth the SCL) were chosen for a signal with mean 0 and SD 1,
    # so in raw µS they would act differently for people with high or low skin conductance.
    # Mean and SD come from the non-flagged samples only, so one large artefact cannot
    # inflate the SD; the z-score itself is still applied to the whole signal.
    ref = x[ok] if ok.any() else x
    mean, sd = float(np.mean(ref)), float(np.std(ref))
    comp = nk.eda_phasic((x - mean) / sd, sampling_rate=fs / k, method="cvxeda")
    # back to µS, so the 0.05 µS SCR threshold and the SCL values stay in µS: the phasic
    # part only needs rescaling (it starts at 0); the tonic part also gets the mean back
    phasic_k = comp["EDA_Phasic"].to_numpy() * sd
    tonic_k = comp["EDA_Tonic"].to_numpy() * sd + mean
    # put both parts back on the full time axis (straight lines between the slower samples)
    tonic = np.interp(t, t_k, tonic_k)
    phasic = np.interp(t, t_k, phasic_k)
    return tonic, phasic


def _mask_to_spans(mask: np.ndarray, fs: float) -> pd.DataFrame:
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return pd.DataFrame({"start_s": s / fs, "end_s": e / fs})


def find_scrs(x: np.ndarray, fs: float) -> pd.DataFrame:
    """Every SCR in the phasic EDA, as onset-to-peak rises (Boucsein et al., 2012).

    Each local peak is one SCR, so overlapping responses count separately. The onset is
    the lowest point since the previous accepted peak, looking back at most SCR_MAX_RISE_S.
    Only rises of at least SCR_MIN_AMPLITUDE_US are kept. A rejected peak (a small notch on
    a rise) does not move the onset search, so it cannot split one SCR into two too-small ones.
    """
    x = np.asarray(x, dtype=float)
    peaks, _ = find_peaks(x)            # every local maximum is a candidate SCR peak
    rows, prev = [], 0                  # prev = sample of the last accepted SCR peak
    back = int(round(C.SCR_MAX_RISE_S * fs))
    for p in peaks:
        # search window: 5 s before the peak, or since the previous SCR peak if that is closer
        a = max(prev, p - back)
        if p > a:
            onset = a + int(np.argmin(x[a:p]))     # lowest point in the window
            amp = x[p] - x[onset]                  # rise from onset to peak (µS)
            if amp >= C.SCR_MIN_AMPLITUDE_US:
                rows.append({"onset_s": onset / fs, "peak_s": p / fs, "amplitude_us": amp})
                prev = p
    return pd.DataFrame(rows, columns=["onset_s", "peak_s", "amplitude_us"])
