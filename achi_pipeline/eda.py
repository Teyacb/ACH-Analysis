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

    # tonic / phasic split (on the clean signal; artifacts masked later when averaging)
    try:
        scl, scr = _decompose(clean, fs_d, method, flagged)
    except ImportError:
        raise  # e.g. cvxopt not installed: stop rather than silently report zero SCRs
    except Exception as err:  # keep going; SCL falls back to the clean signal
        print(f"  EDA decomposition failed ({err}); using low-passed EDA as SCL")
        scl, scr = clean, np.zeros_like(clean)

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
    x = clean[::k]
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
