"""
05_signal_quality_comparison.py

Quantitative signal-quality comparison between the Xsens Full-Body Motion Dataset
and public fall datasets (UP-Fall, UMAFall, GSTRIDE), added in response to
Reviewer 2. Also regenerates the comparison figures (Figs 7-8 of the revised
manuscript) with the corrected "Xsens" spelling, sampling rates in the legends, and
only placement-matched sensor pairs.

Run in Google Colab:
    from google.colab import drive; drive.mount('/content/drive')
    !python 05_signal_quality_comparison.py --selftest      # metric sanity check
    !python 05_signal_quality_comparison.py                 # full run

Outputs (in OUT_DIR):
    signal_quality_windows.csv   one row per analysed window
    signal_quality_summary.csv   median [IQR] per dataset / activity / location
    signal_quality_table.tex     rows to paste into Table 4 of main.tex
    fig_adl_comparison.pdf, fig_falls_all_directions.pdf

Metrics (all on the acceleration magnitude, in m/s^2):
    * Every signal is first harmonised: converted to m/s^2, resampled with an
      anti-aliasing polyphase filter to FS_COMMON = 20 Hz (about the lowest
      effective sampling rate among the compared datasets) and band-passed
      0.3-8 Hz (removes gravity/orientation offsets that differ between free and
      raw acceleration). Metrics are therefore computed
      on the same bandwidth for every dataset.
    * noise_floor : SD of the harmonised magnitude during static postures
                    (quiet standing / lying); lower = less sensor noise.
    * sparc       : spectral arc length (Balasubramanian et al. 2015), fc = 8 Hz;
                    closer to 0 = smoother.
    * fs_effective: median sampling rate measured from the timestamps (native).
The same metrics at native sampling rate are also written (suffix _native) so the
effect of harmonisation can be inspected.
"""
import argparse
import glob
import os
import re
from fractions import Fraction

import numpy as np
import pandas as pd
from scipy import signal

# ------------------------------------------------------------------ CONFIG
DRIVE = "/content/drive/MyDrive"
# Working copy on Drive: Participant_*/Segment Acceleration.csv (No-Walker; "_W" = Walker).
# For the published layout use f"{DRIVE}/XSens_FullBody_MotionDataset/Participant_*/No-Walker/Segment Acceleration.csv".
XSENS_GLOB = f"{DRIVE}/Fall Detection_BRL/Datos - copia/Participant_*/Segment Acceleration.csv"
EXT = f"{DRIVE}/Fall Detection_BRL/external"
UPFALL_CSV = f"{EXT}/UP-Fall/CompleteDataSet.csv"         # two header rows
UMAFALL_DIR = f"{EXT}/UMAFall"                            # UMAFall_Subject_*.csv
GSTRIDE_DIR = f"{EXT}/GSTRIDE"                            # IMU/*.csv (accX..accZ m/s^2, timestamp s)
OUT_DIR = f"{DRIVE}/Fall Detection_BRL/signal_quality_out"

FS_XSENS = 120.0
FS_COMMON = 20.0
BAND = (0.3, 8.0)
G = 9.80665
WALK_WIN_S = 5.0          # walking analysed in non-overlapping 5 s windows
FALL_WIN_S = 2.0          # falls analysed in a 2 s window centred on the peak
STATIC_WIN_S = 5.0

# Xsens columns per location (prefix of "<name> x/y/z"); the ankle is the Prop Tracker.
XSENS_LOC = {"ankle": "Prop Tracker 1", "wrist": "Left Forearm", "foot": "Left Foot",
             "waist": "Pelvis"}
XSENS_ACT = {"walk": ["Walk"], "static": ["Stand", "Lay_B", "Lay_F"],
             "fall_backward": ["Fall_B"], "fall_forward": ["Fall_F"],
             "fall_lateral": ["Fall_L", "Fall_R"]}

# UP-Fall: Activity codes from Martinez-Villasenor et al. 2019.
UPFALL_LOC = {"ankle": "AnkleAccelerometer", "wrist": "WristAccelerometer",
              "waist": "BeltAccelerometer"}
UPFALL_ACT = {"walk": [6], "static": [7, 11], "fall_backward": [3],
              "fall_forward": [1, 2], "fall_lateral": [4]}

# UMAFall: activity is parsed from the file name; sensor IDs as listed in each file
# header (check "% Sensor ID" lines in your copy and adjust).
UMAFALL_LOC = {"ankle": "ANKLE", "wrist": "WRIST", "waist": "WAIST"}
UMAFALL_ACT = {"walk": ["Walking"], "static": [],
               "fall_backward": ["backwardFall"], "fall_forward": ["forwardFall"],
               "fall_lateral": ["lateralFall"]}
# ------------------------------------------------------------------ METRICS


def harmonise(acc, fs, fs_out=FS_COMMON):
    """acc: (N,3) m/s^2 -> anti-aliased resample to fs_out, band-pass, magnitude."""
    if fs_out is not None and abs(fs - fs_out) > 1e-6:
        r = Fraction(fs_out / fs).limit_denominator(1000)
        acc = signal.resample_poly(acc, r.numerator, r.denominator, axis=0, padtype="line")
        fs = fs_out
    sos = signal.butter(2, [BAND[0], min(BAND[1], 0.45 * fs)], btype="band", fs=fs, output="sos")
    return np.linalg.norm(signal.sosfiltfilt(sos, acc, axis=0), axis=1)


def sparc(x, fs, fc=BAND[1], amp_th=0.05, padlevel=4):
    nfft = int(2 ** (np.ceil(np.log2(len(x))) + padlevel))
    f = np.arange(0, fs, fs / nfft)
    mag = np.abs(np.fft.fft(x - x.mean(), nfft))
    mag = mag / mag.max()
    keep = f <= fc
    f, mag = f[keep], mag[keep]
    idx = np.nonzero(mag >= amp_th)[0]
    f, mag = f[idx[0]: idx[-1] + 1], mag[idx[0]: idx[-1] + 1]
    if len(f) < 2:
        return np.nan
    return -np.sum(np.sqrt((np.diff(f) / (f[-1] - f[0])) ** 2 + np.diff(mag) ** 2))



def window_metrics(acc, fs, static):
    out = {"fs_effective": fs}
    for suffix, fs_out in (("", FS_COMMON), ("_native", None)):
        m = harmonise(acc, fs, fs_out)
        f = FS_COMMON if fs_out else fs
        if static:
            out["noise_floor" + suffix] = np.std(m)
        else:
            out["sparc" + suffix] = sparc(m, f)
    return out


def windows(acc, fs, kind):
    """Yield analysis windows from one labelled segment."""
    if kind.startswith("fall"):
        n = int(FALL_WIN_S * fs)
        mag = np.linalg.norm(acc - np.median(acc, axis=0), axis=1)
        c = int(np.argmax(mag))
        lo = max(0, min(c - n // 2, len(acc) - n))
        if len(acc) >= n:
            yield acc[lo: lo + n]
        return
    n = int((WALK_WIN_S if kind == "walk" else STATIC_WIN_S) * fs)
    for s in range(0, len(acc) - n + 1, n):
        yield acc[s: s + n]


# ------------------------------------------------------------------ LOADERS
# Each loader yields (dataset, location, kind, acc[N,3] in m/s^2, fs).


def kind_of(label, mapping):
    norm = lambda v: str(v).strip().lower()
    for kind, names in mapping.items():
        if norm(label) in map(norm, names):
            return kind
    return None


def load_xsens():
    for f in sorted(glob.glob(XSENS_GLOB)):
        df = pd.read_csv(f)
        if "label" not in df:
            continue
        runs = (df["label"] != df["label"].shift()).cumsum()
        for _, seg in df.groupby(runs):
            kind = kind_of(str(seg["label"].iloc[0]), XSENS_ACT)
            if kind is None:
                continue
            for loc, name in XSENS_LOC.items():
                cols = [f"{name} {a}" for a in "xyz"]
                if all(c in seg for c in cols):
                    yield "Xsens", loc, kind, seg[cols].to_numpy(float), FS_XSENS


def median_fs(t_seconds):
    d = np.diff(np.asarray(t_seconds, float))
    d = d[d > 0]
    return 1.0 / np.median(d) if len(d) else np.nan


def load_upfall():
    if not os.path.exists(UPFALL_CSV):
        return
    df = pd.read_csv(UPFALL_CSV, header=[0, 1], low_memory=False)
    # level 0 names only the first column of each sensor (x); y/z are "Unnamed" -> forward-fill
    top, cols = None, []
    for a, b in df.columns:
        top = top if str(a).startswith("Unnamed") else a
        cols.append(top if str(b).startswith("Unnamed") else f"{top}|{b}")
    df.columns = cols
    t = pd.to_datetime(df["TimeStamps"], errors="coerce")
    df["_t"] = (t - t.min()).dt.total_seconds()
    for (_, act, _), trial in df.groupby(["Subject", "Activity", "Trial"]):
        kind = kind_of(int(act), UPFALL_ACT)
        if kind is None:
            continue
        # ponytail: assumes near-uniform sampling at the median rate; interpolate on
        # trial["_t"] first if packet loss in your copy is large.
        fs = median_fs(trial["_t"])
        for loc, name in UPFALL_LOC.items():
            cols = [c for c in trial.columns if c.startswith(name + "|")][:3]
            if len(cols) == 3:
                yield "UP-Fall", loc, kind, trial[cols].to_numpy(float) * G, fs


def load_umafall():
    for f in sorted(glob.glob(f"{UMAFALL_DIR}/**/UMAFall_Subject_*.csv", recursive=True)):
        act = re.search(r"_(ADL|Fall)_([A-Za-z]+)_", os.path.basename(f))
        kind = kind_of(act.group(2), UMAFALL_ACT) if act else None
        if kind is None:
            continue
        ids, rows = {}, []
        for line in open(f, encoding="latin-1"):
            m = re.match(r"%\s*[0-9A-Fa-f:]{17};\s*(\d+);\s*([A-Z]+);", line)  # "%MAC; 2; WAIST; ..."
            if m:
                ids[m.group(2)] = int(m.group(1))
            elif not line.startswith("%") and line.strip():
                rows.append(line.strip().rstrip(";").split(";"))
        d = pd.DataFrame(rows).iloc[:, :7].apply(pd.to_numeric, errors="coerce")
        d.columns = ["t_ms", "n", "x", "y", "z", "type", "id"]
        for loc, name in UMAFALL_LOC.items():
            s = d[(d["type"] == 0) & (d["id"] == ids.get(name, -1))]
            if len(s) > 10:
                yield ("UMAFall", loc, kind, s[["x", "y", "z"]].to_numpy(float) * G,
                       median_fs(s["t_ms"] / 1000.0))



def load_gstride():
    # ponytail: whole walking-test recording counted as "walk" (includes turns/pauses);
    # restrict to strides from GAIT/SEGMENTATION if a stricter comparison is needed.
    for f in sorted(glob.glob(f"{GSTRIDE_DIR}/**/*IMU/*.csv", recursive=True)):
        d = pd.read_csv(f)
        col = lambda name: next(c for c in d.columns if c.startswith(name))  # "accX[m/s^2]"
        yield ("GSTRIDE", "foot", "walk", d[[col("accX"), col("accY"), col("accZ")]].to_numpy(float),
               median_fs(d[col("timestamp")]))


# ------------------------------------------------------------------ MAIN


def summarise(df):
    def fmt(s):
        s = s.dropna()
        if s.empty:
            return "--"
        q1, q2, q3 = np.percentile(s, [25, 50, 75])
        return f"{q2:.2f} [{q1:.2f}, {q3:.2f}]"
    metrics = ["noise_floor", "sparc"]
    df = df.reindex(columns=list(df.columns) + [c for c in metrics if c not in df])
    g = df.groupby(["dataset", "location", "kind"])
    out = g[metrics].agg(fmt)
    out["fs_effective"] = g["fs_effective"].median().round(1)
    out["n_windows"] = g.size()
    return out.reset_index()


def to_latex_rows(summary):
    lines = []
    for _, r in summary.iterrows():
        kind = r["kind"].replace("_", " ")
        lines.append(f"{r['dataset']} & {r['location']} & {kind} & {r['fs_effective']:g} & "
                     f"{r['n_windows']} & {r['noise_floor']} & {r['sparc']} \\\\")
    return "\n".join(lines)


def plot_figures(raw):
    """Matched-placement comparison figures: representative (median-amplitude) excerpts, in g."""
    import matplotlib.pyplot as plt

    def excerpt(acc, fs, kind, secs):
        """Fall: window centred on the peak. Walk: the median-activity window, so
        quiet standing before/after walking (e.g. GSTRIDE) is not picked."""
        n = int(secs * fs)
        if kind.startswith("fall"):
            return next(windows(acc, fs, "fall"), acc)[:n]
        wins = [acc[i:i + n] for i in range(0, len(acc) - n + 1, n)]
        wins = [w for w in wins if np.isfinite(w).all()]
        if not wins:
            return acc[:n]
        sd = np.array([np.linalg.norm(w - w.mean(0), axis=1).std() for w in wins])
        return wins[int(np.argsort(sd)[len(sd) // 2])]

    def representative(ds, loc, kind, secs):
        """Recording whose excerpt has the median peak-to-peak magnitude."""
        cands = []
        for r in raw:
            if r[:3] == (ds, loc, kind):
                w = excerpt(r[3], r[4], kind, secs)
                mag = np.linalg.norm(w, axis=1)
                if np.isfinite(mag).all() and np.ptp(mag) > 0:
                    cands.append((np.ptp(mag), w, r[4]))
        if not cands:
            return None
        cands.sort(key=lambda c: c[0])
        return cands[len(cands) // 2][1:]

    def panel(ax, kind, loc, datasets, title, secs):
        for ds in datasets:
            r = representative(ds, loc, kind, secs)
            if r is None:
                continue
            w, fs = r
            mag = np.linalg.norm(w, axis=1) / G
            ax.plot(np.arange(len(mag)) / fs, mag - np.median(mag),
                    label=f"{ds} ({loc}, {fs:.0f} Hz)")
        ax.set(title=title, xlabel="Time (s)", ylabel="Acceleration magnitude (g)")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=.3)

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    panel(axs[0], "walk", "ankle", ["Xsens", "UP-Fall", "UMAFall"], "Walk - ankle", 2)
    panel(axs[1], "walk", "foot", ["Xsens", "GSTRIDE"], "Walk - foot", 4)
    for a, l in zip(axs, "ab"):
        a.text(-0.1, 1.05, l, transform=a.transAxes, weight="bold", size=12)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/fig_adl_comparison.pdf")

    spec = [("fall_backward", "ankle", "Backward fall - ankle"),
            ("fall_backward", "wrist", "Backward fall - wrist/forearm"),
            ("fall_forward", "ankle", "Forward fall - ankle"),
            ("fall_lateral", "ankle", "Lateral fall - ankle"),
            ("fall_lateral", "wrist", "Lateral fall - wrist/forearm")]
    fig, axs = plt.subplots(3, 2, figsize=(11, 9.5))
    for a, (kind, loc, title), l in zip(axs.flat, spec, "abcde"):
        panel(a, kind, loc, ["Xsens", "UP-Fall", "UMAFall"], title, 2)
        a.text(-0.1, 1.05, l, transform=a.transAxes, weight="bold", size=12)
    axs.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/fig_falls_all_directions.pdf")


def selftest():
    fs, t = 120.0, np.arange(0, 5, 1 / 120.0)
    clean = np.stack([np.sin(2 * np.pi * 1.8 * t)] * 3, 1) * 3
    noisy = clean + np.random.default_rng(0).normal(0, 1.0, clean.shape)
    a, b = window_metrics(clean, fs, False), window_metrics(noisy, fs, False)
    assert a["sparc"] > b["sparc"], (a, b)          # noise -> less smooth
    still = np.random.default_rng(1).normal(0, 0.02, (600, 3))
    shaky = np.random.default_rng(1).normal(0, 0.2, (600, 3))
    assert window_metrics(still, fs, True)["noise_floor"] < window_metrics(shaky, fs, True)["noise_floor"]
    assert abs(median_fs(t) - fs) < 1e-6
    # harmonisation must not depend on the native rate of a band-limited signal
    slow = np.stack([np.sin(2 * np.pi * 1.8 * t), np.cos(2 * np.pi * 1.1 * t), 0 * t], 1)
    h120, h20 = harmonise(slow, 120.0), harmonise(slow[::6], 20.0)
    assert np.abs(h120 - h20)[20:-20].max() < 0.05, np.abs(h120 - h20).max()
    print("selftest ok")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--selftest", action="store_true")
    if p.parse_args().selftest:
        return selftest()
    os.makedirs(OUT_DIR, exist_ok=True)
    raw, rows = [], []
    for loader in (load_xsens, load_upfall, load_umafall, load_gstride):
        n0, skipped = len(raw), 0
        for ds, loc, kind, acc, fs in loader() or []:
            if not np.isfinite(fs) or len(acc) < 2 * fs:
                continue
            raw.append((ds, loc, kind, acc, fs))
            for w in windows(acc, fs, kind):
                # NaN gaps or flat (disconnected) sensors cannot be filtered/normalised
                if not np.isfinite(w).all() or np.ptp(w, axis=0).max() == 0:
                    skipped += 1
                    continue
                rows.append({"dataset": ds, "location": loc, "kind": kind,
                             **window_metrics(w, fs, kind == "static")})
        print(f"{loader.__name__}: {len(raw) - n0} segments, {skipped} windows skipped (NaN/flat)")
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_DIR}/signal_quality_windows.csv", index=False)
    summary = summarise(df)
    summary.to_csv(f"{OUT_DIR}/signal_quality_summary.csv", index=False)
    with open(f"{OUT_DIR}/signal_quality_table.tex", "w") as fh:
        fh.write(to_latex_rows(summary))
    print(summary.to_string(index=False))
    plot_figures(raw)


if __name__ == "__main__":
    main()
