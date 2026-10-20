"""
06_file_integrity_scan.py

Scans every CSV of the Full-Body IMU dataset and reports, per file: frame count,
percentage of missing values, and channels with zero variance (constant columns).
Works on a local copy or directly on the Figshare zip via HTTP range requests
(only the bytes of each file are read; nothing is downloaded in full).

    pip install remotezip pandas
    python 06_file_integrity_scan.py                       # Figshare archive
    python 06_file_integrity_scan.py --root /path/FullBody_MotionDataset
"""
import argparse
import glob
import os
import re

import pandas as pd

FIGSHARE_ZIP = "https://ndownloader.figshare.com/files/63758913"
SIGNAL_FILES = ("Segment Acceleration.csv", "Segment Angular Velocity.csv",
                "Segment Angular Acceleration.csv", "Sensor Free Acceleration.csv")


def scan(name, df):
    p, cond, f = name.replace("\\", "/").split("/")[-3:]
    sig = df.drop(columns=[c for c in ("Frame", "label", "label_id", "ML_label") if c in df])
    sig = sig.select_dtypes("number")
    flat = sorted({c.rsplit(" ", 1)[0] for c in sig.columns if sig[c].std() == 0})
    return {"participant": int(p.split("_")[1]), "condition": cond, "file": f[:-4],
            "frames": len(df), "nan_pct": round(sig.isna().any(axis=1).mean() * 100, 2),
            "constant_channels": ";".join(flat)}


def is_signal(n):
    base = n.split("/")[-1]
    return base in SIGNAL_FILES and "__MACOSX" not in n


def order(n):
    return int(re.search(r"Participant_(\d+)", n).group(1)), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", help="local dataset root; default reads the Figshare zip")
    ap.add_argument("--out", default="integrity_report.csv")
    a = ap.parse_args()
    rows = []
    if a.root:
        for f in sorted(glob.glob(os.path.join(a.root, "Participant_*", "*", "*.csv")), key=order):
            if is_signal(f.replace("\\", "/")):
                rows.append(scan(f, pd.read_csv(f)))
                print(rows[-1])
    else:
        from remotezip import RemoteZip
        with RemoteZip(FIGSHARE_ZIP) as z:
            for n in sorted(filter(is_signal, z.namelist()), key=order):
                with z.open(n) as fh:
                    rows.append(scan(n, pd.read_csv(fh)))
                print(rows[-1])
    r = pd.DataFrame(rows)
    r.to_csv(a.out, index=False)
    # frame-count mismatch between the four files of one recording
    span = r.groupby(["participant", "condition"]).frames.agg(["min", "max"])
    print("\nFiles with missing values or constant channels:")
    print(r[(r.nan_pct > 0) | (r.constant_channels != "")].to_string(index=False))
    print("\nRecordings whose files differ in length by >1%:")
    print(span[span["max"] > 1.01 * span["min"]].to_string())


if __name__ == "__main__":
    main()
