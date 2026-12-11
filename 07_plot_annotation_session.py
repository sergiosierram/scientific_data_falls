"""Plot a full recording session with its activity and fall labels (Fig. 4 of the Data Descriptor).

Upper panel: x, y and z acceleration of one segment, with each labelled activity shaded
and "No Label" periods shaded grey. Lower panel: the binary ML_label (1 = fall), with fall
segments shaded. Axis colours follow the matplotlib default cycle (x blue, y orange,
z green), the same as 02_plot_walk.py.

Usage:
    python 07_plot_annotation_session.py \
        --root /Volumes/Elements/XSens_FullBody_MotionDataset \
        --participant Participant_3 --condition No-Walker --segment "Left Foot"
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

AXIS_COLOURS = {"x": "tab:blue", "y": "tab:orange", "z": "tab:green"}
NO_LABEL_COLOUR = "0.6"
FALL_COLOUR = "tab:red"
NO_LABEL_NAMES = {"", "NO LABEL", "NONE", "NA", "UNKNOWN", "NAN"}


def runs(series):
    """Yield (value, start_index, end_index) for each run of equal consecutive values."""
    ids = (series != series.shift()).cumsum()
    for _, seg in series.groupby(ids):
        yield seg.iloc[0], seg.index[0], seg.index[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("/Volumes/Elements/XSens_FullBody_MotionDataset"))
    ap.add_argument("--participant", default="Participant_3")
    ap.add_argument("--condition", default="No-Walker")
    ap.add_argument("--file", default="Segment Acceleration.csv")
    ap.add_argument("--segment", default="Left Foot")
    ap.add_argument("--fs", type=float, default=120.0, help="sampling rate (Hz)")
    ap.add_argument("--out", type=Path, default=Path("fig_annotation_session.png"))
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    df = pd.read_csv(args.root / args.participant / args.condition / args.file).reset_index(drop=True)
    t = np.arange(len(df)) / args.fs
    labels = df["label"].fillna("").astype(str).str.strip()
    ml = df["ML_label"].fillna(0).astype(int)

    fig, (ax_acc, ax_ml) = plt.subplots(2, 1, figsize=(7, 5.8), sharex=True)

    # Activity shading: grey for No Label, one colour per activity otherwise.
    activities = sorted({l for l in labels.unique() if l.upper() not in NO_LABEL_NAMES})
    cmap = plt.get_cmap("tab20", max(len(activities), 1))
    act_colour = {a: cmap(i) for i, a in enumerate(activities)}
    for lab, i0, i1 in runs(labels):
        no_label = lab.upper() in NO_LABEL_NAMES
        ax_acc.axvspan(t[i0], t[i1], lw=0, alpha=0.25 if no_label else 0.2,
                       color=NO_LABEL_COLOUR if no_label else act_colour[lab])

    for axis, colour in AXIS_COLOURS.items():
        ax_acc.plot(t, df[f"{args.segment} {axis}"], color=colour, lw=0.6, label=f"{axis} axis")
    ax_acc.set(title=f"{args.segment} acceleration annotated by activity", ylabel="Acceleration (m/s²)")
    handles, _ = ax_acc.get_legend_handles_labels()
    handles.append(Patch(color=NO_LABEL_COLOUR, alpha=0.25, label="No Label"))
    ax_acc.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)

    for val, i0, i1 in runs(ml):
        if val == 1:
            ax_ml.axvspan(t[i0], t[i1], lw=0, alpha=0.35, color=FALL_COLOUR)
    ax_ml.step(t, ml, where="post", color="black", lw=0.8, label="ML_label")
    ax_ml.set(title="Binary machine-learning label", xlabel="Time (s)", ylabel="ML_label",
              yticks=[0, 1], ylim=(-0.15, 1.15))
    h, _ = ax_ml.get_legend_handles_labels()
    h.append(Patch(color=FALL_COLOUR, alpha=0.35, label="Fall (ML_label = 1)"))
    ax_ml.legend(handles=h, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)

    for ax in (ax_acc, ax_ml):
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
