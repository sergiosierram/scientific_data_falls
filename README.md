# Scientific Data Falls

Small utilities for inspecting and summarizing the XSens FullBody Motion Dataset (falls + walking).

## Requirements
- Python 3.9+
- Dataset on disk (default path used by scripts: `/Volumes/Elements/XSens_FullBody_MotionDataset`)
- Python dependencies listed in `requirements.txt`

Install:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Expected dataset layout
```
/Volumes/Elements/XSens_FullBody_MotionDataset/
  Participant_1/
    No-Walker/
      Segment Acceleration.csv
      Segment Angular Velocity.csv
  Participant_2/
    No-Walker/
      ...
```

## Scripts

### 01_integrity_checks.py
Checks for missing frames in the acceleration log and out-of-range angular velocity values.

Default limits: -500 to 500 deg/s.

Usage:
```bash
python 01_integrity_checks.py \
  --root /Volumes/Elements/XSens_FullBody_MotionDataset \
  --subdir No-Walker \
  --file "Segment Acceleration.csv" \
  --ang-file "Segment Angular Velocity.csv" \
  --ang-min -500 \
  --ang-max 500
```

### 02_plot_walk.py
Plots a 10-second window of walking data and a fall event window for a selected segment (default: Left Toe) from a single participant file. Adjust the `csv_path`, `segment`, and `window_seconds` variables at the top of the script as needed.

Outputs an EPS file (`filename.eps`) and also shows the plot.

Run:
```bash
python 02_plot_walk.py
```

### 03_label_check.py
Aggregates label counts across participants and produces `label_distribution.eps`.

Update the settings at the top of the script to match your dataset root and condition (defaults to `No-Walker`).

Run:
```bash
python 03_label_check.py
```

### 04_summary_quality.py
Computes dataset-wide summary statistics for acceleration and angular velocity, plus a fall vs non-fall peak comparison if labels are available.

Usage:
```bash
python 04_summary_quality.py \
  --root /Volumes/Elements/XSens_FullBody_MotionDataset \
  --condition No-Walker \
  --accel-file "Segment Acceleration.csv" \
  --angular-file "Segment Angular Velocity.csv"
```

### 05_signal_quality_comparison.py
Compares signal quality between this dataset and UP-Fall, UMAFall and GSTRIDE at matched sensor locations. Signals are harmonised to 20 Hz and 0.3-8 Hz, then the noise floor and SPARC smoothness are computed (Table 4 of the paper). Also regenerates the comparison figures (`fig_adl_comparison.pdf`, `fig_falls_all_directions.pdf`). The external datasets must be downloaded separately. Paths are set at the top of the script; written for Google Colab with Google Drive mounted.

Run:
```bash
python 05_signal_quality_comparison.py --selftest   # metric sanity check
python 05_signal_quality_comparison.py              # full run
```

### 06_file_integrity_scan.py
Scans every CSV of the deposited dataset and reports, per file, the frame count, the percentage of missing values and the zero-variance channels (Table 3 of the paper). It reads the Figshare archive over HTTP range requests, so no full download is needed. It can also read a local copy.

Run:
```bash
python 06_file_integrity_scan.py                                  # Figshare archive
python 06_file_integrity_scan.py --root /path/FullBody_MotionDataset
```

### 07_plot_annotation_session.py
Plots one segment's acceleration over a full recording session, with shaded activity segments and the binary `ML_label`. It is a session-overview view like Fig. 4 of the paper, though not the script that produced that figure. Axis colours match `02_plot_walk.py`: x blue, y orange, z green.

Run:
```bash
python 07_plot_annotation_session.py \
  --root /Volumes/Elements/XSens_FullBody_MotionDataset \
  --participant Participant_3 --condition No-Walker --segment "Left Foot"
```

## Notes
- Scripts assume the dataset uses `Participant_*` folders.
- EPS outputs are saved in the project folder by default.

## Licence
Code released under the MIT Licence (see `LICENSE`). The dataset itself is distributed via Figshare (doi:10.6084/m9.figshare.32023536) under its own licence.
