# Screen Photos Tool

A small macOS-only command-line tool for screening portrait photos.

This tool runs locally from Terminal. It does not depend on Codex, ChatGPT, Claude, a cloud API, or an internet connection. The default screening path uses Apple's local Vision framework plus the optional local `feedback/preferences.csv` file.

It copies accepted photos into output folders and never modifies the original files.
Output folders are synced to the current screening result, so stale files from older runs are removed from the output folder.

The screening is intentionally permissive and is tuned as a "reject obvious bad shots" pass:

- Photos are rejected only when the tool has strong evidence that they are unusable.
- Side profiles and group photos are kept when at least one detected face looks usable.
- Photos where no usable face is detected are kept by default.
- Possible blink / weak-eye photos are kept for review by default.
- Borderline photos are kept but copied into a review folder for quick manual checking.
- Review candidates are self-calibrated per folder so the review folder does not balloon on shoots with lots of side-profile, low-head, or hair-covered frames.
- Faces or whole images that are severely underexposed are rejected.
- Face/eye softness is flagged for review, and only dropped when a much sharper nearby alternative exists.
- Similar/burst grouping and external eye-model scoring are optional advanced modes.
- Automatic drop for eye/softness/undetected relative comparisons is opt-in with `--auto-drop-eye-issues`.
- JPEG/JPG files are used for detection.
- Optional RAW/NEF files are copied by matching the same filename stem.
- A lightweight preferences CSV can store keep/drop/review examples for later calibration.

## Requirements

- macOS. Windows and Linux are not supported by the current Apple Vision-based backend.
- Xcode Command Line Tools with Swift
- Optional: Python 3.11 with `openvino`, `opencv-python-headless`, `numpy`, and `pillow` for advanced eye scoring

Install the command line tools if needed:

```bash
xcode-select --install
```

## Build

```bash
make
```

Or compile directly:

```bash
swiftc screen_good_faces.swift -O -o screen_good_faces
```

## Usage

Run a dry-run first to preview counts without copying files:

```bash
./screen_good_faces --dry-run --jpeg "/path/to/JPEG" --raw "/path/to/RAW"
```

Then run for real:

```bash
./screen_good_faces --jpeg "/path/to/JPEG" --raw "/path/to/RAW"
```

By default:

- Clean accepted JPEG/JPG files are copied to a sibling folder named `JPEG_screened`.
- Dropped and review JPEG/JPG files are copied together to a sibling folder named `drop&review` and are not copied into `JPEG_screened`.
- Accepted RAW/NEF files are copied to a folder named `raw_screened` inside the RAW folder.
- No report/CSV/JSON files are written by default. Use `--write-metadata` when you want debugging artifacts.

You can also choose exact output folders:

```bash
./screen_good_faces \
  --jpeg "/path/to/JPEG" \
  --raw "/path/to/RAW" \
  --jpeg-output "/path/to/JPEG_screened" \
  --drop-review-output "/path/to/drop&review" \
  --raw-output "/path/to/raw_screened"
```

JPEG-only mode:

```bash
./screen_good_faces --no-raw --jpeg "/path/to/JPEG"
```

Verbose mode:

```bash
./screen_good_faces --dry-run --verbose --jpeg "/path/to/JPEG" --raw "/path/to/RAW"
```

## Options

```text
--jpeg PATH              JPEG/JPG folder to detect and copy from.
--raw PATH               Optional RAW/NEF folder. Matching RAW files are copied by basename.
--jpeg-output PATH       Output folder for accepted JPEG/JPG files.
--drop-review-output PATH
                         Output folder for JPEGs that are dropped or need review.
--raw-output PATH        Output folder for accepted matching RAW/NEF files.
--dry-run                Print counts without copying.
--verbose                Print per-file KEEP/DROP decisions.
--detect-raw-missing     Also detect RAW files without accepted matching JPEG. Slower.
--thumbnail-max 800      Detection thumbnail size.
--face-luma 0.12         Minimum average face brightness. Higher is stricter.
--face-bright-ratio 0.06 Minimum ratio of reasonably bright face pixels.
--image-luma-min 0.08    Reject only if the whole image is extremely dark.
--image-luma-max 0.92    Reject only if the whole image is extremely bright.
--ear-threshold 0.20     Borderline blink threshold used for same-group comparison.
--eye-review-threshold 0.21
                         Keep but review photos with weaker-looking eyes below this threshold.
--blink-drop-threshold 0.18
                         Drop borderline blink only below this threshold when a better neighbor exists.
--closed-eye-threshold 0.15
                         Obvious closed-eye threshold. Lower is stricter.
--group-window 4         Compare borderline photos with nearby numbered photos.
--visual-group-window 16 Compare visually similar photos within this nearby-number window.
--similarity-threshold 8 Perceptual hash distance for visually similar photos. Lower is stricter.
--featureprint-threshold 0.42
                         Apple Vision FeaturePrint distance for similar photos. Lower is stricter.
--sharpness-review-threshold 28
                         Keep but review photos whose face/eye detail looks soft.
--sharpness-drop-threshold 16
                         Drop soft photos only below this threshold when a sharper neighbor exists.
--closeup-face-review-area 0.08
                         Keep but review close-up/cropped faces above this normalized area.
--auto-drop-eye-issues   Aggressive mode: auto-drop blink/closed-eye candidates with good alternatives.
--min-face-quality 0.0   Minimum Vision face quality score (0.0-1.0). 0 disables.
--no-openvino-eyes       Disable OpenVINO open/closed-eye second opinion.
--openvino-python PATH   Python 3.11 executable for OpenVINO. Defaults to /Users/tan/.local/bin/python3.11.
--openvino-eye-scorer PATH
                         Python scorer script. Defaults to scripts/openvino_eye_scorer.py.
--openvino-eye-model PATH
                         OpenVINO open-closed-eye model path.
--openvino-drop-threshold 0.86
                         Drop when OpenVINO and geometry both indicate confidently closed eyes.
--openvino-review-threshold 0.58
                         Keep but review borderline OpenVINO closed-eye scores.
--openvino-review-ear-upper 0.28
                         Review weak-eye photos up to this EAR when OpenVINO also looks suspicious.
--eye-backend none       Eye-state backend: auto, ocec, openvino, none.
--eye-backend-script PATH
                         Batch eye-state backend. Defaults to scripts/eye_state_backend.py.
--eye-model PATH         Optional OCEC ONNX model path. Missing OCEC weights fall back to OpenVINO.
--dump-eye-crops PATH    Write aligned eye crops for crop-quality debugging.
--debug-output PATH      Reserved debug output folder for intermediate artifacts.
--feedback-csv PATH      Read an edited labels.csv or labels.xlsx and use it for lightweight calibration.
--learn-from-labels PATH Append human labels from labels.csv/xlsx into the long-term preferences file.
--preferences PATH       Long-term photographer preferences CSV.
--write-metadata         Also write screen_report.md, labels.csv, screen_decisions.json, and review_priority.csv.
--review-priority-output PATH
                         Write the next small batch worth manual review.
--labels-converter-script PATH
                         XLSX-to-CSV helper. Defaults to scripts/labels_xlsx_to_csv.py.
--labels-output PATH     Write labels.csv.
--decisions-json PATH    Write JSON explanations.
--metadata-output PATH   Folder for screen_report.md, labels.csv, and screen_decisions.json.
--enable-burst-grouping  Enable burst/similar-photo grouping. Slower, optional.
--disable-burst-grouping Disable burst/similar-photo grouping.
--review-policy balanced Review policy: conservative, balanced, strict.
--no-adaptive-review     Disable self-calibrated review-list trimming.
--max-review-ratio 0.15  Maximum kept-review photos as a ratio of JPEG count.
--min-review-count 12    Minimum review budget for medium/large folders.
--max-review-count 45    Maximum review budget for large folders.
--report-output PATH     Markdown table listing must-drop, review, and all decisions.
--drop-undetected        Drop photos where no usable face is detected.
--keep-undetected        Keep photos where no usable face is detected. This is the default.
--no-raw                 Only process JPEG/JPG files.
```

## Notes

This tool is a practical first-pass screener, not a final artistic selector. Review `drop&review` before delivery or editing.

## Metadata And Debugging

Normal runs only create two JPEG folders:

- `JPEG_screened`
- `drop&review`

When you want to audit decisions or build more training feedback, enable metadata:

```bash
./screen_good_faces --jpeg "/path/to/JPEG" --no-raw --write-metadata
```

That writes `screen_report.md`, `labels.csv`, `screen_decisions.json`, and `review_priority.csv` to a sibling `screen_metadata` folder unless you provide explicit output paths.

## Eye Model Backends

The default `--eye-backend none` uses Apple Vision geometry, EAR, sharpness, and the long-term preferences file. This is the fastest and most portable mode.

Advanced users can pass `--eye-backend auto`, `--eye-backend ocec`, or `--eye-backend openvino`. `auto` tries OCEC first when `--eye-model /path/to/ocec.onnx` exists. If OCEC weights or `onnxruntime` are missing, it falls back to the existing OpenVINO model at `models/public/open-closed-eye-0001/open-closed-eye.onnx`. If neither backend is available, the tool still runs with the default Vision-based logic.

To inspect crop quality:

```bash
./screen_good_faces --jpeg "/path/to/JPEG" --no-raw --dump-eye-crops "/path/to/eye_crops"
```

## Feedback Loop

When `--write-metadata` or `--labels-output` is enabled, the tool writes `labels.csv` with columns:

```text
image_path,group_id,auto_decision,human_label,human_reason,left_open_prob,right_open_prob,left_visible_prob,right_visible_prob,final_score,updated_at
```

Edit `human_label` to `keep`, `drop`, or `review`. Optional `human_reason` values include `closed_eyes`, `squint`, `occluded`, `profile`, `low_head`, `bad_crop`, `false_drop`, and `false_keep`.

On later runs, pass the edited file:

```bash
./screen_good_faces --jpeg "/path/to/JPEG" --no-raw --feedback-csv "/path/to/labels.csv"
```

To make those corrections reusable across future shoots, learn them into the long-term preferences file:

```bash
./screen_good_faces \
  --jpeg "/path/to/JPEG" \
  --no-raw \
  --learn-from-labels "/path/to/labels.xlsx"
```

The default preference file is `feedback/preferences.csv` next to the tool. Future runs read it automatically for lightweight calibration.

`feedback/preferences.csv` is ignored by git because it can contain local file paths and personal review decisions. The repo includes `feedback/preferences.example.csv` as the public template.

If metadata is enabled, the tool also writes `review_priority.csv`, which is the small batch most worth checking next.

When there are not enough valid labels, the tool falls back to fixed rules and thresholds.
