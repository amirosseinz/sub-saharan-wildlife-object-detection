# Sub-Saharan wildlife object detection

A TensorFlow Object Detection API experiment comparing SSD ResNet50 FPN and Faster R-CNN ResNet101 on a three-species wildlife dataset. The repository contains notebooks and saved evaluation logs.

## Recorded evaluation

| COCO metric | SSD | Faster R-CNN |
|---|---:|---:|
| AP at IoU 0.50–0.95 | 0.839 | 0.784 |
| AP at IoU 0.50 | 0.910 | 0.912 |
| AP at IoU 0.75 | 0.868 | 0.849 |

These are historical values captured in [Evaluation.ipynb](Evaluation.ipynb). SSD led on the aggregate IoU range and Faster R-CNN led narrowly at IoU 0.50. The original camera-trap images and model weights are absent from this repository. The historical run uses machine-specific paths and cannot be rerun from the checkout alone. Generalisation to unseen camera sites remains unmeasured.

## Data and evaluation workflow

- [Pre-processing](Pre-Processing.ipynb) covers annotation counts, augmentation and TFRecord preparation.
- [Training](Training.ipynb) records detector configuration and training iterations.
- [Evaluation](Evaluation.ipynb) preserves COCO-style metrics and original logs.
- [Inference](inference.ipynb) records exploratory predictions on separate images.

For a fresh experiment, assign acquisition group IDs before creating augmented copies, keep camera sites or collection sessions together, and generate an image manifest with `path,split,group`. Paths are relative to the manifest. The audit exits with code 1 for repeated file contents or an acquisition group found across splits.

```bash
python audit_split.py image_manifest.csv
```

Use unique column names and give each record one field per column, including empty fields for unused optional columns. Duplicate headers, rows with the wrong number of fields and CSV quoting errors return exit code 2 before any report is printed. Quoted commas and multiline fields are supported.

The audit checks byte-identical images and the supplied group IDs. To also catch identical decoded images with different compression or metadata, enable the optional pixel check. The audit requires Python 3.11+; pixel checking also requires Pillow and can run independently of the historical TensorFlow training environment.

```bash
python audit_split.py image_manifest.csv --decoded-pixels
python -m unittest test_audit_split -v
```

Pixel identity includes image dimensions and the decoded RGBA grid, preserving transparency. The report records the pixel hash format, Pillow version and any pixel hashes shared across splits. A byte-distinct duplicate PNG fixture fails the pixel audit while two different pixel grids pass. Multi-frame and unreadable files fail with exit code 2; detected split overlap returns 1; a clean audit returns 0.

Add `--show-rows` to locate each reported overlap in the manifest. The `overlap_rows` section maps each overlapping group or hash to line numbers by split. Line numbers start at 1, count the header, and refer to the last physical line of any multiline CSV record. Only overlapping entries appear in this section, and image paths stay out of the report. The exit codes are unchanged.

```bash
python audit_split.py image_manifest.csv --decoded-pixels --show-rows
```

This check detects exact decoded-pixel matches. Resized, rotated, augmented or lossy-recompressed copies require a similarity check or a shared acquisition group. Tests use generated fixtures. The original camera-trap dataset is still required to assess leakage in the historical experiment.

Record an input fingerprint alongside a fresh evaluation:

```bash
python audit_split.py image_manifest.csv --fingerprint
```

The fingerprint hashes the sorted list of split names, acquisition group IDs and original file SHA-256 hashes. It stays the same when paths change or rows are reordered, and changes when file bytes, assignments or row multiplicities change. The report adds one versioned digest without listing individual paths or group IDs for this check.

To bind each image to its annotation, add an `annotation` column with the path to the associated label file, relative to the manifest, and run:

```bash
python audit_split.py image_manifest.csv --fingerprint --include-annotations
```

The separate `split-group-file-annotation-sha256-v1` format also hashes each annotation file's bytes. A missing or unreadable annotation gives exit code 2. Compare digests only within the same format. This records annotation identity without interpreting class labels or boxes. Keep separate provenance for preprocessing settings and the actual training run.

Save the fingerprint report with the experiment and verify it before repeating the evaluation:

```bash
python audit_split.py image_manifest.csv --fingerprint --include-annotations > dataset-audit.json
python audit_split.py image_manifest.csv --verify-fingerprint dataset-audit.json
```

Verification uses the saved report's image-only or annotation-aware format. It prints the current audit as JSON. A matching fingerprint returns 0 for a clean split or 1 if the audit finds overlaps. An unreadable input or invalid reference returns 2. A fingerprint mismatch returns 3 and takes precedence over overlap status. The current JSON still contains any detected overlaps.

The [companion serving demo](https://github.com/amirosseinz/object-detection-comparison) uses a separate label map. The pre-processing notebook lists eland as the third species and the serving demo maps class 3 to lion. Treat the historical training AP and serving timings as separate experiments.
