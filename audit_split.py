"""Check that image content and acquisition groups stay in one split."""
import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = {"train", "validation", "test"}
IMAGE_FINGERPRINT_FORMAT = "split-group-file-sha256-v1"
ANNOTATION_FINGERPRINT_FORMAT = "split-group-file-annotation-sha256-v1"


def pixel_digest(path):
    """Hash the dimensions and decoded RGBA grid of a single-frame image."""
    from PIL import Image

    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"Pixel audit requires a single-frame image: {path.name}")
        with image.convert("RGBA") as rgba:
            digest = hashlib.sha256(f"{rgba.width}x{rgba.height}\0".encode("ascii"))
            digest.update(rgba.tobytes())
            return digest.hexdigest()


def manifest_rows(file, *, include_annotations):
    reader = csv.reader(file, strict=True)
    try:
        header = next(reader, [])
        if len(header) != len(set(header)):
            raise ValueError("Manifest has duplicate column names.")
        if not {"path", "split", "group"}.issubset(header):
            raise ValueError("Manifest requires path, split and group columns.")
        if include_annotations and "annotation" not in header:
            raise ValueError("Annotation fingerprints require an annotation column.")
        for fields in reader:
            if not fields:
                continue
            if len(fields) != len(header):
                raise ValueError(f"Manifest row {reader.line_num} has {len(fields)} fields, expected {len(header)}.")
            yield reader.line_num, dict(zip(header, fields))
    except csv.Error as error:
        raise ValueError(f"Malformed manifest CSV at line {reader.line_num}: {error}") from error


def audit(manifest, decoded_pixels=False, *, show_rows=False, fingerprint=False, include_annotations=False):
    if include_annotations and not fingerprint:
        raise ValueError("Annotation fingerprints require --fingerprint.")
    indexes = {
        "cross_split_groups": defaultdict(dict),
        "cross_split_image_hashes": defaultdict(dict),
    }
    if decoded_pixels:
        indexes["cross_split_pixel_hashes"] = defaultdict(dict)
    counts = Counter()
    seen = set()
    assignments = []
    with manifest.open(encoding="utf-8", newline="") as file:
        for line, row in manifest_rows(file, include_annotations=include_annotations):
            image_path, split, group = (row[key].strip() for key in ("path", "split", "group"))
            if split not in SPLITS or not group or not image_path:
                raise ValueError(f"Invalid manifest row {line}")
            path = (manifest.parent / image_path).resolve()
            if (path, split) in seen:
                raise ValueError(f"Repeated path in split at row {line}")
            seen.add((path, split))
            with path.open("rb") as image:
                digest = hashlib.file_digest(image, "sha256").hexdigest()
            if fingerprint:
                assignment = (split, group, digest)
                if include_annotations:
                    annotation_path = row["annotation"].strip()
                    if not annotation_path:
                        raise ValueError(f"Missing annotation path at row {line}")
                    try:
                        with (manifest.parent / annotation_path).open("rb") as annotation:
                            assignment += (hashlib.file_digest(annotation, "sha256").hexdigest(),)
                    except OSError as error:
                        raise ValueError(f"Cannot read annotation at row {line}") from error
                assignments.append(assignment)
            counts[split] += 1
            keys = {"cross_split_groups": group, "cross_split_image_hashes": digest}
            if decoded_pixels:
                keys["cross_split_pixel_hashes"] = pixel_digest(path)
            for category, key in keys.items():
                lines = indexes[category][key].setdefault(split, [])
                if show_rows:
                    lines.append(line)
    if not counts["train"] or not counts["test"]:
        raise ValueError("Both train and test must contain images.")
    report = {"rows_by_split": dict(counts)}
    overlaps = {
        category: {key: splits for key, splits in index.items() if len(splits) > 1}
        for category, index in indexes.items()
    }
    for category, matches in overlaps.items():
        report[category] = {key: sorted(splits) for key, splits in matches.items()}
    if show_rows:
        report["overlap_rows"] = overlaps
    if fingerprint:
        version = ANNOTATION_FINGERPRINT_FORMAT if include_annotations else IMAGE_FINGERPRINT_FORMAT
        canonical = json.dumps([version, sorted(assignments)], ensure_ascii=True, separators=(",", ":"))
        report["dataset_fingerprint"] = {
            "format": version,
            "sha256": hashlib.sha256(canonical.encode("ascii")).hexdigest(),
        }
    if decoded_pixels:
        from PIL import __version__

        report["pixel_hash_format"] = "dimensions-and-RGBA-v1"
        report["pillow_version"] = __version__
    return report


def read_reference_fingerprint(path):
    """Read a supported fingerprint from a saved audit report."""
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError):
        raise ValueError("Invalid fingerprint reference. Expected an audit JSON report.") from None
    fingerprint = report.get("dataset_fingerprint") if isinstance(report, dict) else None
    if not isinstance(fingerprint, dict):
        raise ValueError("Invalid fingerprint reference. Expected a dataset_fingerprint object.")
    version = fingerprint.get("format")
    if version not in (IMAGE_FINGERPRINT_FORMAT, ANNOTATION_FINGERPRINT_FORMAT):
        raise ValueError("Unsupported dataset fingerprint format.")
    digest = fingerprint.get("sha256")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("Invalid dataset fingerprint SHA-256.")
    return {"format": version, "sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--decoded-pixels", action="store_true", help="Also check decoded image pixels (requires Pillow)")
    parser.add_argument("--show-rows", action="store_true", help="Include manifest line numbers for overlaps")
    parser.add_argument("--fingerprint", action="store_true",
                        help="Hash the dataset's image bytes, split assignments and acquisition groups")
    parser.add_argument("--include-annotations", action="store_true",
                        help="Include bytes from the manifest's annotation column in the fingerprint")
    parser.add_argument("--verify-fingerprint", metavar="REPORT", type=Path,
                        help="Compare the current dataset fingerprint with a saved JSON audit report")
    args = parser.parse_args()
    try:
        expected = None
        include_annotations = args.include_annotations
        if args.verify_fingerprint is not None:
            expected = read_reference_fingerprint(args.verify_fingerprint)
            include_annotations = expected["format"] == ANNOTATION_FINGERPRINT_FORMAT
            if args.include_annotations and not include_annotations:
                raise ValueError("Reference fingerprint excludes annotations.")
        result = audit(args.manifest, decoded_pixels=args.decoded_pixels, show_rows=args.show_rows,
                       fingerprint=args.fingerprint or expected is not None,
                       include_annotations=include_annotations)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(2, f"Audit failed: {error}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if expected is not None and result["dataset_fingerprint"] != expected:
        print("Dataset fingerprint differs from the reference report.", file=sys.stderr)
        return 3
    return int(bool(result["cross_split_groups"] or result["cross_split_image_hashes"]
                    or result.get("cross_split_pixel_hashes")))


if __name__ == "__main__":
    raise SystemExit(main())
