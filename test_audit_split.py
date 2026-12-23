import csv
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, PngImagePlugin

from audit_split import audit, pixel_digest


class SplitAuditTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.manifest = self.root / "images.csv"

    def write_manifest(self, rows):
        with self.manifest.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["path", "split", "group"])
            writer.writerows(rows)

    def images(self, second_colour="red"):
        with Image.new("RGB", (4, 5), "red") as image:
            image.save(self.root / "first.png", compress_level=0)
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("fixture", "Same pixels with different metadata and encoding")
        with Image.new("RGB", (4, 5), second_colour) as image:
            image.save(self.root / "second.png", compress_level=9, pnginfo=metadata)
        self.write_manifest([("first.png", "train", "camera-a"), ("second.png", "test", "camera-b")])

    def test_reencoded_duplicate_is_detected_only_with_pixel_check(self):
        self.images()
        original = audit(self.manifest)
        self.assertFalse(original["cross_split_image_hashes"])
        self.assertNotIn("cross_split_pixel_hashes", original)
        result = audit(self.manifest, decoded_pixels=True)
        self.assertEqual(list(result["cross_split_pixel_hashes"].values()), [["test", "train"]])
        self.assertFalse(result["cross_split_image_hashes"])

    def test_distinct_pixels_pass(self):
        self.images("blue")
        result = audit(self.manifest, decoded_pixels=True)
        self.assertFalse(result["cross_split_pixel_hashes"])

    def test_dimensions_are_part_of_pixel_identity(self):
        with Image.new("RGBA", (2, 6), "red") as image:
            image.save(self.root / "a.png")
        with Image.new("RGBA", (3, 4), "red") as image:
            image.save(self.root / "b.png")
        self.assertNotEqual(pixel_digest(self.root / "a.png"), pixel_digest(self.root / "b.png"))

    def test_transparency_is_preserved_and_opaque_rgb_matches_rgba(self):
        for name, mode, colour in (("rgb", "RGB", "red"), ("rgba", "RGBA", (255, 0, 0, 255)),
                                   ("transparent", "RGBA", (255, 0, 0, 0))):
            with Image.new(mode, (3, 3), colour) as image:
                image.save(self.root / f"{name}.png")
        self.assertEqual(pixel_digest(self.root / "rgb.png"), pixel_digest(self.root / "rgba.png"))
        self.assertNotEqual(pixel_digest(self.root / "rgba.png"), pixel_digest(self.root / "transparent.png"))

    def test_same_split_duplicates_do_not_report_cross_split_leakage(self):
        self.images()
        with Image.new("RGB", (2, 2), "blue") as image:
            image.save(self.root / "test.png")
        self.write_manifest([("first.png", "train", "a"), ("second.png", "train", "b"),
                             ("test.png", "test", "c")])
        self.assertFalse(audit(self.manifest, decoded_pixels=True)["cross_split_pixel_hashes"])

    def test_existing_group_and_byte_checks_still_apply(self):
        self.images()
        self.write_manifest([("first.png", "train", "a"), ("first.png", "test", "a")])
        result = audit(self.manifest, decoded_pixels=True)
        self.assertEqual(result["cross_split_groups"], {"a": ["test", "train"]})
        self.assertEqual(len(result["cross_split_image_hashes"]), 1)
        self.assertEqual(len(result["cross_split_pixel_hashes"]), 1)

    def test_cli_locates_group_byte_and_pixel_overlaps_without_listing_paths(self):
        self.images()
        (self.root / "copy.png").write_bytes((self.root / "first.png").read_bytes())
        with Image.new("RGB", (4, 5), "blue") as image:
            image.save(self.root / "unrelated.png")
        self.write_manifest([
            ("first.png", "train", "shared"),
            ("unrelated.png", "validation", "unrelated"),
            ("copy.png", "test", "shared"),
            ("second.png", "test", "other-camera"),
        ])
        command = [sys.executable, str(Path(__file__).with_name("audit_split.py")),
                   str(self.manifest), "--decoded-pixels"]
        result = subprocess.run([*command, "--show-rows"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(result.stdout)
        matches = report.pop("overlap_rows")
        self.assertEqual(matches["cross_split_groups"], {"shared": {"train": [2], "test": [4]}})
        self.assertEqual(list(matches["cross_split_image_hashes"].values()), [{"train": [2], "test": [4]}])
        self.assertEqual(list(matches["cross_split_pixel_hashes"].values()), [{"train": [2], "test": [4, 5]}])
        self.assertNotIn(".png", result.stdout)
        baseline = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(baseline.returncode, 1, baseline.stderr)
        self.assertEqual(json.loads(baseline.stdout), report)

    def test_cli_exit_codes_for_clean_leaking_and_corrupt_images(self):
        command = [sys.executable, str(Path(__file__).with_name("audit_split.py")),
                   str(self.manifest), "--decoded-pixels"]
        self.images("blue")
        self.assertEqual(subprocess.run(command, capture_output=True).returncode, 0)
        self.images()
        leaking = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(leaking.returncode, 1)
        self.assertIn("cross_split_pixel_hashes", leaking.stdout)
        (self.root / "second.png").write_bytes(b"not an image")
        invalid = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(invalid.returncode, 2)
        self.assertEqual(invalid.stdout, "")

    def test_fingerprint_tracks_content_assignments_and_multiplicity(self):
        self.images("blue")
        train = ("first.png", "train", "camera-a")
        test = ("second.png", "test", "camera-b")
        command = [sys.executable, str(Path(__file__).with_name("audit_split.py")),
                   str(self.manifest), "--fingerprint"]
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        report = json.loads(result.stdout)
        original = report.pop("dataset_fingerprint")
        self.assertEqual(report, audit(self.manifest))
        self.assertEqual(original["format"], "split-group-file-sha256-v1")
        self.assertRegex(original["sha256"], r"^[a-f0-9]{64}$")
        self.assertNotIn("first.png", result.stdout)
        self.assertNotIn("camera-a", result.stdout)

        (self.root / "first.png").rename(self.root / "moved.png")
        train = ("moved.png", "train", "camera-a")
        self.write_manifest([test, train])
        self.assertEqual(audit(self.manifest, fingerprint=True)["dataset_fingerprint"], original)

        (self.root / "copy.png").write_bytes((self.root / "moved.png").read_bytes())
        changes = [
            [test, ("moved.png", "train", "camera-c")],
            [("second.png", "train", "camera-b"), ("moved.png", "test", "camera-a")],
            [test, train, ("copy.png", "train", "camera-a")],
        ]
        for rows in changes:
            with self.subTest(rows=rows):
                self.write_manifest(rows)
                self.assertNotEqual(audit(self.manifest, fingerprint=True)["dataset_fingerprint"], original)

        self.write_manifest([test, train])
        with Image.new("RGB", (4, 5), "green") as image:
            image.save(self.root / "moved.png")
        self.assertNotEqual(audit(self.manifest, fingerprint=True)["dataset_fingerprint"], original)

    def test_annotation_fingerprint_binds_each_label_file_to_its_image(self):
        self.images("blue")
        (self.root / "first.xml").write_text("<annotation><object/></annotation>", encoding="utf-8")
        (self.root / "second.xml").write_text("<annotation/>", encoding="utf-8")

        def manifest(first, second):
            with self.manifest.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["path", "split", "group", "annotation"])
                writer.writerows([
                    ("first.png", "train", "a", first),
                    ("second.png", "test", "b", second),
                ])

        manifest("first.xml", "second.xml")
        command = [sys.executable, str(Path(__file__).with_name("audit_split.py")),
                   str(self.manifest), "--fingerprint", "--include-annotations"]
        output = subprocess.run(command, capture_output=True, text=True, check=True)
        original = json.loads(output.stdout)["dataset_fingerprint"]
        self.assertEqual(original["format"], "split-group-file-annotation-sha256-v1")
        self.assertNotIn("first.xml", output.stdout)
        images_only = audit(self.manifest, fingerprint=True)["dataset_fingerprint"]

        manifest("second.xml", "first.xml")
        swapped = audit(self.manifest, fingerprint=True, include_annotations=True)["dataset_fingerprint"]
        self.assertNotEqual(swapped, original)
        self.assertEqual(audit(self.manifest, fingerprint=True)["dataset_fingerprint"], images_only)

        manifest("first.xml", "second.xml")
        (self.root / "first.xml").write_text("<annotation><changed/></annotation>", encoding="utf-8")
        edited = audit(self.manifest, fingerprint=True, include_annotations=True)["dataset_fingerprint"]
        self.assertNotEqual(edited, original)
        (self.root / "second.xml").unlink()
        failed = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(failed.returncode, 2)
        self.assertIn("Cannot read annotation at row 3", failed.stderr)
        self.assertEqual(failed.stdout, "")

    def test_cli_rejects_ambiguous_manifest_columns_and_rows(self):
        self.images("blue")
        command = [sys.executable, str(Path(__file__).with_name("audit_split.py")),
                   str(self.manifest), "--fingerprint"]
        cases = (
            ("path,split,group,group\nfirst.png,train,a,b\nsecond.png,test,a,c\n",
             "duplicate column names"),
            ("path,split,group\nfirst.png,train,a,extra\nsecond.png,test,b\n",
             "row 2 has 4 fields, expected 3"),
            ("path,split,group,note\nfirst.png,train,a\nsecond.png,test,b,other\n",
             "row 2 has 3 fields, expected 4"),
            ('path,split,group\nfirst.png,train,"a"x\nsecond.png,test,b\n',
             "Malformed manifest CSV at line 2"),
        )
        for manifest, error in cases:
            with self.subTest(error=error):
                self.manifest.write_text(manifest, encoding="utf-8")
                result = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn(error, result.stderr)
                self.assertEqual(result.stdout, "")

    def test_manifest_allows_extra_columns_with_quoted_multiline_values(self):
        self.images("blue")
        self.manifest.write_bytes(b'path,split,group,note\r\nfirst.png,train,shared,"comma,\r\nnewline"\r\n'
                                  b'\r\nsecond.png,test,shared,\r\n')
        report = audit(self.manifest, show_rows=True)
        self.assertEqual(report["overlap_rows"]["cross_split_groups"], {"shared": {"train": [3], "test": [5]}})

    def test_multiframe_input_is_rejected(self):
        with Image.new("RGB", (3, 3), "red") as first, Image.new("RGB", (3, 3), "blue") as second:
            first.save(self.root / "animated.gif", save_all=True, append_images=[second])
        with self.assertRaisesRegex(ValueError, "single-frame"):
            pixel_digest(self.root / "animated.gif")

    def test_cli_verifies_recorded_fingerprint_after_relocation(self):
        self.images("blue")
        reference = self.root / "reference.json"
        reference.write_text(json.dumps(audit(self.manifest, fingerprint=True)), encoding="utf-8")
        (self.root / "first.png").rename(self.root / "relocated.png")
        self.write_manifest([("second.png", "test", "camera-b"),
                             ("relocated.png", "train", "camera-a")])
        command = [sys.executable, str(Path(__file__).with_name("audit_split.py")),
                   str(self.manifest), "--verify-fingerprint", str(reference)]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), json.loads(reference.read_text(encoding="utf-8")))

        self.write_manifest([("second.png", "test", "camera-a"),
                             ("relocated.png", "train", "camera-a")])
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn("fingerprint differs", result.stderr)
        self.assertEqual(json.loads(result.stdout)["cross_split_groups"], {"camera-a": ["test", "train"]})
        # A fingerprint match still reports overlap if the recorded split leaked.
        reference.write_text(result.stdout, encoding="utf-8")
        matching_overlap = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(matching_overlap.returncode, 1, matching_overlap.stderr)

    def test_cli_verification_uses_reference_annotation_format(self):
        self.images("blue")
        (self.root / "first.xml").write_text("<annotation/>", encoding="utf-8")
        (self.root / "second.xml").write_text("<annotation><object/></annotation>", encoding="utf-8")
        with self.manifest.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["path", "split", "group", "annotation"])
            writer.writerows([("first.png", "train", "a", "first.xml"),
                              ("second.png", "test", "b", "second.xml")])
        reference = self.root / "reference.json"
        report = audit(self.manifest, fingerprint=True, include_annotations=True)
        reference.write_text(json.dumps(report), encoding="utf-8")
        command = [sys.executable, str(Path(__file__).with_name("audit_split.py")),
                   str(self.manifest), "--verify-fingerprint", str(reference)]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), report)

        (self.root / "first.xml").write_text("<annotation><changed/></annotation>", encoding="utf-8")
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertNotEqual(json.loads(result.stdout)["dataset_fingerprint"], report["dataset_fingerprint"])
        (self.root / "first.xml").unlink()
        failed = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(failed.returncode, 2, failed.stderr)
        self.assertIn("Cannot read annotation at row 2", failed.stderr)

    def test_cli_verification_rejects_invalid_references_and_conflicting_flags(self):
        self.images("blue")
        reference = self.root / "reference.json"
        command = [sys.executable, str(Path(__file__).with_name("audit_split.py")),
                   str(self.manifest), "--verify-fingerprint", str(reference)]
        fingerprint = audit(self.manifest, fingerprint=True)["dataset_fingerprint"]
        cases = [
            ("{", [], "Invalid fingerprint reference"),
            ("[]", [], "Invalid fingerprint reference"),
            (json.dumps({"dataset_fingerprint": {"format": "unknown", "sha256": "a" * 64}}),
             [], "Unsupported dataset fingerprint format"),
            (json.dumps({"dataset_fingerprint": dict(fingerprint, sha256="invalid")}),
             [], "Invalid dataset fingerprint SHA-256"),
            (json.dumps({"dataset_fingerprint": fingerprint}),
             ["--include-annotations"], "Reference fingerprint excludes annotations"),
        ]
        for contents, extra_flags, error in cases:
            with self.subTest(error=error):
                reference.write_text(contents, encoding="utf-8")
                result = subprocess.run([*command, *extra_flags], capture_output=True, text=True)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(error, result.stderr)
                self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
