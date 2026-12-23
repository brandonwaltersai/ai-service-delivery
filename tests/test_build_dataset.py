"""Offline tests of the dataset rebuild."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.build_dataset import build, verify, write

COLUMNS = ["Complaint ID", "Date received", "Product", "Consumer complaint narrative"]


class BuildDatasetTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.original = pd.DataFrame({"complaint_id": [1], "narrative": ["old text"]})

    def archive(self, name, rows):
        path = self.folder / name
        pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False)
        return path

    def test_rejects_an_archive_with_the_wrong_checksum(self):
        with self.assertRaisesRegex(ValueError, "expected"):
            verify(self.archive("a.csv", []), "0" * 64)

    def test_repeats_across_months_are_kept_once_and_numbers_are_masked(self):
        first = self.archive("a.csv", [(2, "2026-01-01", "Mortgage", "call 202-555-0143 or a.b@example.com on 01/02/2026"),
                                       (3, "2026-01-01", "Mortgage", "Same words, $1,500.00")])
        second = self.archive("b.csv", [(4, "2026-02-01", "Mortgage", "same words 99"),
                                        (5, "2026-02-01", "Mortgage", "account 123456789012 card 4111 1111 1111 1111")])
        rows = build([first, second], self.original)
        self.assertEqual(dict(zip(rows["complaint_id"], rows["narrative"])),
                         {2: "call XXXX or XXXX on 01/02/2026", 3: "Same words, $1,500.00", 5: "account XXXX card XXXX"})

    def test_written_file_is_reproducible_and_readable(self):
        frame = pd.DataFrame({"complaint_id": [2], "label": ["Mortgage"], "narrative": ["line one\nline two"]})
        paths = [self.folder / "one.csv.xz", self.folder / "two.csv.xz"]
        for path in paths:
            write(frame, path)
        self.assertEqual(paths[0].read_bytes(), paths[1].read_bytes())
        self.assertEqual(pd.read_csv(paths[0])["narrative"][0], "line one\nline two")


if __name__ == "__main__":
    unittest.main()
