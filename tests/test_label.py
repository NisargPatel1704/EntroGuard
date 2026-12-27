import csv
import pathlib
import sys
import tempfile
import unittest
from datetime import datetime
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "pi"))

import label  # noqa: E402


class Labels(unittest.TestCase):
    def run_label(self, path, reply):
        with mock.patch("sys.argv", ["label.py", "port_scan", "-o", path]), \
                mock.patch("builtins.input", side_effect=reply), mock.patch("builtins.print"):
            label.main()

    def test_saves_one_header_and_a_row_per_run(self):
        with tempfile.TemporaryDirectory() as folder:
            path = folder + "/labels.csv"
            self.run_label(path, [""])
            self.run_label(path, [""])
            with open(path) as f:
                rows = list(csv.reader(f))
        self.assertEqual(rows[0], label.LABEL_COLS)
        self.assertEqual([r[2] for r in rows[1:]], ["port_scan"] * 2)
        start, end = map(datetime.fromisoformat, rows[1][:2])
        self.assertLessEqual(start, end)
        self.assertIsNotNone(start.tzinfo)

    def test_cancelled_run_is_not_saved(self):
        with tempfile.TemporaryDirectory() as folder:
            self.run_label(folder + "/labels.csv", KeyboardInterrupt)
            self.assertEqual(list(pathlib.Path(folder).iterdir()), [])

    def test_bad_names_are_refused(self):
        for name in ("Port Scan", "a,b", ""):
            with self.assertRaises(Exception):
                label.label_name(name)


if __name__ == "__main__":
    unittest.main()
