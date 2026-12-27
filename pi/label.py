"""
EntroGuard: label a test run
=============================
Writes down when a test run started and ended, so its windows can be labelled
for training. Run it on the Pi, so it uses the same clock as the capture.

    python3 label.py port_scan

Start the test after "Recording" appears, and press Enter when it has ended.
"""

import argparse
import csv
import re
from datetime import datetime, timezone

LABEL_COLS = ["start", "end", "label"]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def label_name(text):
    if not re.fullmatch(r"[a-z0-9_]+", text):
        raise argparse.ArgumentTypeError("use small letters, digits and _ only")
    return text


def save(path, start, end, label):
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(LABEL_COLS)
        writer.writerow([start, end, label])


def main():
    args = argparse.ArgumentParser(description="Label a test run")
    args.add_argument("label", type=label_name, help="type of test, such as port_scan")
    args.add_argument("-o", "--output", default="labels_log.csv", help="CSV file to add to")
    args = args.parse_args()

    start = now()
    try:
        input(f"Recording {args.label}. Press Enter when the test has ended. ")
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled, nothing saved.")
        return
    save(args.output, start, now(), args.label)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
