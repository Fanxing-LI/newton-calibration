# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Prepare the two reference libraries from the 15 required G1-retargeted LAFAN1 motion files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import tempfile
from pathlib import Path

from examples.wm_calibration.common import read_json

from .recordings import MOTIONS


def prefix(raw: bytes, clip: dict) -> bytes:
    """Preserve all original values and line endings through the final required reference frame."""
    if hashlib.sha256(raw).hexdigest() != clip["source_sha256"]:
        raise ValueError(f"Unexpected source for {clip['file']}")
    data = b"".join(raw.splitlines(keepends=True)[: clip["csv_frames"]])
    if hashlib.sha256(data).hexdigest() != clip["sha256"]:
        raise ValueError(f"Incorrect reference span for {clip['file']}")
    return data


def prepare(source: Path, out: Path) -> None:
    """Write an acquisition sheet and separate train and evaluation folders."""
    if out.exists():
        raise FileExistsError(f"Supply a new motion output directory instead of {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        root = Path(work) / "motions"
        root.mkdir()
        with (root / "collection.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["split", "motion", "start_control", "stop_exclusive", "seconds", "lookahead_seconds"])
            for split in ("train", "eval"):
                folder = root / f"sysid_datasets_{split}"
                folder.mkdir()
                manifest = MOTIONS / folder.name / "manifest.json"
                shutil.copyfile(manifest, folder / manifest.name)
                for clip in read_json(manifest)["clips"]:
                    file = clip["file"]
                    (folder / file).write_bytes(prefix((source / file).read_bytes(), clip))
                    writer.writerow(
                        [
                            split,
                            clip["name"],
                            clip["start_control"],
                            clip["collection_controls"],
                            clip["collection_seconds"],
                            clip["extra_reference_seconds"],
                        ]
                    )
        root.rename(out)


def main(argv=None):
    """Export the exact motion files specified by the bundled manifests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Directory of full-length G1 CSVs.")
    parser.add_argument("--out", type=Path, required=True, help="New reference directory.")
    args = parser.parse_args(argv)
    prepare(args.source, args.out)


if __name__ == "__main__":
    main()
