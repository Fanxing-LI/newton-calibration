# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the portable G1 acquisition schedule without downloading motion data."""

import hashlib
import unittest

from examples.wm_calibration.common import read_json
from examples.wm_calibration.g1.dct.prepare import prefix
from examples.wm_calibration.g1.dct.recordings import MOTIONS


class TestG1Motions(unittest.TestCase):
    def test_schedule(self):
        """Keep all 13 prefixes disjoint from both complete evaluations."""
        names = set()
        for split, count, total, extra in [("train", 13, 24000, 10), ("eval", 2, 24955, 0)]:
            manifest = read_json(MOTIONS / f"sysid_datasets_{split}/manifest.json")
            clips = manifest["clips"]
            self.assertEqual(len(clips), count)
            self.assertEqual(sum(item["collection_controls"] for item in clips), total)
            self.assertEqual(manifest["collection_seconds"], total / 50)
            self.assertEqual(manifest["source_fps"], 30)
            for clip in clips:
                self.assertNotIn(clip["name"], names)
                names.add(clip["name"])
                self.assertEqual(clip["file"], clip["name"] + ".csv")
                self.assertEqual(clip["start_control"], 0)
                self.assertEqual(clip["reference_controls"], clip["collection_controls"] + extra)
                self.assertEqual(clip["csv_frames"], 1 + clip["reference_controls"] * 3 // 5)
                if split == "eval":
                    self.assertEqual(clip["source_sha256"], clip["sha256"])

    def test_prefix(self):
        """Retain the source line endings and check both input and output identities."""
        raw = b"0,0\r\n1,2\r\n3,4"
        first = b"0,0\r\n1,2\r\n"
        clip = {
            "file": "clip.csv",
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "sha256": hashlib.sha256(first).hexdigest(),
            "csv_frames": 2,
        }
        self.assertEqual(prefix(raw, clip), first)
        with self.assertRaises(ValueError):
            prefix(raw[:-1], clip)
        with self.assertRaises(ValueError):
            prefix(raw, {**clip, "csv_frames": 1})
