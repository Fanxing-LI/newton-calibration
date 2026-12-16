# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check isolation of the frozen G1 policy from optional simulator packages."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from examples.wm_calibration.g1.dct import policy_runtime


class TestG1PolicyRuntime(unittest.TestCase):
    def test_runtime(self):
        """Keep only the four math modules, empty initializers and license notices."""
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            hashes = {}
            for name in ("kinematics.py", "motion.py", "tracking.py", "networks.py"):
                package = "isaaclab_rl/supermimic" if name == "networks.py" else "isaaclab_tasks/contrib/g1_tracking"
                origin = src / "source" / package.split("/", maxsplit=1)[0] / package / name
                origin.parent.mkdir(parents=True, exist_ok=True)
                origin.write_text(name)
                hashes[name] = hashlib.sha256(origin.read_bytes()).hexdigest()
                (origin.parent / "__init__.py").write_text("raise RuntimeError")
            for name in ("LICENSE", "docs/licenses/dependencies/supermimic-license.txt"):
                (src / name).parent.mkdir(parents=True, exist_ok=True)
                (src / name).write_text("notice")

            out = src / "standalone"
            with patch.object(policy_runtime, "read_json", return_value={"runtime": {"tracking_source": hashes}}):
                policy_runtime.prepare(src, out)
                self.assertEqual((out / "LICENSE").read_text(), "notice")
                self.assertEqual((out / "docs/licenses/dependencies/supermimic-license.txt").read_text(), "notice")
                self.assertEqual({p.name for p in out.rglob("*.py") if p.name != "__init__.py"}, set(hashes))
                self.assertEqual(len(list(out.rglob("__init__.py"))), 5)
                self.assertTrue(all(not p.read_bytes() for p in out.rglob("__init__.py")))
                with self.assertRaises(FileExistsError):
                    policy_runtime.prepare(src, out)
                hashes["motion.py"] = "invalid"
                with self.assertRaises(ValueError):
                    policy_runtime.prepare(src, src / "rejected")
                self.assertFalse((src / "rejected").exists())
