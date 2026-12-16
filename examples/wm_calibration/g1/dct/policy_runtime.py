# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Stage the four frozen tracking modules without registering Isaac Lab simulator tasks."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from examples.wm_calibration.common import read_json, sha256_file


def prepare(source: Path, out: Path) -> None:
    """Copy the verified SuperMimic inference sources and their original license notices."""
    if out.exists():
        raise FileExistsError(f"Use a new policy directory instead of {out}")
    inputs = read_json(Path(__file__).with_name("reference.json"))["runtime"]["tracking_source"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        root = Path(work) / "policy"
        root.mkdir()
        for file in ("kinematics.py", "motion.py", "tracking.py", "networks.py"):
            package = "isaaclab_rl/supermimic" if file == "networks.py" else "isaaclab_tasks/contrib/g1_tracking"
            relative = Path(package) / file
            origin = source / "source" / relative.parts[0] / relative
            if sha256_file(origin) != inputs[file]:
                raise ValueError(f"Unexpected policy source for {relative}")
            # The normal task package registers every environment on import.
            # Empty initializers keep this standalone copy limited to policy math.
            for parent in reversed(relative.parents[:-1]):
                (root / parent).mkdir(exist_ok=True)
                (root / parent / "__init__.py").touch()
            shutil.copyfile(origin, root / relative)
        for license_file in ("LICENSE", "docs/licenses/dependencies/supermimic-license.txt"):
            (root / license_file).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / license_file, root / license_file)
        root.rename(out)


def main(argv=None):
    """Build an isolated policy import directory from the pinned Isaac Lab sources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Isaac Lab root with source/ and license notices.")
    parser.add_argument("--out", required=True, type=Path, help="New directory for use on PYTHONPATH.")
    args = parser.parse_args(argv)
    prepare(args.source, args.out)


if __name__ == "__main__":
    main()
