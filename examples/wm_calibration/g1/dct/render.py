# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Render G1 reference kinematics at native speed, without a simulator rollout.

Use the G1 case MJCF, MuJoCo, Pillow with DejaVu Sans, and FFmpeg with libx264.
For headless rendering, set MUJOCO_GL=egl before invoking this module.
"""

from __future__ import annotations

# ruff: noqa: PLC0415 -- Keep graphics dependencies optional.
import argparse
import re
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from examples.wm_calibration.common import read_json, sha256_file

_WIDTH, _HEIGHT, _FPS = 1280, 720, 30
_CONTROL_HZ = 50
_G1 = Path(__file__).resolve().parents[1]
_MJCF = "assets/g1_description/g1_29dof.xml"


def _poses(folder: Path, clip: dict) -> np.ndarray:
    """Read the half-open acquisition interval in MuJoCo qpos order."""
    name = clip["name"]
    if not re.fullmatch(r"[\w-]+", name, re.ASCII) or clip["file"] != f"{name}.csv":
        raise ValueError(f"Invalid motion name or CSV path for {name}")
    path = folder / clip["file"]
    if sha256_file(path) != clip["sha256"]:
        raise ValueError(f"CSV digest mismatch for {name}")
    frames, remainder = divmod(clip["collection_controls"] * _FPS, _CONTROL_HZ)
    if clip["start_control"] != 0 or remainder or not 0 < frames < clip["csv_frames"]:
        raise ValueError(f"Collection window must start at zero and end on a source frame for {name}")
    raw = np.loadtxt(path, delimiter=",")
    if raw.shape != (clip["csv_frames"], 36) or not np.isfinite(raw).all():
        raise ValueError(f"Invalid G1 poses for {name}")
    if not np.allclose(np.linalg.norm(raw[:, 3:7], axis=1), 1, atol=1e-5):
        raise ValueError(f"Invalid root orientations for {name}")
    raw[:, 3:7] = raw[:, [6, 3, 4, 5]]
    return raw[:frames]


def _model(case: Path):
    """Add studio lighting and a metric grid around the original visual meshes."""
    import mujoco as mj

    xml = case / _MJCF
    reference = read_json(Path(__file__).with_name("reference.json"))
    if sha256_file(xml) != reference["case_files"][_MJCF]["sha256"]:
        raise ValueError("Expected the reference G1 MJCF and joint order")
    spec = mj.MjSpec.from_file(str(xml))
    world = spec.worldbody
    spec.add_texture(
        name="grid",
        type=mj.mjtTexture.mjTEXTURE_2D,
        builtin=mj.mjtBuiltin.mjBUILTIN_FLAT,
        width=192,
        height=192,
        rgb1=[0.205, 0.258, 0.297],
        mark=mj.mjtMark.mjMARK_EDGE,
        markrgb=[0.285, 0.347, 0.383],
    )
    mat = spec.add_material(name="floor", texuniform=True, texrepeat=[1.5, 1.5], specular=0)
    mat.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    world.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, material="floor", size=[0, 0, 0.2], group=1)
    directional = mj.mjtLightType.mjLIGHT_DIRECTIONAL
    world.add_light(
        type=directional, dir=[-0.42, -0.3, -1], diffuse=[0.53, 0.5, 0.47], specular=[0.5, 0.47, 0.37], castshadow=True
    )
    world.add_light(
        type=directional, dir=[0.5, -0.8, -0.4], diffuse=[0.45, 0.66, 0.85], specular=[0.55, 0.7, 0.9], castshadow=False
    )
    model = spec.compile()
    vis = model.vis
    vis.global_.offwidth, vis.global_.offheight = _WIDTH, _HEIGHT
    vis.global_.fovy = 23
    vis.headlight.ambient[:] = [0.315, 0.34, 0.39]
    vis.headlight.diffuse[:] = [0.39, 0.38, 0.35]
    vis.headlight.specular[:] = [0.15, 0.15, 0.16]
    vis.rgba.fog[:] = [0.11, 0.21, 0.29, 1]
    vis.map.fogstart, vis.map.fogend = 4.7 / model.stat.extent, 10.8 / model.stat.extent
    vis.map.shadowclip = 3.9 / model.stat.extent
    for i in np.flatnonzero((model.geom_group == 1) & (model.geom_dataid >= 0)):
        name = model.mesh(model.geom_dataid[i]).name
        if "hand" in name or "wrist" in name:
            rgb = [0.2, 0.247, 0.29]
        elif "shoulder_roll" in name or "hip_roll" in name:
            rgb = [0.45, 0.576, 0.67]
        else:
            rgb = [0.74, 0.77, 0.79] if model.geom_rgba[i, 0] > 0.5 else [0.114, 0.134, 0.157]
        model.geom_rgba[i, :3] = rgb
    return model


def _preview_start(poses: np.ndarray, count: int) -> int:
    """Pick a continuous excerpt with the greatest cumulative joint travel."""
    if len(poses) <= count:
        return 0
    travel = np.linalg.norm(np.diff(poses[:, 7:], axis=0), axis=1)
    return int(np.argmax(np.convolve(travel, np.ones(count - 1), mode="valid")))


def _clock(frame: int) -> str:
    seconds, fraction = divmod(frame, _FPS)
    return f"{seconds // 60:02}:{seconds % 60:02}.{100 * fraction // _FPS:02}"


def _frames(model, renderer, poses, name, split, index, count):
    import mujoco as mj
    from PIL import Image, ImageDraw, ImageFont

    data, options, camera = mj.MjData(model), mj.MjvOption(), mj.MjvCamera()
    options.geomgroup[:] = 0
    options.geomgroup[1] = 1
    camera.distance, camera.elevation, camera.azimuth = 4.83, -16, 142
    # Smooth camera translation only. Keep the recorded root height and foot contacts.
    kernel = np.exp(-0.5 * (np.arange(-18, 19) / 6) ** 2)
    xy = poses[:, :2]
    tracks = [np.convolve(np.pad(axis, 18, mode="edge"), kernel / kernel.sum(), mode="valid") for axis in xy.T]
    path = (xy - (xy.min(0) + xy.max(0)) / 2) * [1, -1]
    px_per_m = min(190 / max(1, np.ptp(xy[:, 0])), 120 / max(1, np.ptp(xy[:, 1])))
    path = path * px_per_m + [110, 80]
    points = list(map(tuple, path + np.array([1030, 111])))
    trace = Image.new("RGBA", (660, 480))
    ImageDraw.Draw(trace).line(list(map(tuple, 3 * path)), "#56798e", width=3)
    trace = trace.resize((220, 160), Image.Resampling.LANCZOS)

    accent, role = ("#61ead6", "TRAIN") if split == "train" else ("#ffc06c", "TEST")
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 32)
    clock = ImageFont.truetype("DejaVuSansMono.ttf", 21)
    white, muted = "#f7fcff", "#b5cfdc"
    for i, (row, x, y) in enumerate(zip(poses, *tracks, strict=True)):
        data.qpos[:] = row
        camera.lookat[:] = [x, y, 0.64]
        mj.mj_forward(model, data)
        renderer.update_scene(data, camera=camera, scene_option=options)
        # Follow the subject with the shadow map even on multi-metre runs.
        scene = renderer.scene
        scene.lights[1].pos[:] = [x + 2, y + 1.7, 5.5]
        scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1
        scene.flags[mj.mjtRndFlag.mjRND_FOG] = 1
        image = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(image)
        draw.text((42, 39), "G1   /   MOTION REFERENCE", accent, font=bold, anchor="lt")
        draw.text((40, 74), name, white, font=title, anchor="lt")
        draw.text((1238, 39), f"{role}    {index:02}  /  {count:02}", accent, font=bold, anchor="rt")
        draw.text((1238, 84), "ROOT PATH   /   XY", muted, font=bold, anchor="rt")
        image.paste(trace, (1030, 111), trace)
        draw.line((1238 - px_per_m, 290, 1238, 290), muted, width=2)
        draw.text((1226 - px_per_m, 289), "1 m", muted, font=bold, anchor="rm")
        draw.line(points[max(i - _FPS, 0) : i + 1], accent, width=3)
        u, v = points[i]
        draw.ellipse((u - 6, v - 6, u + 6, v + 6), fill=accent, outline=white, width=2)
        draw.text((42, 674), _clock(i), white, font=clock, anchor="lb")
        draw.text((1238, 674), _clock(len(poses)), white, font=clock, anchor="rb")
        draw.line((42, 692, 1238, 692), "#758fa2", width=3)
        draw.line((42, 692, 42 + 1196 * (i + 1) / len(poses), 692), accent, width=4)
        yield image.tobytes()


@contextmanager
def _encoder(target: Path, *, preview: bool = False):
    """Stream RGB frames to a web-compatible H.264 file."""
    quality = ["-crf", "20", "-maxrate", "1350k", "-bufsize", "2M"] if preview else ["-crf", "16"]
    size = "960:540" if preview else f"{_WIDTH}:{_HEIGHT}"
    # fmt: off
    command = [
        "ffmpeg", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{_WIDTH}x{_HEIGHT}", "-r", str(_FPS), "-i", "pipe:0", "-an",
        "-vf", f"scale={size}:out_color_matrix=bt709", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:v", "libx264", "-threads", "4", "-preset", "veryfast", *quality, "-movflags", "+faststart", str(target),
    ]
    # fmt: on
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        with process.stdin as stream:
            yield stream
        if process.wait():
            raise RuntimeError(f"FFmpeg failed on {target}")


def _join(out, split, clips):
    """Concatenate the original encoded clips with exact, frame-based chapters."""
    playlist, chapters = [], [";FFMETADATA1"]
    start = 0
    for name, poses in clips:
        playlist.append(f"file '{split}/{name}.mp4'")
        end = start + len(poses)
        chapters.extend(("[CHAPTER]", f"TIMEBASE=1/{_FPS}", f"START={start}", f"END={end}", f"title={name}"))
        start = end
    with tempfile.NamedTemporaryFile(dir=out, mode="w", encoding="utf-8") as listing:
        listing.write("\n".join(playlist) + "\n")
        listing.flush()
        # fmt: off
        command = [
            "ffmpeg", "-loglevel", "error", "-n", "-f", "concat", "-i", listing.name,
            "-f", "ffmetadata", "-i", "pipe:0", "-map_chapters", "1",
            "-c:v", "copy", "-movflags", "+faststart", str(out / f"{split}-full.mp4"),
        ]
        # fmt: on
        subprocess.run(
            command,
            check=True,
            input="\n".join(chapters) + "\n",
            text=True,
        )


def main() -> None:
    """Write one movie per motion, one chaptered reel and one short preview per split."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, type=Path, help="G1 case containing assets/g1_description/")
    parser.add_argument(
        "--motions", type=Path, default=_G1, help="Parent of sysid_datasets_train/ and sysid_datasets_eval/"
    )
    parser.add_argument("--out", required=True, type=Path, help="Output directory for new MP4 files")
    args = parser.parse_args()
    import mujoco as mj

    model = _model(args.case)
    with mj.Renderer(model, _HEIGHT, _WIDTH) as renderer:
        for split, seconds in (("train", 3), ("eval", 8)):
            folder = args.motions / f"sysid_datasets_{split}"
            manifest = read_json(folder / "manifest.json")
            if (
                manifest["dataset"] != folder.name
                or manifest["source_fps"] != _FPS
                or manifest["control_dt_s"] != 1 / _CONTROL_HZ
            ):
                raise ValueError(f"Invalid dataset or timing for {split}")
            clips = [(clip["name"], _poses(folder, clip)) for clip in manifest["clips"]]
            (args.out / split).mkdir(parents=True)
            with _encoder(args.out / f"{split}-preview.mp4", preview=True) as preview:
                for index, (name, poses) in enumerate(clips, 1):
                    print(f"{split} {index}/{len(clips)}   {name}   {_clock(len(poses))}", flush=True)
                    first = _preview_start(poses, seconds * _FPS)
                    with _encoder(args.out / split / f"{name}.mp4") as video:
                        for i, frame in enumerate(_frames(model, renderer, poses, name, split, index, len(clips))):
                            video.write(frame)
                            if first <= i < first + seconds * _FPS:
                                preview.write(frame)
            _join(args.out, split, clips)


if __name__ == "__main__":
    main()
