"""MoVi clips for the avatar chain: the chosen actions of one subject and one fixed camera, end to end in input.mp4.

MoVi (York University, F round) films each subject doing 21 actions in a row with two calibrated cameras, PG1 (front)
and PG2 (side), synchronised with an optical motion capture (120 Hz). ``flags30`` gives each action's frames at 30 Hz.
Only the actions that test what the report questions are kept (gait, fast and sharp moves, hands), so the chain does
not spend hours on sitting or crawling. Between two actions, ``--gap`` black frames make a shot cut: the chain then
never smooths across two actions.

Writes ``<out>/S<subject>_PG<cam>/input.mp4`` (H.264, 30 fps) and ``clips.json``: per action, its first and last
frame in input.mp4 and in the original video. The original frame ``f`` matches mocap sample ``4 f`` (checked by
projecting the markers on the picture).

    python -I research/movi/prepare_clips.py .e2e_outputs/movi --subjects 1 2 3 4 5 --cams 1 2
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

ACTIONS = ("walking", "jogging", "running_in_spot", "jumping_jack", "kicking", "hand_clapping", "hand_waving",
           "throw/catch")


def load_move(root: Path, subject: int):
    path = root / "v3d" / "F_Subjects_1_45" / f"F_v3d_Subject_{subject}.mat"
    if not path.exists():
        sys.exit(f"error: missing {path}")
    return sio.loadmat(path, squeeze_me=True, struct_as_record=False)[f"Subject_{subject}_F"].move


def frame_count(video: Path) -> int:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                              "stream=nb_read_packets", "-of", "csv=p=0", str(video)],
                             capture_output=True, text=True, check=True).stdout
        return int(out.strip())
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        sys.exit(f"error: cannot count the frames of {video} ({error})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="MoVi folder with raw/ (videos) and v3d/")
    parser.add_argument("--subjects", type=int, nargs="+", default=[1])
    parser.add_argument("--cams", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--actions", nargs="+", default=list(ACTIONS))
    parser.add_argument("--gap", type=int, default=15, help="black frames between two actions")
    parser.add_argument("--out", type=Path, help="default: <root>/runs")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_root = args.out or args.root / "runs"
    for subject in args.subjects:
        move = load_move(args.root, subject)
        flags = {str(name): (int(a), int(b)) for name, (a, b) in zip(move.motions_list, move.flags30)}
        unknown = [a for a in args.actions if a not in flags]
        if unknown:
            sys.exit(f"error: subject {subject} has no action {unknown}; known: {sorted(flags)}")
        for cam in args.cams:
            video = args.root / "raw" / f"F_PG{cam}_Subject_{subject}_L.avi"
            if not video.exists():
                sys.exit(f"error: missing {video}")
            folder = out_root / f"S{subject}_PG{cam}"
            if (folder / "input.mp4").exists() and not args.overwrite:
                print(f"{folder.name}: kept (--overwrite to redo)")
                continue
            folder.mkdir(parents=True, exist_ok=True)
            total = frame_count(video)
            # Each action, then a black gap; trim to concat with one filter graph, frames counted exactly.
            parts, clips, position = [], [], 0
            for i, action in enumerate(args.actions):
                first, last = flags[action]
                if last >= total:
                    sys.exit(f"error: {action} ends at {last}, video {video.name} has {total} frames")
                parts.append(f"[0:v]trim=start_frame={first}:end_frame={last + 1},setpts=PTS-STARTPTS,format=yuvj420p,setsar=1[a{i}]")
                clips.append({"action": action, "input": [position, position + last - first],
                              "original": [first, last]})
                position += last - first + 1 + args.gap
            n = len(args.actions)
            parts.append(f"color=black:s=800x600:r=30,trim=end_frame={args.gap},format=yuvj420p,setsar=1[g]")
            parts.append(f"[g]split={n}" + "".join(f"[g{i}]" for i in range(n)))
            parts.append("".join(f"[a{i}][g{i}]" for i in range(n)) + f"concat=n={2 * n}:v=1:a=0,settb=1/30,setpts=N[v]")
            command = ["ffmpeg", "-v", "error", "-y", "-i", str(video), "-filter_complex", ";".join(parts),
                       "-map", "[v]", "-vsync", "passthrough", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(folder / "input.mp4")]
            try:
                subprocess.run(command, check=True)
            except (OSError, subprocess.CalledProcessError) as error:
                sys.exit(f"error: ffmpeg failed on {video} ({error})")
            made = frame_count(folder / "input.mp4")
            if made != position:
                sys.exit(f"error: {folder / 'input.mp4'} has {made} frames, {position} expected: the frame map is wrong")
            (folder / "clips.json").write_text(json.dumps({"subject": subject, "camera": f"PG{cam}", "gap": args.gap,
                                                          "clips": clips}, indent=1))
            print(f"{folder.name}: {made} frames, {n} actions")


if __name__ == "__main__":
    main()
