"""Who is who, checked against the hand labels of the talk-show: share of the labeled people given the right person.

Each labeled person (labels.json from review_labels.py: man, woman, incrustation, unknown) is matched to the SAM 3D
Body track whose 2D points best overlap its box (IoU > 0.3), on the same frame. The points are first clipped to the
picture: in a close-up the model invents legs far below the frame, and the box of the raw points no longer overlaps
the labeled box (176 of 276 labels matched without clipping, as in merge_people.py; ``--no_clip``). The piece of that track holding the
frame gives the person chosen by a people.json (people_from_tracks.py, reid_people.py...). Two scores:

- ``majority``: each predicted person takes its most frequent label, ``other`` counts as an incrustation; the share
  of labels then right. Same rule as merge_people.py, so the numbers compare with the earlier ones.
- ``strict``: the people of the inserted explainer clip (labeled ``incrustation`` there, frames given by
  ``--explainer``) are a person of their own, and the other incrustations (split-screen dancers, posters) must be
  set aside (``other``): a person holding two labels is wrong for the smaller one.

Unknown labels are left out. Labels whose person has no mesh on that frame are counted apart (``no_mesh``).

    python research/sam3d_body/people_label_eval.py .e2e_outputs/extrait_talkshow/pipeline \\
        --labels .e2e_outputs/extrait_talkshow/identity_labels/labels.json \\
        --people people_tracks.json people_reid.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def iou(a, b) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


def frame_size(video: Path) -> tuple[int, int]:
    """Width and height of the video, read by ffprobe."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=width,height", "-of", "csv=p=0", str(video)],
                             capture_output=True, text=True, check=True).stdout
        width, height = (int(v) for v in out.strip().split(",")[:2])
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        sys.exit(f"error: cannot read the size of {video} ({error}); give --size")
    return width, height


def match_tracks(labels, frame_of, archives, size=None, min_iou=0.3):
    """(label, track, frame) per labeled person; track None when no mesh overlaps its box."""
    rows = {t: {int(f): i for i, f in enumerate(a["frames"])} for t, a in archives.items()}
    out = []
    for e in labels:
        if e["person"] == "unknown":
            continue
        x, y, w, h = e["bbox"]
        box, f, best = (x, y, x + w, y + h), frame_of[e["image"]], (min_iou, None)
        for t, a in archives.items():
            # The parameters were computed every second frame at first: the previous frame stands in.
            i = rows[t].get(f, rows[t].get(f - 1))
            if i is None:
                continue
            k = a["keypoints_2d"][i]
            if size is not None:
                k = np.clip(k, 0, np.array(size) - 1)
            score = iou(box, (*k.min(0), *k.max(0)))
            if score > best[0]:
                best = (score, t)
        out.append((e["person"], best[1], f))
    return out


def person_of(people, track, frame):
    """Person of the piece of this track holding this frame (ranges are inclusive, +1 for the old stride 2)."""
    for q in people["assignment"]:
        first, last = q["frames"]
        if str(q["track"]) == track and first <= frame <= last + 1:
            return "other" if q["person"] in ("other", "picture", None) else str(q["person"])
    return "other"


def scores(found, predicted, explainer):
    majority = {p: Counter(lab for (lab, *_), q in zip(found, predicted) if q == p).most_common(1)[0][0]
                for p in set(predicted)}
    majority["other"] = "incrustation"
    share = float(np.mean([majority[q] == lab for (lab, *_), q in zip(found, predicted)]))

    # Strict: the explainer is a person; the other incrustations must be "other".
    truth = ["explainer" if lab == "incrustation" and explainer[0] <= f <= explainer[1] else lab
             for lab, _, f in found]
    owner = {p: Counter(t for t, q in zip(truth, predicted) if q == p).most_common(1)[0][0]
             for p in set(predicted) if p != "other"}
    right = [(q == "other") if t == "incrustation" else (q != "other" and owner[q] == t)
             for t, q in zip(truth, predicted)]
    labels_per_person = {p: dict(Counter(t for t, q in zip(truth, predicted) if q == p)) for p in sorted(set(predicted))}
    return share, float(np.mean(right)), labels_per_person


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pipeline", type=Path, help="folder with the SAM 3D Body archives and the people files")
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, help="folder with frames.csv (default: next to labels)")
    parser.add_argument("--params", default="sam3d_params")
    parser.add_argument("--people", nargs="+", required=True, help="people files to score, in the pipeline folder")
    parser.add_argument("--explainer", type=int, nargs=2, default=(5916, 6668), help="frames of the explainer clip")
    parser.add_argument("--size", type=int, nargs=2, help="picture width and height (default: from input.mp4)")
    parser.add_argument("--no_clip", action="store_true", help="match on the raw points, as merge_people.py")
    parser.add_argument("--output", type=Path, help="JSON report")
    args = parser.parse_args()

    notes = args.annotations or args.labels.parent.parent / "pose_annotation"
    for path in (args.labels, notes / "frames.csv", args.pipeline / args.params,
                 *(args.pipeline / p for p in args.people)):
        if not path.exists():
            sys.exit(f"error: missing {path}")
    labels = json.loads(args.labels.read_text())["annotations"]
    frame_of = {}
    for line in (notes / "frames.csv").read_text().splitlines()[1:]:
        name, frame, _ = line.split(",")
        frame_of[name] = int(frame)
    missing = [e["image"] for e in labels if e["image"] not in frame_of]
    if missing:
        sys.exit(f"error: {len(missing)} labeled images not in frames.csv, e.g. {missing[0]}")
    archives = {}
    for path in sorted((args.pipeline / args.params).glob("*.npz"), key=lambda p: int(p.stem)):
        with np.load(path) as z:
            archives[path.stem] = {"frames": z["frames"], "keypoints_2d": z["keypoints_2d"]}
    if not archives:
        sys.exit(f"error: no archive in {args.pipeline / args.params}")

    size = None if args.no_clip else tuple(args.size or frame_size(args.pipeline / "input.mp4"))
    matched = match_tracks(labels, frame_of, archives, size)
    found = [m for m in matched if m[1] is not None]
    report = {"labeled": len(matched), "matched_to_a_mesh": len(found),
              "by_label": dict(Counter(m[0] for m in matched)),
              "no_mesh_by_label": dict(Counter(m[0] for m in matched if m[1] is None))}
    share, strict, per = scores(found, [t for _, t, _ in found], args.explainer)
    report["raw_tracks"] = {"majority": round(share, 3), "strict": round(strict, 3), "labels": per}
    print(f"{len(found)}/{len(matched)} labeled people on a mesh")
    print(f"{'raw SAM3 tracks':<24} majority {share:.1%}  strict {strict:.1%}  {per}")
    for name in args.people:
        people = json.loads((args.pipeline / name).read_text())
        predicted = [person_of(people, t, f) for _, t, f in found]
        share, strict, per = scores(found, predicted, args.explainer)
        report[name] = {"majority": round(share, 3), "strict": round(strict, 3), "labels": per}
        print(f"{name:<24} majority {share:.1%}  strict {strict:.1%}  {per}")
    if args.output:
        args.output.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
