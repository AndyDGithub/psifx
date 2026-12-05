"""OKS on the talk-show annotations of the keypoints projected from each params folder's full mesh.

Every folder gets the same projection (``body_refit.points_2d``: MHR70 keypoints of the mesh, archive camera). Unlike the
``oks`` of ``smooth_params.py``, nothing is fitted per folder: there, the COCO regressor is fitted against the 2D points
stored in the archive, which a refit does not update, so the measure penalized the refitted folders (talk-show: 0.805
for the body refit, 0.856 here).

    python research/sam3d_body/oks_params.py .e2e_outputs/extrait_talkshow/pipeline \\
        .e2e_outputs/extrait_talkshow/pose_annotation .e2e_outputs/ext/ckpt/sam-3d-body-vith sam3d_face br_kd3
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research" / "pose_annotation"), str(Path(__file__).resolve().parent)]
from body_refit import MHR70, points_2d  # noqa: E402
from evaluate import evaluate, load_ground_truth  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pipeline", type=Path, help="folder with input.mp4 and the params folders")
    parser.add_argument("annotations", type=Path, help="folder with frames.csv and ground_truth.json")
    parser.add_argument("checkpoint", type=Path, help="folder with model.ckpt and assets/mhr_model.pt")
    parser.add_argument("params", nargs="+", help="params folders (<person>.npz) to measure")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    model = args.checkpoint / "assets" / "mhr_model.pt"
    for path in (model, args.checkpoint / "model.ckpt", args.annotations / "frames.csv",
                 args.annotations / "ground_truth.json", args.pipeline / "input.mp4"):
        if not path.is_file():
            sys.exit(f"error: missing {path}")
    import cv2

    mhr = torch.jit.load(str(model), map_location=args.device)
    state = torch.load(args.checkpoint / "model.ckpt", map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    if "head_pose.keypoint_mapping" not in state:
        sys.exit("error: head_pose.keypoint_mapping not in the checkpoint")
    mapping = state["head_pose.keypoint_mapping"][MHR70].float().to(args.device)
    del state
    capture = cv2.VideoCapture(str(args.pipeline / "input.mp4"))
    center = np.array([capture.get(cv2.CAP_PROP_FRAME_WIDTH) / 2, capture.get(cv2.CAP_PROP_FRAME_HEIGHT) / 2])
    capture.release()
    if not center.all():
        sys.exit("error: cannot read the size of input.mp4")
    with open(args.annotations / "frames.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    truth = load_ground_truth(args.annotations / "ground_truth.json")

    for name in args.params:
        paths = sorted((args.pipeline / name).glob("*.npz"))
        if not paths:
            sys.exit(f"error: no archives in {args.pipeline / name}")
        predictions = {r["file"]: [] for r in rows}
        for path in paths:
            a = dict(np.load(path))
            if "frames" not in a or "mhr_model_params" not in a:
                continue  # not a person archive
            index = {int(f): i for i, f in enumerate(a["frames"])}
            # An annotated frame not computed uses the frame before it, as in mesh_eval.annotations.
            wanted = [(r["file"], index.get(int(r["frame"]), index.get(int(r["frame"]) - 1))) for r in rows]
            wanted = [(f, i) for f, i in wanted if i is not None]
            if not wanted:
                continue
            uv = points_2d(mhr, mapping, a, np.array([i for _, i in wanted]), center, args.device)[:, :17]
            for (f, _), k in zip(wanted, uv):
                predictions[f].append(np.concatenate([k.astype(float), np.ones((17, 1))], 1))
        result = evaluate(predictions, truth, min_score=0.3)
        print(name, {k: round(float(result[k]), 3) for k in ("oks", "found", "pck@0.05", "pck@0.1")}, flush=True)


if __name__ == "__main__":
    main()
