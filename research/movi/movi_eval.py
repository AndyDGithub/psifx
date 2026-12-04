"""Avatars judged against the MoVi motion capture: 3D joint error, gait parameters and fast moves.

The other videos of this work have no 3D ground truth: the avatars were judged against 2D detectors only. MoVi films
each subject with two calibrated cameras synchronised with an optical motion capture (67 markers, 120 Hz), from
which Visual3D computes the joint centres. The chain runs on the video only (``movi_chain.sh``); this script puts
the mocap joints in the camera frame (``X R + t``, MATLAB convention, checked by projecting the markers on the
picture) and compares, per action, for each avatar stage given by ``--params``:

1. **Joint error** on 12 joints (hips, knees, ankles, shoulders, elbows, wrists), in mm:
   ``mpjpe`` after aligning the hip centres (posture and depth inside the body), ``pa_mpjpe`` after a similarity
   Procrustes (posture alone, the usual benchmark measure), ``root_depth`` the error on the hip centre's distance to
   the camera (where the whole avatar stands).
2. **Foot order**: on the frames where the ankles are more than ``--min_feet`` apart along the walking direction,
   share of frames where the avatar has the same foot in front as the subject. A depth swap of the legs shows here.
3. **Gait** (walking, jogging): a step is the feet passing each other (signed ankle separation along the walking
   direction crossing from under -5 cm to over +5 cm); cadence = steps per minute between the first and last crossing, step
   length = median of the largest ankle separation between two crossings (m), knee range (max - min of the knee angle, degrees, median over legs)
   and hip range (thigh against the trunk). Each one avatar vs mocap.
4. **Fast moves** (all actions): for the wrists and ankles relative to the hip centre, amplitude (p95 - p5 of the
   position, summed over the axes) and peak speed (p95 of the speed) of the avatar divided by the mocap's, and the
   lag (frames) that best aligns the avatar's wrist speed with the mocap's.

The person is the track whose 2D points are nearest the projected mocap hips on each frame. A joint the mocap lost
on a frame is left out of that frame; a frame without both hips or with fewer than ``--min_joints`` joints is
left out. Writes ``<run>/movi_eval.json``; with several runs, ``--summary`` collects them.

    python research/movi/movi_eval.py .e2e_outputs/movi .e2e_outputs/movi/runs/S1_PG1 \\
        --checkpoint .e2e_outputs/ext/ckpt/sam-3d-body-vith --params sam3d_people sam3d_fixed
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sam3d_body"))
from motion_diag import camera_joints  # noqa: E402

# MoVi virtual marker (joint centre) -> MHR joint, same side (the subject's left is l_). In MoVi, xHIP is the hip
# joint and xHJC the hand joint (markerDescription), not the hip.
PAIRS = [("LHIP", "l_upleg"), ("RHIP", "r_upleg"), ("LKJC", "l_lowleg"), ("RKJC", "r_lowleg"),
         ("LAJC", "l_foot"), ("RAJC", "r_foot"), ("LSJC", "l_uparm"), ("RSJC", "r_uparm"),
         ("LEJC", "l_lowarm"), ("REJC", "r_lowarm"), ("LWJC", "l_wrist"), ("RWJC", "r_wrist")]
J = {name: i for i, (name, _) in enumerate(PAIRS)}
GAIT = ("walking", "jogging")
FEET = ("walking", "jogging", "running_in_spot", "kicking")


def load_mocap(root: Path, subject: int, cam: str):
    """Joint centres (n120, 12, 3) in metres, camera frame, NaN in gaps; and the projection pieces."""
    path = root / "v3d" / "F_Subjects_1_45" / f"F_v3d_Subject_{subject}.mat"
    if not path.exists():
        sys.exit(f"error: missing {path}")
    move = sio.loadmat(path, squeeze_me=True, struct_as_record=False)[f"Subject_{subject}_F"].move
    names = [str(move.markerName[i - 1]) for i in move.virtualMarkers]
    missing = [a for a, _ in PAIRS if a not in names]
    if missing:
        sys.exit(f"error: {path.name} has no joint centre {missing}")
    x = move.virtualMarkerLocation[:, [names.index(a) for a, _ in PAIRS]].astype(float)
    x[np.all(x == 0, axis=-1)] = np.nan  # Visual3D writes 0 where a joint is not computed.
    calib = root / "cams" / "Calib"
    ext = np.load(calib / f"Extrinsics_{cam}.npz")
    intr = np.load(calib / f"cameraParams_{cam}.npz")
    return (x @ ext["rotationMatrix"] + ext["translationVector"]) / 1000, intr["IntrinsicMatrix"].T


def project(x, k):
    return x[..., :2] / x[..., 2:] * k[[0, 1], [0, 1]] + k[:2, 2]


def procrustes(a, b):
    """b aligned on a by rotation, scale and translation (both (j, 3)), on the joints a has (no NaN)."""
    ok = ~np.isnan(a).any(-1)
    ma, mb = a[ok].mean(0), b[ok].mean(0)
    a0, b0 = a[ok] - ma, b[ok] - mb
    u, s, vt = np.linalg.svd(b0.T @ a0)
    d = np.sign(np.linalg.det(u @ vt))
    s[-1] *= d
    u[:, -1] *= d
    r = u @ vt
    return (b - mb) @ r * (s.sum() / (b0 ** 2).sum()) + ma


def angle(a, b, c):
    """Angle at b (degrees) of the segments b->a and b->c, per frame."""
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def gait(x, direction=None, fps=30.0):
    """Cadence, step length, knee and hip range from joints (n, 12, 3); NaN when too few steps.

    ``direction``: the walking direction, taken from the mocap and given to the avatar, so both signed separations
    use the same axis and sign (an SVD axis has an arbitrary sign)."""
    hips = (x[:, J["LHIP"]] + x[:, J["RHIP"]]) / 2
    shoulders = (x[:, J["LSJC"]] + x[:, J["RSJC"]]) / 2
    # Walking direction: main horizontal direction of the hip path (the subject walks back and forth in MoVi), or of
    # the ankle separation when the hips barely move (jogging on a short line).
    sep = x[:, J["LAJC"]] - x[:, J["RAJC"]]
    if direction is None:
        flat = np.delete(sep, 1, axis=1)  # camera y is vertical
        flat = flat[~np.isnan(flat).any(-1)]
        flat = flat - flat.mean(0)
        direction = np.linalg.svd(flat, full_matrices=False)[2][0]
    signed = np.delete(sep, 1, axis=1) @ direction
    distance = np.abs(signed)
    gap = np.isnan(distance)
    if gap.any() and not gap.all():  # short mocap gaps bridged for the peak search only
        distance = np.interp(np.arange(len(distance)), np.flatnonzero(~gap), distance[~gap])
    # A step is the feet passing each other: the signed separation goes from under -h to over +h (or back). A
    # pause, feet apart, makes no crossing, unlike a peak count.
    h, side, crossings = 0.05, 0, []
    filled = np.interp(np.arange(len(signed)), np.flatnonzero(~np.isnan(signed)), signed[~np.isnan(signed)])
    for i, s in enumerate(filled):
        now = 1 if s > h else -1 if s < -h else 0
        if now and side and now != side:
            crossings.append(i)
        side = now or side
    steps = np.diff(crossings)
    length = [np.max(distance[a:b]) for a, b in zip(crossings[:-1], crossings[1:])]
    knee = np.concatenate([angle(x[:, J[f"{s}HIP"]], x[:, J[f"{s}KJC"]], x[:, J[f"{s}AJC"]]) for s in "LR"])
    trunk = shoulders - hips
    hip = [angle(x[:, J[f"{s}KJC"]], x[:, J[f"{s}HIP"]], x[:, J[f"{s}HIP"]] + trunk) for s in "LR"]
    rng = lambda a: float(np.nanpercentile(a, 95) - np.nanpercentile(a, 5))  # noqa: E731
    n = len(knee) // 2
    return {
        "steps": len(steps),
        # Steps over the time from the first to the last crossing: a median of whole frames jumps (6 or 7 frames
        # per jogging step: 138 or 129 steps per minute).
        "cadence_spm": float(60 * fps * len(steps) / (crossings[-1] - crossings[0])) if len(steps) >= 3 else float("nan"),
        "step_length_m": float(np.median(length)) if len(steps) >= 3 else float("nan"),
        "knee_range_deg": float(np.median([rng(knee[:n]), rng(knee[n:])])),
        "hip_range_deg": float(np.median([rng(h) for h in hip])),
    }, signed, direction


def moves(pred, true, fps=30.0):
    """Amplitude and peak speed ratios of wrists and ankles (relative to the hip centre), and wrist speed lag."""
    def rel(x):
        return x - (x[:, [J["LHIP"]]] + x[:, [J["RHIP"]]]) / 2
    p, t = rel(pred), rel(true)
    out = {}
    for part, joints in (("wrists", ["LWJC", "RWJC"]), ("ankles", ["LAJC", "RAJC"])):
        idx = [J[j] for j in joints]
        amp = lambda x: (np.nanpercentile(x[:, idx], 95, 0) - np.nanpercentile(x[:, idx], 5, 0)).sum(-1)  # noqa: E731
        speed = lambda x: np.nanpercentile(np.linalg.norm(np.diff(x[:, idx], axis=0), axis=-1) * fps, 95, 0)  # noqa: E731
        out[f"{part}_amplitude_ratio"] = float(np.mean(amp(p) / amp(t)))
        out[f"{part}_peak_speed_ratio"] = float(np.mean(speed(p) / speed(t)))
        out[f"{part}_peak_speed_true_ms"] = float(np.mean(speed(t)))
    vp = np.linalg.norm(np.diff(p[:, [J["LWJC"], J["RWJC"]]], axis=0), axis=-1).sum(-1)
    vt = np.linalg.norm(np.diff(t[:, [J["LWJC"], J["RWJC"]]], axis=0), axis=-1).sum(-1)
    lags = range(-6, 7)
    def corr(a, b):
        ok = ~(np.isnan(a) | np.isnan(b))
        return np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 10 else np.nan
    score = [corr(vp[max(0, l):len(vp) + min(0, l)], vt[max(0, -l):len(vt) + min(0, -l)]) for l in lags]
    out["wrist_lag_frames"] = int(list(lags)[int(np.nanargmax(score))])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="MoVi folder with v3d/ and cams/")
    parser.add_argument("runs", type=Path, nargs="+", help="run folders made by prepare_clips.py and movi_chain.sh")
    parser.add_argument("--checkpoint", type=Path, required=True, help="folder with assets/mhr_model.pt")
    parser.add_argument("--params", nargs="+", default=["sam3d_people", "sam3d_fixed"])
    parser.add_argument("--min_feet", type=float, default=0.10, help="ankle separation (m) for the foot order")
    parser.add_argument("--min_joints", type=int, default=8, help="captured joints (of 12) for a frame to count")
    parser.add_argument("--edge", type=int, default=3, help="frames left out at each end of an action")
    parser.add_argument("--summary", type=Path, help="JSON collecting every run")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    model = args.checkpoint / "assets" / "mhr_model.pt"
    if not model.exists():
        sys.exit(f"error: missing {model}")
    mhr = torch.jit.load(str(model), map_location=args.device)
    names = list(mhr.character_torch.skeleton.joint_names)
    mhr_idx = [names.index(m) for _, m in PAIRS]
    summary = {}
    for run in args.runs:
        info_path = run / "clips.json"
        if not info_path.exists():
            sys.exit(f"error: missing {info_path}")
        info = json.loads(info_path.read_text())
        mocap, k = load_mocap(args.root, info["subject"], info["camera"])
        report = {"subject": info["subject"], "camera": info["camera"]}
        for params in args.params:
            folder = run / params
            archives = sorted(folder.glob("*.npz"), key=lambda p: int(p.stem)) if folder.is_dir() else []
            if not archives:
                sys.exit(f"error: no archive in {folder}")
            tracks = []
            for path in archives:
                with np.load(path) as npz:
                    a = {key: npz[key] for key in npz.files}
                joints = camera_joints(a, mhr, args.device)[:, mhr_idx]
                tracks.append(({int(f): i for i, f in enumerate(a["frames"])}, a["keypoints_2d"], joints))
            per_action = {}
            for clip in info["clips"]:
                first, last = clip["input"]
                rows_pred, rows_true = [], []
                for f in range(first + args.edge, last + 1 - args.edge):
                    t = mocap[4 * (clip["original"][0] + f - first)]
                    # A frame counts when its hips and at least --min_joints joints were captured; a joint the
                    # mocap lost (NaN) is left out of every measure on that frame.
                    missing = np.isnan(t).any(-1)
                    if missing[:2].any() or (~missing).sum() < args.min_joints:
                        continue
                    hips2d = project((t[J["LHIP"]] + t[J["RHIP"]]) / 2, k)
                    best = None
                    for position, kp2d, joints in tracks:
                        i = position.get(f)
                        if i is None:
                            continue
                        d = np.linalg.norm(kp2d[i].mean(0) - hips2d)
                        if best is None or d < best[0]:
                            best = (d, joints[i])
                    if best is not None:
                        rows_pred.append(best[1])
                        rows_true.append(t)
                n_frames = last - first + 1 - 2 * args.edge
                if len(rows_true) < 0.5 * n_frames:
                    per_action[clip["action"]] = {"frames": len(rows_true), "note": "under half the frames covered"}
                    continue
                p, t = np.array(rows_pred), np.array(rows_true)
                hp, ht = (p[:, 0] + p[:, 1]) / 2, (t[:, 0] + t[:, 1]) / 2
                aligned = p - hp[:, None] + ht[:, None]
                pa = np.array([procrustes(tt, pp) for tt, pp in zip(t, p)])
                row = {"frames": len(t), "covered": round(len(t) / n_frames, 3),
                       "mpjpe_mm": float(np.nanmean(np.linalg.norm(aligned - t, axis=-1)) * 1000),
                       "pa_mpjpe_mm": float(np.nanmean(np.linalg.norm(pa - t, axis=-1)) * 1000),
                       "root_depth_mm": float(np.median(np.abs(hp[:, 2] - ht[:, 2])) * 1000),
                       "per_joint_pa_mm": {name: float(np.nanmean(np.linalg.norm(pa[:, i] - t[:, i], axis=-1)) * 1000)
                                           for i, (name, _) in enumerate(PAIRS)}}
                g_true, s_true, direction = gait(t)
                g_pred, s_pred, _ = gait(p, direction)
                apart = (np.abs(s_true) > args.min_feet) & ~np.isnan(s_pred)
                if clip["action"] in FEET and apart.any():  # only where the feet move one past the other
                    row["foot_order"] = float(np.mean(np.sign(s_pred[apart]) == np.sign(s_true[apart])))
                if clip["action"] in GAIT:
                    row["gait_true"], row["gait_avatar"] = g_true, g_pred
                row.update(moves(p, t))
                per_action[clip["action"]] = row
            report[params] = per_action
            print(f"{run.name} {params}")
            for action, row in per_action.items():
                if "mpjpe_mm" not in row:
                    print(f"  {action:<16} {row}")
                    continue
                line = (f"  {action:<16} MPJPE {row['mpjpe_mm']:5.0f}  PA {row['pa_mpjpe_mm']:4.0f}  depth "
                        f"{row['root_depth_mm']:5.0f}  feet {row.get('foot_order', float('nan')):.2f}  wrist amp "
                        f"{row['wrists_amplitude_ratio']:.2f} speed {row['wrists_peak_speed_ratio']:.2f} lag "
                        f"{row['wrist_lag_frames']:+d}")
                if "gait_true" in row:
                    gt, ga = row["gait_true"], row["gait_avatar"]
                    line += "  gait " + " ".join(f"{key.split('_')[0]} {ga[key]:.2f}/{gt[key]:.2f}" for key in gt)
                print(line)
        (run / "movi_eval.json").write_text(json.dumps(report, indent=1))
        summary[run.name] = report
    if args.summary:
        args.summary.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
