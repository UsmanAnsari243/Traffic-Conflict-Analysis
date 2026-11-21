"""Tracking accuracy (MOTA, IDF1, ID switches) against hand-labelled boxes.

Ground truth and predictions are DataFrames with columns: frame, track_id, x1, y1, x2, y2.
Label ~300 frames of one clip (e.g. in CVAT, export "MOT 1.1" -> `load_mot`) and compare with
data/interim/tracks/<scene>.csv. Pure numpy/scipy, no motmetrics dependency.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

COLS = ["frame", "track_id", "x1", "y1", "x2", "y2"]


def load_mot(path: str) -> pd.DataFrame:
    """MOT-challenge txt: frame,id,x,y,w,h,... -> corner format (frames 1-indexed in the file)."""
    d = pd.read_csv(path, header=None, usecols=range(6), names=["frame", "track_id", "x", "y", "w", "h"])
    d["frame"] -= 1
    return pd.DataFrame({"frame": d.frame, "track_id": d.track_id, "x1": d.x, "y1": d.y,
                         "x2": d.x + d.w, "y2": d.y + d.h})


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (n,4), b: (m,4) corner boxes -> (n,m) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def evaluate_tracking(gt: pd.DataFrame, pred: pd.DataFrame, iou_thr: float = 0.5) -> dict:
    """MOTA = 1 - (FN + FP + IDSW) / GT;  IDF1 = 2 IDTP / (2 IDTP + IDFP + IDFN)."""
    fn = fp = idsw = matches = n_gt = 0
    last: dict = {}                              # gt id -> pred id it was last matched to
    pair_frames: dict = {}                       # (gt id, pred id) -> frames where they overlap (for IDF1)
    for f in sorted(set(gt.frame) | set(pred.frame)):
        g = gt[gt.frame == f]; p = pred[pred.frame == f]
        n_gt += len(g)
        iou = iou_matrix(g[["x1", "y1", "x2", "y2"]].to_numpy(float), p[["x1", "y1", "x2", "y2"]].to_numpy(float))
        gi, pj = linear_sum_assignment(-iou) if iou.size else ([], [])
        ok = [(i, j) for i, j in zip(gi, pj) if iou[i, j] >= iou_thr]
        matches += len(ok); fn += len(g) - len(ok); fp += len(p) - len(ok)
        gids, pids = g.track_id.to_numpy(), p.track_id.to_numpy()
        for i, j in ok:
            if gids[i] in last and last[gids[i]] != pids[j]:
                idsw += 1
            last[gids[i]] = pids[j]
        # IDF1 counts every overlapping pair, then picks the best global one-to-one identity mapping
        for i in range(len(g)):
            for j in range(len(p)):
                if iou[i, j] >= iou_thr:
                    k = (gids[i], pids[j]); pair_frames[k] = pair_frames.get(k, 0) + 1
    gt_ids = sorted(gt.track_id.unique()); pr_ids = sorted(pred.track_id.unique())
    cost = np.zeros((len(gt_ids), len(pr_ids)))
    for (a, b), c in pair_frames.items():
        cost[gt_ids.index(a), pr_ids.index(b)] = c
    idtp = cost[linear_sum_assignment(-cost)].sum() if cost.size else 0
    n_pred = len(pred)
    idf1 = 2 * idtp / max(n_gt + n_pred, 1)
    return {"mota": 1 - (fn + fp + idsw) / max(n_gt, 1), "idf1": float(idf1),
            "id_switches": int(idsw), "false_negatives": int(fn), "false_positives": int(fp),
            "gt_boxes": int(n_gt), "recall": matches / max(n_gt, 1), "precision": matches / max(n_pred, 1)}


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser(description="Score tracks against hand-labelled MOT ground truth.")
    ap.add_argument("--gt", required=True, help="MOT txt from CVAT")
    ap.add_argument("--tracks", required=True, help="data/interim/tracks/<scene>.csv")
    ap.add_argument("--out", default="evaluation/results/tracking.json")
    a = ap.parse_args()
    gt = load_mot(a.gt); pr = pd.read_csv(a.tracks)[COLS]
    gt = gt[gt.frame.between(pr.frame.min(), pr.frame.max())]
    res = evaluate_tracking(gt, pr)
    json.dump(res, open(a.out, "w"), indent=2); print(json.dumps(res, indent=2))
