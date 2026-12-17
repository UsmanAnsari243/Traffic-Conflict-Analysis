import pandas as pd

from evaluation.tracking import evaluate_tracking


def _boxes(rows):
    return pd.DataFrame(rows, columns=["frame", "track_id", "x1", "y1", "x2", "y2"])


def test_perfect_tracking():
    gt = _boxes([(f, 1, 10 + f, 10, 50 + f, 40) for f in range(10)])
    r = evaluate_tracking(gt, gt.copy())
    assert r["mota"] == 1.0 and r["idf1"] == 1.0 and r["id_switches"] == 0


def test_id_switch_is_counted():
    gt = _boxes([(f, 1, 10, 10, 50, 40) for f in range(10)])
    pr = gt.copy(); pr.loc[pr.frame >= 5, "track_id"] = 2
    r = evaluate_tracking(gt, pr)
    assert r["id_switches"] == 1 and r["mota"] == 0.9 and r["idf1"] == 0.5


def test_missed_and_false_boxes():
    gt = _boxes([(f, 1, 10, 10, 50, 40) for f in range(10)])
    pr = _boxes([(f, 1, 10, 10, 50, 40) for f in range(5)] + [(f, 9, 200, 200, 240, 230) for f in range(5)])
    r = evaluate_tracking(gt, pr)
    assert r["false_negatives"] == 5 and r["false_positives"] == 5 and r["mota"] == 0.0
