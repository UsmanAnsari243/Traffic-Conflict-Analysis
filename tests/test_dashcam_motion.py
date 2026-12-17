"""Dashcam handling: ego-motion compensation, parked-vehicle locking, host track 0, horizon handling.

A synthetic dashcam clip is rendered from a known world: a textured road plane seen through
default_homography, the camera driving forward at EGO_V, one parked car and one lead car.
Ground truth is exact, so speeds can be checked numerically.
"""
import cv2
import numpy as np
import pandas as pd
import pytest

from traffic_conflict.trajectory.calibration import default_homography
from traffic_conflict.trajectory.motion import (
    EGO_TRACK_ID,
    filter_ego_tracks,
    is_ego_box,
    tracks_to_trajectories,
)

W, H_PX, FPS, SECONDS = 640, 360, 30, 4.0
EGO_V = 12.0          # m/s (43 km/h)
LEAD_V = 8.0          # m/s, same lane, ahead
PPM, X0, Y0 = 16, -20.0, -10.0          # texture: pixels per metre, world origin of texel (0, 0)
TEX_W, TEX_H = int(65 * PPM), int(140 * PPM)


def _footprint(x0, y0, x1, y1):
    return np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def _render(path, include_hood=False):
    rng = np.random.default_rng(0)
    tex = cv2.GaussianBlur(rng.integers(0, 255, (TEX_H, TEX_W), dtype=np.uint8), (0, 0), 1.2)
    tex = cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR)
    tex2world = np.array([[1 / PPM, 0, X0], [0, 1 / PPM, Y0], [0, 0, 1]])
    g2p = np.linalg.inv(default_homography(W, H_PX))           # ground (camera frame, metres) -> pixel
    parked = _footprint(2.0, 14.0, 4.0, 18.5)                  # world metres, never moves
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H_PX))
    rows = []
    for f in range(int(FPS * SECONDS)):
        t = f / FPS
        ey = EGO_V * t
        world2cam = np.array([[1, 0, 0], [0, 1, -ey], [0, 0, 1]])
        frame = cv2.warpPerspective(tex, g2p @ world2cam @ tex2world, (W, H_PX))
        lead = _footprint(11.5, 22.0 + LEAD_V * t, 13.5, 26.5 + LEAD_V * t)
        for tid, fp, colour in ((1, parked, (40, 40, 200)), (2, lead, (200, 120, 40))):
            cam = fp - np.float32([0, ey])
            pix = cv2.perspectiveTransform(cam.reshape(-1, 1, 2), g2p).reshape(-1, 2)
            if pix[:, 1].max() > H_PX or pix[:, 1].min() < 0:
                continue
            cv2.fillPoly(frame, [pix.astype(np.int32)], colour)
            x1, y1 = pix.min(0)
            x2, y2 = pix.max(0)
            rows.append({"scene_id": "dash", "frame": f, "track_id": tid, "cls": "car", "conf": 0.9,
                             "x1": x1, "y1": y1 - 0.6 * (x2 - x1), "x2": x2, "y2": y2})   # box taller than footprint, like YOLO
        if include_hood:
            cv2.rectangle(frame, (0, int(0.9 * H_PX)), (W, H_PX), (30, 30, 30), -1)
            rows.append({"scene_id": "dash", "frame": f, "track_id": 9, "cls": "car", "conf": 0.8,
                             "x1": 0, "y1": 0.9 * H_PX, "x2": W, "y2": H_PX})
        writer.write(frame)
    writer.release()
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def dashcam(tmp_path_factory):
    path = tmp_path_factory.mktemp("dash") / "dashcam.mp4"
    tracks = _render(path)
    info = {}
    traj = tracks_to_trajectories(tracks, default_homography(W, H_PX), FPS, video_path=str(path),
                                  frame_dims=(W, H_PX), info=info)
    return traj, info


def _median_speed(traj, tid):
    tr = traj[traj.track_id == tid]
    mid = tr[(tr.t > tr.t.min() + 0.5) & (tr.t < tr.t.max() - 0.5)]
    return float(mid.speed.median())


def test_moving_camera_is_detected_by_odometry(dashcam):
    _, info = dashcam
    assert info["camera"] == "moving"
    assert info["ego_motion"] == "visual_odometry"


def test_host_vehicle_is_track_zero_with_its_real_speed(dashcam):
    traj, info = dashcam
    assert EGO_TRACK_ID in set(traj.track_id)
    assert abs(_median_speed(traj, EGO_TRACK_ID) - EGO_V) < 1.5
    assert abs(info["ego_speed_kmh"] - EGO_V * 3.6) < 5.5


def test_parked_car_reads_zero_not_minus_camera_speed(dashcam):
    traj, info = dashcam
    assert _median_speed(traj, 1) < 0.5          # was ~EGO_V before ego-motion compensation
    assert 1 in info["parked_tracks"]


def test_lead_car_has_ground_speed_not_relative_speed(dashcam):
    traj, info = dashcam
    assert abs(_median_speed(traj, 2) - LEAD_V) < 1.5   # relative speed would be ~4 m/s
    assert 2 not in info["parked_tracks"]


def test_host_lead_pair_closes_at_relative_speed(dashcam):
    from traffic_conflict.metrics.pairs import build_pairs
    traj, _ = dashcam
    p = build_pairs(traj)
    hl = p[p.pair_id == f"{EGO_TRACK_ID}_2"]
    assert len(hl)
    assert abs(hl.closing_speed.median() - (EGO_V - LEAD_V)) < 1.5


def test_hood_box_is_removed_and_host_kept(tmp_path):
    path = tmp_path / "hood.mp4"
    tracks = _render(path, include_hood=True)
    traj = tracks_to_trajectories(tracks, default_homography(W, H_PX), FPS, video_path=str(path),
                                  frame_dims=(W, H_PX))
    assert 9 not in set(traj.track_id)
    assert EGO_TRACK_ID in set(traj.track_id)


def test_horizon_detections_are_dropped():
    """Boxes whose ground contact is above the calibrated region would explode into fake speeds."""
    n = 60
    far = pd.DataFrame({"scene_id": "s", "frame": np.arange(n), "track_id": 3, "cls": "car", "conf": 0.9,
                        "x1": 300.0, "x2": 320.0, "y1": 100.0,
                        "y2": 0.30 * H_PX + np.random.default_rng(1).normal(0, 1.5, n)})
    traj = tracks_to_trajectories(far, default_homography(W, H_PX), FPS, frame_dims=(W, H_PX))
    assert traj.empty


def test_static_camera_parked_car_is_locked(tmp_path):
    """Fixed CCTV: a parked car with box jitter must read 0 km/h; a moving car keeps its speed."""
    rng = np.random.default_rng(2)
    tex = cv2.cvtColor(cv2.GaussianBlur(rng.integers(0, 255, (H_PX, W), dtype=np.uint8), (0, 0), 1.2),
                       cv2.COLOR_GRAY2BGR)
    g2p = np.linalg.inv(default_homography(W, H_PX))
    path = tmp_path / "cctv.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H_PX))
    rows = []
    for f in range(int(FPS * 3)):
        t = f / FPS
        frame = tex.copy()
        for tid, fp in ((1, _footprint(3, 10, 5, 14.5)), (2, _footprint(15, 5 + 6 * t, 17, 9.5 + 6 * t))):
            pix = cv2.perspectiveTransform(fp.reshape(-1, 1, 2), g2p).reshape(-1, 2)
            cv2.fillPoly(frame, [pix.astype(np.int32)], (40, 40, 200))
            (x1, y1), (x2, y2) = pix.min(0), pix.max(0)
            j = rng.normal(0, 0.7, 2)
            rows.append({"scene_id": "cctv", "frame": f, "track_id": tid, "cls": "car", "conf": 0.9,
                             "x1": x1 + j[0], "y1": y1, "x2": x2 + j[0], "y2": y2 + j[1]})
        writer.write(frame)
    writer.release()
    info = {}
    traj = tracks_to_trajectories(pd.DataFrame(rows), default_homography(W, H_PX), FPS, video_path=str(path),
                                  frame_dims=(W, H_PX), info=info)
    assert info["camera"] == "static"
    assert EGO_TRACK_ID not in set(traj.track_id)
    assert _median_speed(traj, 1) == 0.0
    assert abs(_median_speed(traj, 2) - 6.0) < 1.0


def test_parked_state_debounce_keeps_real_pull_outs():
    """Short 'moving' blips (box clipped at the frame edge, a detector glitch) must not un-park a stopped car,
    but a car that really drives off after being parked must keep its motion."""
    from traffic_conflict.trajectory.motion import _debounce_static
    fps = 30.0
    pull_out = np.r_[np.ones(60, bool), np.zeros(60, bool)]            # parked 2 s, then drives 2 s
    assert not _debounce_static(pull_out, fps)[60:].any()
    glitch = np.r_[np.ones(40, bool), np.zeros(9, bool), np.ones(40, bool)]   # 0.3 s blip mid-stop
    assert _debounce_static(glitch, fps).all()
    leaving = np.r_[np.ones(60, bool), np.zeros(12, bool)]             # clipped box as it leaves the view
    assert _debounce_static(leaving, fps).all()


def test_short_fast_track_is_kept():
    """A car visible for 0.8 s with detector gaps (40 of 50 fps frames) is the oncoming car that matters,
    not flicker: it must survive (the old rule needed a full second of detections and dropped it)."""
    fps, n = 50, 40
    frames = np.sort(np.random.default_rng(3).choice(np.arange(42), n, replace=False))
    y2 = np.linspace(0.55, 0.9, n) * H_PX
    tracks = pd.DataFrame({"scene_id": "s", "frame": frames, "track_id": 8, "cls": "car", "conf": 0.9,
                           "x1": 300.0, "x2": 340.0, "y1": y2 - 30, "y2": y2})
    traj = tracks_to_trajectories(tracks, default_homography(W, H_PX), fps, frame_dims=(W, H_PX))
    assert 8 in set(traj.track_id)
    flicker = tracks.iloc[:10]                                         # 0.2 s: still dropped
    assert tracks_to_trajectories(flicker, default_homography(W, H_PX), fps, frame_dims=(W, H_PX)).empty


def test_is_ego_box():
    assert is_ego_box(0, 300, 640, 360, 640, 360)
    assert not is_ego_box(200, 150, 320, 240, 640, 360)
    tracks = pd.DataFrame([{"track_id": 4, "x1": 0, "y1": 320, "x2": 640, "y2": 360}])
    _, ego = filter_ego_tracks(tracks, 640, 360)
    assert ego == {4}


def test_letterbox_bars_are_found(tmp_path):
    from traffic_conflict.trajectory.motion import detect_active_area
    path = tmp_path / "bars.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H_PX))
    rng = np.random.default_rng(1)
    for _ in range(10):
        im = np.zeros((H_PX, W, 3), np.uint8)
        im[40:H_PX - 40] = rng.integers(60, 255, (H_PX - 80, W, 3), dtype=np.uint8)
        vw.write(im)
    vw.release()
    x0, y0, x1, y1 = detect_active_area(str(path))
    assert (x0, x1) == (0, W) and abs(y0 - 40) <= 2 and abs(y1 - (H_PX - 40)) <= 2


def test_box_cut_by_picture_edge_keeps_its_ground_point():
    """A stopped car whose box is cut off as the camera turns away must not appear to drive off."""
    from traffic_conflict.trajectory.motion import _unclip_contact_points
    rows = [{"track_id": 1, "frame": f, "x1": x1, "x2": x1 + 200, "y1": 100, "y2": 300} for f, x1 in
            enumerate([60, 40, 20])]
    rows += [{"track_id": 1, "frame": 3 + i, "x1": 0, "x2": x2, "y1": 100, "y2": 300} for i, x2 in
             enumerate([200, 180, 160])]   # the camera keeps turning: true centre keeps moving 20 px/frame
    t = pd.DataFrame(rows)
    t["u"], t["v"] = (t.x1 + t.x2) / 2, t.y2
    out = _unclip_contact_points(t, W, H_PX).sort_values("frame")
    du = np.diff(out.u.to_numpy())
    assert np.all(np.abs(du + 20) <= 6)        # steady image motion, no jump when the box hits the edge


def test_close_car_filling_the_bottom_is_not_taken_for_the_host():
    """Handlebars are glued to the camera; a car pulling out right in front moves across the picture."""
    bars = [{"track_id": 1, "frame": f, "x1": 0, "y1": 300, "x2": 640, "y2": 359} for f in range(10)]
    car = [{"track_id": 2, "frame": f, "x1": 100, "y1": 150 - 5 * f, "x2": 400, "y2": 250 + 12 * f}
           for f in range(10)]
    _, ego = filter_ego_tracks(pd.DataFrame(bars + car), 640, 360)
    assert ego == {1}


def test_repeated_frames_are_retimed():
    """25 -> 30 fps conversion repeats every 6th frame; real capture times must stay evenly spread."""
    from traffic_conflict.trajectory.motion import _retime, frame_times
    n = 61
    diffs = [0.0 if (i + 1) % 6 == 0 else 8.0 for i in range(n - 1)]
    t = frame_times(diffs, 30.0, n)
    assert t is not None and abs(t[-1] - (n - 1) / 30.0) < 1e-9
    # an object moving 1 px per REAL frame: on the repeat the measured position stalls
    pos, p = [], 0.0
    for i in range(n):
        if i and diffs[i - 1] > 0:
            p += 1.0
        pos.append(p)
    v = np.diff(_retime(np.arange(n), np.array(pos), t, 30.0))
    assert v[5:-5].std() < 0.05                 # was 0 / 1 / 1 / 1 / 1 / 0 ... before retiming
    assert frame_times([8.0] * 60, 30.0, 61) is None     # a normal clip is left alone


def test_metric_scale_from_vehicle_width():
    """A road perspective that is 3x too large is corrected from the 1.8 m width of the cars."""
    from traffic_conflict.trajectory.calibration import pixels_to_metres
    from traffic_conflict.trajectory.motion import estimate_metric_scale
    Hm = default_homography(W, H_PX)
    rows = []
    for tid, (y2, xc) in enumerate([(260, 320), (300, 200), (330, 450)], start=1):
        span = np.hypot(*(pixels_to_metres(Hm, [[0, y2]])[0] - pixels_to_metres(Hm, [[100, y2]])[0]))
        bw = 100 * 1.8 * 3 / span                 # pixel width of a 1.8 m car if the true scale is 1/3
        for f in range(4):
            rows.append({"track_id": tid, "frame": f, "cls": "car", "x1": xc - bw / 2, "x2": xc + bw / 2,
                         "y1": y2 - 0.6 * bw, "y2": y2})
    s = estimate_metric_scale(pd.DataFrame(rows), Hm, W, H_PX)
    assert abs(s - 1 / 3) < 0.03


def test_filter_ego_tracks_drops_motorcycle_bottom_fairing():
    import pandas as pd

    from traffic_conflict.trajectory.motion import filter_ego_tracks

    w, h = 768, 432
    rows = []
    # Fixed motorcycle fairing glued to bottom border (< 0.30 W, zero vertical motion across 10 frames)
    for f in range(10):
        rows.append({
            "scene_id": "s", "frame": f, "track_id": 18, "cls": "motorcycle", "conf": 0.31,
            "x1": 330.0, "y1": 345.0, "x2": 520.0, "y2": float(h - 1),
        })
        # Genuine moving car cutting across ahead (large y2 variation, kept)
        rows.append({
            "scene_id": "s", "frame": f, "track_id": 40, "cls": "car", "conf": 0.55,
            "x1": 300.0 + f * 4.0, "y1": 180.0 + f * 8.0, "x2": 400.0 + f * 4.0, "y2": 240.0 + f * 8.0,
        })
    clean, ego = filter_ego_tracks(pd.DataFrame(rows), w, h)
    assert 18 in ego
    assert 40 not in ego
    assert set(clean["track_id"].unique()) == {40}


def test_metric_scale_rejects_oblique_three_quarter_cars():
    """3/4 oblique cars whose horizontal box span mixes width + length must not shrink metric scale."""
    from traffic_conflict.trajectory.calibration import pixels_to_metres
    from traffic_conflict.trajectory.motion import estimate_metric_scale

    Hm = default_homography(W, H_PX)
    rows = []
    # Track 1: frontal/rear car (bh/bw = 0.90) moving vertically at true scale = 1.0
    for f in range(6):
        y2 = 250.0 + f * 6.0
        span = np.hypot(*(pixels_to_metres(Hm, [[0, y2]])[0] - pixels_to_metres(Hm, [[100, y2]])[0]))
        bw = 100.0 * 1.8 / span
        rows.append({
            "track_id": 1, "frame": f, "cls": "car",
            "x1": 320.0 - bw / 2, "x2": 320.0 + bw / 2, "y1": y2 - 0.90 * bw, "y2": y2,
        })
    # Track 2 & 3: oblique 3/4 cars (bh/bw = 0.55) moving diagonally with 2.2x wider boxes
    for tid, xc0 in [(2, 180.0), (3, 460.0)]:
        for f in range(10):
            y2 = 280.0 + f * 2.0
            xc = xc0 + f * 8.0
            span = np.hypot(*(pixels_to_metres(Hm, [[0, y2]])[0] - pixels_to_metres(Hm, [[100, y2]])[0]))
            bw = 2.2 * 100.0 * 1.8 / span
            rows.append({
                "track_id": tid, "frame": f, "cls": "car",
                "x1": xc - bw / 2, "x2": xc + bw / 2, "y1": y2 - 0.55 * bw, "y2": y2,
            })

    s = estimate_metric_scale(pd.DataFrame(rows), Hm, W, H_PX)
    assert s is not None and abs(s - 1.0) < 0.08

    # Purely oblique sideways-moving cars alone should return None instead of shrinking scale ~2x
    oblique_only = pd.DataFrame([r for r in rows if r["track_id"] in (2, 3)])
    assert estimate_metric_scale(oblique_only, Hm, W, H_PX) is None


def test_pitch_dive_surge_rejection_and_borderline_fail_frac():
    from traffic_conflict.trajectory.motion import _chain_poses, _reject_outlier_motions

    fps = 30.0
    # Steady 10 m/s forward odometry (ty = -1.0 m per 3 frames = 0.1s) with one braking pitch-dive spike
    samples = []
    for i in range(15):
        f0, f1 = i * 3, (i + 1) * 3
        ty = 2.5 if i == 7 else -1.0   # sudden opposite pitch-dive vertical acceleration surge
        samples.append((f0, f1, (0.0, np.array([0.0, ty]))))

    cleaned = _reject_outlier_motions(samples, fps)
    assert cleaned[7][2] is None
    assert sum(e is not None for *_, e in cleaned) == 14

    poses, fail_frac = _chain_poses(samples, fps, 48)
    assert fail_frac == 0.0
    sp = np.hypot(poses["tx"].diff(), poses["ty"].diff()) * fps
    assert abs(float(sp.median()) - 10.0) < 1.0

    # Borderline optical flow failure (~27% missing) with erratic high-speed noise must NOT fabricate high ego speed
    noisy_samples = [
        (0, 3, None), (3, 6, None), (6, 9, None),
        (9, 12, (0.0, np.array([0.0, -3.5]))),
        (12, 15, (0.0, np.array([0.0, -0.2]))),
        (15, 18, (0.0, np.array([0.0, -3.6]))),
        (18, 21, (0.0, np.array([0.0, -0.3]))),
        (21, 24, (0.0, np.array([0.0, -3.4]))),
        (24, 27, (0.0, np.array([0.0, -0.2]))),
        (27, 30, (0.0, np.array([0.0, -3.5]))),
        (30, 33, (0.0, np.array([0.0, -3.6]))),
    ]
    fake_scan = {"step": 3, "samples": noisy_samples, "imi": {}, "n_frames": 34,
                 "t_eff": None, "vfr": False, "repeated_frames": False, "fps_eff": 30.0}
    tr = pd.DataFrame([
        {"scene_id": "s", "frame": f, "track_id": 2, "cls": "car", "conf": 0.9,
         "x1": 280.0, "y1": 200.0, "x2": 340.0, "y2": 260.0}
        for f in range(34)
    ])
    info_noisy = {}
    from unittest.mock import patch
    with patch("pathlib.Path.exists", return_value=True), \
         patch("traffic_conflict.trajectory.motion.scan_video_motion", return_value=fake_scan):
        tracks_to_trajectories(tr, default_homography(W, H_PX), 30.0,
                               video_path="dummy.mp4", frame_dims=(W, H_PX), info=info_noisy)
    assert info_noisy["ego_speed_known"] is False
    assert info_noisy["ego_speed_kmh"] is None


def test_ego_anchor_and_ego_speed_known_flags(tmp_path):
    path = tmp_path / "ego_known.mp4"
    tracks = _render(path, include_hood=True)
    info_vo = {}
    traj = tracks_to_trajectories(
        tracks, default_homography(W, H_PX), FPS, video_path=str(path),
        frame_dims=(W, H_PX), info=info_vo, ego_anchor_frac=(0.5, 0.92),
    )
    assert info_vo["ego_speed_known"] is True
    ego_rows = traj[traj["track_id"] == EGO_TRACK_ID]
    assert np.allclose(ego_rows["v"].median(), 0.92 * H_PX, atol=1.0)

    # Blank video with hood box -> odometry fails, falls back to camera-relative with ego_speed_known=False
    blank_vid = tmp_path / "blank_hood.mp4"
    vw = cv2.VideoWriter(str(blank_vid), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H_PX))
    for _ in range(int(FPS * 2)):
        vw.write(np.zeros((H_PX, W, 3), dtype=np.uint8))
    vw.release()
    hood_and_car = pd.DataFrame([
        {"scene_id": "b", "frame": f, "track_id": 9, "cls": "car", "conf": 0.8,
         "x1": 0.0, "y1": 0.9 * H_PX, "x2": float(W), "y2": float(H_PX)}
        for f in range(int(FPS * 2))
    ] + [
        {"scene_id": "b", "frame": f, "track_id": 2, "cls": "car", "conf": 0.9,
         "x1": 280.0, "y1": 200.0, "x2": 340.0, "y2": 260.0}
        for f in range(int(FPS * 2))
    ])
    info_rel = {}
    tracks_to_trajectories(hood_and_car, default_homography(W, H_PX), FPS,
                           video_path=str(blank_vid), frame_dims=(W, H_PX), info=info_rel)
    assert info_rel["camera"] == "moving"
    assert info_rel["ego_speed_known"] is False
    assert info_rel["ego_speed_kmh"] is None


def test_vfr_timestamps_retimed_to_10hz_contract(tmp_path):
    """Variable frame-rate POS_MSEC timestamps are detected and retimed cleanly to 10 Hz."""
    from unittest.mock import patch

    from traffic_conflict.trajectory.motion import frame_times
    from traffic_conflict.utils.io import validate_trajectories

    n = 61
    # Constant 30 fps with tiny 1ms jitter must return None
    const_ms = np.arange(n) * (1000.0 / 30.0)
    assert frame_times([8.0] * (n - 1), 30.0, n, pos_msec=const_ms) is None

    # Monotonic VFR: first 30 frames at 30 fps (0..1.0 s), next 30 frames at 15 fps (1.0..3.0 s)
    vfr_ms = np.r_[np.linspace(0.0, 1000.0, 31)[:-1], np.linspace(1000.0, 3000.0, 31)]
    t_vfr = frame_times([8.0] * (n - 1), 30.0, n, pos_msec=vfr_ms)
    assert t_vfr is not None
    assert abs(t_vfr[-1] - 3.0) < 1e-6

    # End-to-end VFR clip where a car moves at constant 10 m/s in real time
    vid = tmp_path / "vfr.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H_PX))
    g2p = np.linalg.inv(default_homography(W, H_PX))
    rows = []
    for f in range(n):
        vw.write(np.full((H_PX, W, 3), 80, dtype=np.uint8))
        t_real = vfr_ms[f] / 1000.0
        wx, wy = 12.5, 5.0 + 10.0 * t_real
        pix = cv2.perspectiveTransform(np.float32([[[wx - 0.9, wy], [wx + 0.9, wy]]]), g2p).reshape(-1, 2)
        rows.append({
            "scene_id": "vfr", "frame": f, "track_id": 5, "cls": "car", "conf": 0.9,
            "x1": float(pix[0, 0]), "y1": float(pix[0, 1]) - 30.0,
            "x2": float(pix[1, 0]), "y2": float(pix[1, 1]),
        })
    vw.release()

    real_cap = cv2.VideoCapture
    class _VFRCap:
        def __init__(self, p):
            self._cap = real_cap(p)
            self._idx = -1
        def isOpened(self):
            return self._cap.isOpened()
        def grab(self):
            ok = self._cap.grab()
            if ok:
                self._idx += 1
            return ok
        def retrieve(self):
            return self._cap.retrieve()
        def get(self, prop):
            if prop == cv2.CAP_PROP_POS_MSEC and 0 <= self._idx < len(vfr_ms):
                return float(vfr_ms[self._idx])
            return self._cap.get(prop)
        def release(self):
            self._cap.release()

    info = {}
    with patch("cv2.VideoCapture", side_effect=lambda p: _VFRCap(p)):
        traj = validate_trajectories(
            tracks_to_trajectories(pd.DataFrame(rows), default_homography(W, H_PX), 30.0,
                                   video_path=str(vid), frame_dims=(W, H_PX), info=info)
        )
    assert info.get("vfr") is True
    assert abs(_median_speed(traj, 5) - 10.0) < 1.0

