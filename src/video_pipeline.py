"""Local GPU Broadcast Video -> Standardized 120x80 Tracking Pipeline & Persistent Clips Library.

Runs YOLOv8 + ByteTrack locally (NVIDIA CUDA GPU when available, CPU fallback),
separates the two teams automatically by jersey Lab color KMeans with temporal
track voting, stabilizes camera pan via ORB homography, projects coordinates onto
the standardized 120x80 pitch, encodes a browser-ready H.264 Faststart MP4 via
FFmpeg (`imageio-ffmpeg`), and saves clips persistently under `sample-data/clips/`.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Callable
import urllib.error
import urllib.request

import numpy as np
from sklearn.cluster import KMeans

from src.video_tracking import ensure_mp4_faststart, load_video_tracking_json

ROOT = Path(__file__).resolve().parent.parent
CLIPS_DIR = ROOT / "sample-data" / "clips"
DEFAULT_MODEL_PATH = ROOT / "models" / "yolov8m.pt"
KEYPOINT_MODEL_PATH = ROOT / "models" / "soccana_pitch_keypoints.pt"
KEYPOINT_MODEL_URL = "https://huggingface.co/Adit-jain/Soccana_Keypoint/resolve/main/Model/weights/best.pt"
BALL_MODEL_PATH = ROOT / "models" / "soccana_det.pt"
BALL_MODEL_URL = "https://huggingface.co/Adit-jain/soccana/resolve/main/Model/weights/best.pt"

# Official 29 SoccerNet/Soccana pitch keypoint indices mapped to StatsBomb 120x80 coordinates
SOCCANA_29_PITCH_COORDS: dict[int, tuple[float, float]] = {
    0: (0.0, 0.0),  # sideline_top_left
    1: (0.0, 18.0),  # big_rect_left_top_pt1 (goal line)
    2: (18.0, 18.0),  # big_rect_left_top_pt2 (inner corner)
    3: (0.0, 62.0),  # big_rect_left_bottom_pt1
    4: (18.0, 62.0),  # big_rect_left_bottom_pt2
    5: (0.0, 30.0),  # small_rect_left_top_pt1
    6: (6.0, 30.0),  # small_rect_left_top_pt2
    7: (0.0, 50.0),  # small_rect_left_bottom_pt1
    8: (6.0, 50.0),  # small_rect_left_bottom_pt2
    9: (0.0, 80.0),  # sideline_bottom_left
    10: (22.0, 40.0),  # left_semicircle_right (penalty arc apex)
    11: (60.0, 0.0),  # center_line_top
    12: (60.0, 80.0),  # center_line_bottom
    13: (60.0, 30.0),  # center_circle_top
    14: (60.0, 50.0),  # center_circle_bottom
    15: (60.0, 40.0),  # field_center
    16: (120.0, 0.0),  # sideline_top_right
    17: (120.0, 18.0),  # big_rect_right_top_pt1 (goal line)
    18: (102.0, 18.0),  # big_rect_right_top_pt2 (inner corner)
    19: (120.0, 62.0),  # big_rect_right_bottom_pt1
    20: (102.0, 62.0),  # big_rect_right_bottom_pt2
    21: (120.0, 30.0),  # small_rect_right_top_pt1
    22: (114.0, 30.0),  # small_rect_right_top_pt2
    23: (120.0, 50.0),  # small_rect_right_bottom_pt1
    24: (114.0, 50.0),  # small_rect_right_bottom_pt2
    25: (120.0, 80.0),  # sideline_bottom_right
    26: (98.0, 40.0),  # right_semicircle_left (penalty arc apex)
    27: (50.0, 40.0),  # center_circle_left
    28: (70.0, 40.0),  # center_circle_right
}

# Reference Lab colors (OpenCV 8-bit Lab scale: L in [0..255], a,b centered at 128)
JERSEY_COLOR_HINTS_LAB: dict[str, tuple[float, float, float]] = {
    "Rouge / Grenat": (115.0, 185.0, 160.0),
    "Blanc / Clair": (225.0, 128.0, 128.0),
    "Bleu / Ciel": (115.0, 120.0, 75.0),
    "Vert": (125.0, 82.0, 155.0),
    "Jaune / Or": (205.0, 122.0, 195.0),
    "Noir / Foncé": (42.0, 128.0, 128.0),
}


def slugify_clip_name(name: str) -> str:
    """Create a filesystem-safe lowercase slug for a saved video clip."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", (name or "clip").strip().lower()).strip("_")
    return cleaned[:48] or "clip"


def get_pipeline_status() -> dict[str, Any]:
    """Inspect local availability of PyTorch CUDA, Ultralytics YOLO, OpenCV, and FFmpeg."""
    status: dict[str, Any] = {
        "available": False,
        "device": "cpu",
        "cuda_available": False,
        "gpu_name": None,
        "vram_gb": None,
        "ffmpeg_ok": False,
        "missing": [],
    }
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            status["cuda_available"] = True
            status["device"] = "cuda"
            status["gpu_name"] = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            status["vram_gb"] = round(float(props.total_memory) / (1024.0**3), 1)
    except Exception:
        status["missing"].append("torch")

    for pkg in ("ultralytics", "cv2"):
        try:
            __import__(pkg)
        except Exception:
            status["missing"].append(pkg)

    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        status["ffmpeg_ok"] = bool(exe and Path(exe).is_file())
    except Exception:
        status["missing"].append("imageio-ffmpeg")

    status["available"] = len(status["missing"]) == 0
    return status


def list_saved_clips(root: Path = ROOT) -> list[dict[str, Any]]:
    """Return all available saved video clips (custom clips newest-first + built-in sample)."""
    clips: list[dict[str, Any]] = []
    clips_dir = root / "sample-data" / "clips"
    if clips_dir.is_dir():
        subdirs = sorted(
            (d for d in clips_dir.iterdir() if d.is_dir()),
            key=lambda d: d.stat().st_mtime,
            reverse=True,
        )
        for d in subdirs:
            jpath = d / "tracking.json"
            vpath = d / "tracked.mp4"
            if not jpath.is_file():
                continue
            try:
                raw = json.loads(jpath.read_text(encoding="utf-8"))
                meta = raw.get("metadata") or {}
            except Exception:
                continue
            title = str(meta.get("match_title") or d.name)
            att = str(meta.get("attacking_team") or "Équipe A")
            dfn = str(meta.get("defending_team") or "Équipe B")
            shooter = str(meta.get("shooter_name") or "")
            h_mode = str(meta.get("homography_mode") or "")
            is_calibrated = "29-Keypoint" in h_mode
            clips.append(
                {
                    "id": f"custom::{d.name}",
                    "slug": d.name,
                    "label": f"🎬 {title}" if is_calibrated else f"⚠️ {title} (ancien calibrage)",
                    "match_title": title,
                    "attacking_team": att,
                    "defending_team": dfn,
                    "shooter_name": shooter,
                    "json_path": jpath,
                    "video_path": vpath if vpath.is_file() else None,
                    "is_builtin": False,
                    "is_calibrated": is_calibrated,
                }
            )

    builtin_json = root / "sample-data" / "wydad_tracking.json"
    builtin_vid = root / "sample-data" / "wydad_tracked.mp4"
    if not builtin_vid.is_file():
        alt_vid = root / "sample-data" / "wydad_goal.mp4"
        builtin_vid = alt_vid if alt_vid.is_file() else builtin_vid

    if builtin_json.is_file():
        try:
            raw = json.loads(builtin_json.read_text(encoding="utf-8"))
            meta = raw.get("metadata") or {}
            title = str(meta.get("match_title") or "Wydad AC vs AS FAR (Exemple)")
            clips.append(
                {
                    "id": "builtin::wydad_sample",
                    "slug": "wydad_sample",
                    "label": f"⭐ {title}",
                    "match_title": title,
                    "attacking_team": str(meta.get("attacking_team") or "Wydad AC"),
                    "defending_team": str(meta.get("defending_team") or "AS FAR"),
                    "shooter_name": str(meta.get("shooter_name") or "Hakim Ziyech"),
                    "json_path": builtin_json,
                    "video_path": builtin_vid if builtin_vid.is_file() else None,
                    "is_builtin": True,
                    "is_calibrated": True,
                }
            )
        except (OSError, ValueError, TypeError):
            pass

    # Prefer calibrated clips first (newest custom calibrated -> built-in -> legacy uncalibrated)
    clips.sort(key=lambda c: (0 if (c["is_calibrated"] and not c["is_builtin"]) else (1 if c["is_builtin"] else 2)))
    return clips


def delete_saved_clip(slug: str, root: Path = ROOT) -> bool:
    """Safely delete a custom saved clip folder under `sample-data/clips/<slug>`."""
    if not slug or "/" in slug or "\\" in slug or ".." in slug:
        return False
    clips_dir = (root / "sample-data" / "clips").resolve()
    target = (clips_dir / slug).resolve()
    if target.parent != clips_dir or not target.is_dir():
        return False
    shutil.rmtree(target)
    return True


def save_clip_to_library(
    tracking_payload: dict[str, Any],
    video_bytes: bytes | None,
    clip_name: str,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Persist tracking JSON and H.264 faststart video under `sample-data/clips/<slug>/`."""
    clips_dir = root / "sample-data" / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = f"{slugify_clip_name(clip_name)}_{stamp}"
    target_dir = clips_dir / slug
    target_dir.mkdir(parents=True, exist_ok=True)

    json_path = target_dir / "tracking.json"
    json_path.write_text(json.dumps(tracking_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    video_path: Path | None = None
    if video_bytes:
        video_path = target_dir / "tracked.mp4"
        video_path.write_bytes(ensure_mp4_faststart(video_bytes))

    return {
        "id": f"custom::{slug}",
        "slug": slug,
        "json_path": json_path,
        "video_path": video_path,
    }


def swap_tracking_teams(tracking_payload: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of tracking_payload with outfield attacking/defending team labels swapped.

    Goalkeepers (`is_gk=True`) remain assigned to `defending_team`, and `default_shooter_track_id`
    is recomputed on the new attacking team at `shot_frame_idx`.
    """
    meta = dict(tracking_payload.get("metadata") or {})
    att = str(meta.get("attacking_team", "Équipe A"))
    dfn = str(meta.get("defending_team", "Équipe B"))
    swapped_frames = []
    for f in tracking_payload.get("frames") or []:
        new_players = []
        for p in f.get("players") or []:
            np_p = dict(p)
            if np_p.get("is_gk"):
                # Keep goalkeeper anchored to the defending team
                np_p["team"] = dfn
            elif np_p.get("team") == att:
                np_p["team"] = dfn
            elif np_p.get("team") == dfn:
                np_p["team"] = att
            new_players.append(np_p)
        swapped_frames.append({**f, "players": new_players})

    # Recompute default_shooter_track_id on the new attacking team at shot_frame_idx
    if swapped_frames:
        shot_idx = min(max(0, int(meta.get("shot_frame_idx", len(swapped_frames) - 1))), len(swapped_frames) - 1)
        shot_att = [
            p for p in swapped_frames[shot_idx].get("players") or [] if p.get("team") == att and not p.get("is_gk")
        ]
        if shot_att:
            best_sh = min(shot_att, key=lambda p: math.hypot(float(p["x"]) - 104.0, float(p["y"]) - 40.0))
            meta["default_shooter_track_id"] = int(best_sh["track_id"])
        else:
            meta["default_shooter_track_id"] = None

    return {"metadata": meta, "frames": swapped_frames}


def assign_teams_from_track_colors(
    track_lab_medians: dict[int, np.ndarray],
    track_x_medians: dict[int, float],
    track_y_medians: dict[int, float],
    attacking_team: str,
    defending_team: str,
    attacking_color_hint: str = "Auto",
) -> tuple[dict[int, str], set[int], set[int]]:
    """Cluster on-pitch tracks into two teams by Lab jersey color, detecting GK and Referee outliers."""
    if not track_lab_medians:
        return {}, set(), set()

    all_ids = list(track_lab_medians.keys())
    # Weight chromaticity (a*, b*) stronger than luminance (L*) so shadows don't confuse jersey hues
    weights = np.array([0.85, 1.45, 1.45], dtype=float)

    if len(all_ids) == 1:
        return {all_ids[0]: attacking_team}, set(), set()

    # Preliminary 2-cluster fit on all tracks to identify color outliers (GK & Referee)
    X_all = np.vstack([track_lab_medians[tid] * weights for tid in all_ids])
    km_init = KMeans(n_clusters=2, n_init=10, random_state=42)
    init_labels = km_init.fit_predict(X_all)
    init_centers = km_init.cluster_centers_
    init_dists = {
        tid: float(np.linalg.norm(track_lab_medians[tid] * weights - init_centers[int(lb)]))
        for tid, lb in zip(all_ids, init_labels)
    }

    # 1. Detect defending GK(s): distinct-jersey track(s) inside defending goal zone (x >= 102, y in [20..60]).
    # Supporting multiple track IDs prevents a ByteTrack ID switch on the GK from misclassifying
    # the GK's second track ID as a Referee outlier!
    gk_ids: set[int] = set()
    goal_candidates = [
        tid
        for tid in all_ids
        if (
            (
                track_x_medians.get(tid, 0.0) >= 102.0
                and 20.0 <= track_y_medians.get(tid, 40.0) <= 60.0
                and init_dists[tid] >= 25.0
            )
            or (
                track_x_medians.get(tid, 0.0) >= 108.0
                and 25.0 <= track_y_medians.get(tid, 40.0) <= 55.0
                and init_dists[tid] >= 18.0
            )
        )
    ]
    if goal_candidates:
        best_gk = max(
            goal_candidates,
            key=lambda tid: init_dists[tid] + 2.5 * (track_x_medians.get(tid, 0.0) - 100.0),
        )
        gk_ids.add(best_gk)
        best_gk_lab = track_lab_medians[best_gk]
        # Also include any sibling track ID of the same GK (similar jersey color inside goal zone)
        for tid in goal_candidates:
            if tid != best_gk and float(np.linalg.norm((track_lab_medians[tid] - best_gk_lab) * weights)) <= 32.0:
                gk_ids.add(tid)

    # 2. Refit clean 2-cluster KMeans on outfield tracks (excluding GK)
    outfield_ids = [tid for tid in all_ids if tid not in gk_ids]
    team_map: dict[int, str] = {gid: defending_team for gid in gk_ids}
    ref_ids: set[int] = set()

    if len(outfield_ids) == 0:
        return team_map, gk_ids, ref_ids
    if len(outfield_ids) == 1:
        team_map[outfield_ids[0]] = attacking_team
        return team_map, gk_ids, ref_ids

    X_out = np.vstack([track_lab_medians[tid] * weights for tid in outfield_ids])
    km = KMeans(n_clusters=2, n_init=12, random_state=42)
    labels = km.fit_predict(X_out)
    centers = km.cluster_centers_

    # 3. Detect Referee outlier(s): distinct jersey far from BOTH team centroids (e.g. cyan ref vs red/black teams)
    if len(outfield_ids) >= 6:
        dists_to_nearest = np.array(
            [
                min(
                    float(np.linalg.norm(track_lab_medians[tid] * weights - centers[0])),
                    float(np.linalg.norm(track_lab_medians[tid] * weights - centers[1])),
                )
                for tid in outfield_ids
            ]
        )
        med_d = float(np.median(dists_to_nearest))
        ref_thresh = max(34.0, 2.15 * med_d)
        outlier_pairs = sorted(
            [
                (float(d), tid)
                for d, tid in zip(dists_to_nearest, outfield_ids)
                if d > ref_thresh
                and not (track_x_medians.get(tid, 0.0) >= 106.0 and 24.0 <= track_y_medians.get(tid, 40.0) <= 56.0)
            ],
            reverse=True,
        )
        # Keep at most 3 referee/linesman tracks so main ref + assistant refs are excluded cleanly
        for _, tid in outlier_pairs[:3]:
            ref_ids.add(tid)

        if ref_ids:
            outfield_ids = [tid for tid in outfield_ids if tid not in ref_ids]
            if len(outfield_ids) >= 2:
                X_out = np.vstack([track_lab_medians[tid] * weights for tid in outfield_ids])
                km = KMeans(n_clusters=2, n_init=12, random_state=42)
                labels = km.fit_predict(X_out)
                centers = km.cluster_centers_

    # Unweight centers back to standard Lab space for color hint matching
    centers_lab = centers / weights

    # Decide which KMeans cluster (0 or 1) corresponds to attacking_team
    if attacking_color_hint in JERSEY_COLOR_HINTS_LAB:
        ref_lab = np.asarray(JERSEY_COLOR_HINTS_LAB[attacking_color_hint], dtype=float)
        d0 = float(np.linalg.norm((centers_lab[0] - ref_lab) * weights))
        d1 = float(np.linalg.norm((centers_lab[1] - ref_lab) * weights))
        att_cluster = 0 if d0 <= d1 else 1
    else:
        mean_x_0 = float(np.mean([track_x_medians[tid] for tid, lb in zip(outfield_ids, labels) if lb == 0]))
        mean_x_1 = float(np.mean([track_x_medians[tid] for tid, lb in zip(outfield_ids, labels) if lb == 1]))
        att_cluster = 0 if mean_x_0 <= mean_x_1 else 1

    for tid, lb in zip(outfield_ids, labels):
        team_map[tid] = attacking_team if int(lb) == att_cluster else defending_team

    return team_map, gk_ids, ref_ids


def _build_pitch_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Compute a binary mask of the green football pitch (largest grass region convex hull)."""
    import cv2  # type: ignore

    h, w = frame_bgr.shape[:2]
    scale = 4
    small = cv2.resize(frame_bgr, (max(1, w // scale), max(1, h // scale)), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    grass = ((hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] >= 36) & (hsv[:, :, 2] >= 36)).astype(
        np.uint8
    ) * 255

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, k_close)
    grass = cv2.morphologyEx(grass, cv2.MORPH_OPEN, k_open)

    num_labels, labels_img, stats, _ = cv2.connectedComponentsWithStats(grass, connectivity=8)
    mask_small = np.zeros_like(grass)
    if num_labels > 1:
        largest_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        comp = (labels_img == largest_lbl).astype(np.uint8) * 255
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            hull = cv2.convexHull(max(contours, key=cv2.contourArea))
            cv2.drawContours(mask_small, [hull], -1, 255, thickness=-1)
    else:
        mask_small[:, :] = 255

    return cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)


def _is_on_pitch(frame_bgr: np.ndarray, pitch_mask: np.ndarray, xyxy: np.ndarray) -> bool:
    """Reject off-pitch detections (security guards, stewards, photographers, stands) via grass check."""
    import cv2  # type: ignore

    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    foot_u = int(np.clip(round(0.5 * (x1 + x2)), 0, w_img - 1))
    foot_v = int(np.clip(y2, 0, h_img - 1))

    # 1. Must be inside the green pitch convex hull (rejects stands / blue running track behind ad-boards)
    if pitch_mask[foot_v, foot_u] == 0:
        return False

    # 2. Local turf verification right around the boots (handles goal-line & touchline players too)
    pad_x = max(14, int(0.45 * (x2 - x1)))
    py1 = max(0, foot_v - 10)
    py2 = min(h_img, foot_v + 16)
    px1 = max(0, foot_u - pad_x)
    px2 = min(w_img, foot_u + pad_x)
    patch = frame_bgr[py1:py2, px1:px2]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    grass_ratio = float(
        np.mean((hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 35))
    )
    return grass_ratio >= 0.16


def _default_broadcast_homography(width: int, height: int, attack_direction: str = "right") -> np.ndarray:
    """Build a robust broadcast perspective homography mapping TV pixels -> 120x80 StatsBomb coords."""
    import cv2  # type: ignore

    # Standard wide-broadcast attacking final-third trapezoid (works smoothly across TV cameras)
    src_fracs = np.array(
        [
            [0.08, 0.28],  # upper-left pitch visible
            [0.92, 0.28],  # upper-right pitch visible
            [0.98, 0.92],  # lower-right pitch visible
            [0.02, 0.92],  # lower-left pitch visible
        ],
        dtype=np.float32,
    )
    if attack_direction == "left":
        dst_pitch = np.array(
            [
                [120.0, 74.0],
                [52.0, 74.0],
                [58.0, 6.0],
                [118.0, 6.0],
            ],
            dtype=np.float32,
        )
    else:
        dst_pitch = np.array(
            [
                [52.0, 6.0],
                [120.0, 6.0],
                [118.0, 74.0],
                [58.0, 74.0],
            ],
            dtype=np.float32,
        )
    src_px = np.column_stack([src_fracs[:, 0] * width, src_fracs[:, 1] * height]).astype(np.float32)
    H_mat, _ = cv2.findHomography(src_px, dst_pitch, cv2.RANSAC, 5.0)
    return H_mat


def _project_pixel(H_mat: np.ndarray, u: float, v: float, strict_pitch: bool = False) -> tuple[float, float] | None:
    vec = H_mat @ np.array([u, v, 1.0], dtype=float)
    if abs(vec[2]) < 1e-8:
        return None
    px, py = vec[0] / vec[2], vec[1] / vec[2]
    margin = 1.5 if strict_pitch else 12.0
    if -margin <= px <= 120.0 + margin and -margin <= py <= 80.0 + margin:
        return float(np.clip(px, 0.0, 120.0)), float(np.clip(py, 0.0, 80.0))
    return None


def is_valid_broadcast_homography(
    H_mat: np.ndarray | None,
    width: int,
    height: int,
) -> bool:
    """Validate that a pixel->120x80 Homography is non-degenerate and orientation-preserving."""
    if H_mat is None or H_mat.shape != (3, 3) or not np.isfinite(H_mat).all():
        return False
    if abs(float(np.linalg.det(H_mat))) < 1e-12:
        return False

    probes = np.array(
        [
            [0.20 * width, 0.55 * height, 1.0],  # left
            [0.80 * width, 0.55 * height, 1.0],  # right
            [0.50 * width, 0.30 * height, 1.0],  # top
            [0.50 * width, 0.80 * height, 1.0],  # bottom
            [0.50 * width, 0.55 * height, 1.0],  # center
        ],
        dtype=float,
    )
    proj_h = (H_mat @ probes.T).T
    # All probes must stay on the same side of the projective horizon (no singularity inside frame)
    if np.any(np.abs(proj_h[:, 2]) < 1e-6):
        return False
    signs = np.sign(proj_h[:, 2])
    if not (np.all(signs > 0) or np.all(signs < 0)):
        return False

    pts = proj_h[:, :2] / proj_h[:, 2:3]
    dx = float(pts[1, 0] - pts[0, 0])
    dy = float(pts[3, 1] - pts[2, 1])
    cx, cy = float(pts[4, 0]), float(pts[4, 1])

    # Broadcast cameras map left->right (+x) and top->bottom (+y) without collapsing or exploding
    if not (14.5 <= dx <= 95.0):
        return False
    if not (17.0 <= dy <= 85.0):
        return False
    aspect = dx / max(dy, 1e-6)
    if not (0.25 <= aspect <= 3.0):
        return False
    if not (-12.0 <= cx <= 132.0 and -5.0 <= cy <= 85.0):
        return False
    return True


def _homography_screen_center(H_mat: np.ndarray, width: int, height: int) -> tuple[float, float] | None:
    vec = H_mat @ np.array([0.5 * width, 0.55 * height, 1.0], dtype=float)
    if abs(vec[2]) < 1e-8:
        return None
    return float(vec[0] / vec[2]), float(vec[1] / vec[2])


def _blend_homographies(
    H_a: np.ndarray,
    H_b: np.ndarray,
    alpha: float,
    width: int,
    height: int,
) -> np.ndarray | None:
    """Geometrically blend two pixel->pitch Homographies via a 4-point screen grid."""
    import cv2  # type: ignore

    grid = np.array(
        [
            [0.20 * width, 0.35 * height],
            [0.80 * width, 0.35 * height],
            [0.80 * width, 0.78 * height],
            [0.20 * width, 0.78 * height],
        ],
        dtype=np.float32,
    )
    pa = cv2.perspectiveTransform(grid.reshape(-1, 1, 2), H_a.astype(np.float64)).reshape(4, 2)
    pb = cv2.perspectiveTransform(grid.reshape(-1, 1, 2), H_b.astype(np.float64)).reshape(4, 2)
    blended = ((1.0 - alpha) * pa + alpha * pb).astype(np.float32)
    H_out = cv2.getPerspectiveTransform(grid, blended)
    return H_out if is_valid_broadcast_homography(H_out, width, height) else None


def _estimate_camera_homography_step(
    gray_src: np.ndarray,
    gray_dst: np.ndarray,
    full_w: int,
    full_h: int,
) -> np.ndarray:
    """Estimate full-resolution 3x3 camera-motion Homography mapping pixels in `src` -> `dst`."""
    import cv2  # type: ignore

    sh, sw = gray_src.shape[:2]
    # Focus on pitch + ad-boards band (ignore top 14% scoreboard/crowd and bottom 5% watermark)
    mask = np.zeros((sh, sw), dtype=np.uint8)
    mask[int(0.14 * sh) : int(0.95 * sh), int(0.03 * sw) : int(0.97 * sw)] = 255

    pts_src = cv2.goodFeaturesToTrack(
        gray_src,
        maxCorners=220,
        qualityLevel=0.01,
        minDistance=14,
        mask=mask,
        blockSize=7,
    )
    if pts_src is None or len(pts_src) < 12:
        return np.eye(3, dtype=np.float64)

    pts_dst, status, _ = cv2.calcOpticalFlowPyrLK(
        gray_src,
        gray_dst,
        pts_src,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    if pts_dst is None or status is None:
        return np.eye(3, dtype=np.float64)

    ok = status.ravel() == 1
    p1 = pts_src[ok].reshape(-1, 2)
    p2 = pts_dst[ok].reshape(-1, 2)
    if len(p1) < 10:
        return np.eye(3, dtype=np.float64)

    # Reject absurdly large single-frame jumps (> 18% of width)
    disp = np.linalg.norm(p2 - p1, axis=1)
    sane = disp <= 0.18 * sw
    p1, p2 = p1[sane], p2[sane]
    if len(p1) < 8:
        return np.eye(3, dtype=np.float64)

    # Broadcast cameras pan on a fixed tripod (pure translation + tiny zoom/rotation).
    # Using 4-DOF similarity (`estimateAffinePartial2D`) with tightly clamped scale prevents
    # the projective scale explosion that 8-DOF `findHomography` suffers across 100-frame midfield pans.
    M_small: np.ndarray | None = None
    aff, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=2.5)
    if aff is not None and inl is not None and int(inl.sum()) >= 6 and np.isfinite(aff).all():
        scale = math.hypot(float(aff[0, 0]), float(aff[0, 1]))
        if 0.985 <= scale <= 1.015:
            M_small = np.vstack([aff.astype(np.float64), [0.0, 0.0, 1.0]])
        else:
            # Pure median translation fallback when zoom estimate is noisy
            tx = float(np.median(p2[:, 0] - p1[:, 0]))
            ty = float(np.median(p2[:, 1] - p1[:, 1]))
            M_small = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float64)

    if M_small is None:
        return np.eye(3, dtype=np.float64)

    sx = sw / float(full_w)
    sy = sh / float(full_h)
    S = np.diag([sx, sy, 1.0])
    S_inv = np.diag([1.0 / sx, 1.0 / sy, 1.0])
    return S_inv @ M_small @ S


def propagate_homographies_with_camera_motion(
    frames_bgr: list[np.ndarray],
    anchor_homographies: dict[int, np.ndarray],
    width: int,
    height: int,
) -> list[np.ndarray | None]:
    """Bridge uncalibrated camera-pan gaps via bidirectional Lucas-Kanade motion + 4-point smoothing."""
    import cv2  # type: ignore

    n = len(frames_bgr)
    if n == 0 or not anchor_homographies:
        return [None] * n

    # 1. Temporal consistency filter on anchors: drop isolated wild jumps (> 20u from neighbors)
    sorted_idxs = sorted(anchor_homographies.keys())
    centers: dict[int, tuple[float, float]] = {}
    for idx in sorted_idxs:
        c = _homography_screen_center(anchor_homographies[idx], width, height)
        if c is not None:
            centers[idx] = c

    clean_anchors: dict[int, np.ndarray] = {}
    for pos, idx in enumerate(sorted_idxs):
        if idx not in centers:
            continue
        cx, cy = centers[idx]
        nbrs = [
            centers[sorted_idxs[j]]
            for j in range(max(0, pos - 3), min(len(sorted_idxs), pos + 4))
            if j != pos and sorted_idxs[j] in centers and abs(sorted_idxs[j] - idx) <= 24
        ]
        if len(nbrs) >= 2:
            med_x = float(np.median([p[0] for p in nbrs]))
            med_y = float(np.median([p[1] for p in nbrs]))
            if math.hypot(cx - med_x, cy - med_y) > 18.0:
                continue
        clean_anchors[idx] = anchor_homographies[idx].astype(np.float64)

    if not clean_anchors:
        clean_anchors = {k: v.astype(np.float64) for k, v in anchor_homographies.items()}

    # 2. Precompute downscaled grayscale frames & adjacent camera motion matrices
    target_w = min(640, width)
    scale = target_w / float(width)
    target_h = max(64, int(round(height * scale)))
    grays = [
        cv2.cvtColor(cv2.resize(fr, (target_w, target_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        for fr in frames_bgr
    ]

    # M_fwd[t] maps pixels in frame t -> frame t-1 (for forward propagation H[t] = H[t-1] @ M_{t->t-1})
    # M_bwd[t] maps pixels in frame t -> frame t+1 (for backward propagation H[t] = H[t+1] @ M_{t->t+1})
    M_to_prev: list[np.ndarray] = [np.eye(3, dtype=np.float64)] * n
    M_to_next: list[np.ndarray] = [np.eye(3, dtype=np.float64)] * n
    for t in range(n - 1):
        m_tn = _estimate_camera_homography_step(grays[t], grays[t + 1], width, height)
        M_to_next[t] = m_tn
        try:
            M_to_prev[t + 1] = np.linalg.inv(m_tn)
        except np.linalg.LinAlgError:
            M_to_prev[t + 1] = np.eye(3, dtype=np.float64)

    # 3. Forward propagation pass
    H_fwd: list[np.ndarray | None] = [None] * n
    prev_anchor_idx: list[int] = [-1] * n
    cur_H: np.ndarray | None = None
    cur_a = -1
    for t in range(n):
        if t in clean_anchors:
            cur_H = clean_anchors[t]
            cur_a = t
        elif cur_H is not None:
            cand = cur_H @ M_to_prev[t]
            if is_valid_broadcast_homography(cand, width, height):
                cur_H = cand
        H_fwd[t] = cur_H
        prev_anchor_idx[t] = cur_a

    # 4. Backward propagation pass
    H_bwd: list[np.ndarray | None] = [None] * n
    next_anchor_idx: list[int] = [-1] * n
    cur_H = None
    cur_a = -1
    for t in range(n - 1, -1, -1):
        if t in clean_anchors:
            cur_H = clean_anchors[t]
            cur_a = t
        elif cur_H is not None:
            cand = cur_H @ M_to_next[t]
            if is_valid_broadcast_homography(cand, width, height):
                cur_H = cand
        H_bwd[t] = cur_H
        next_anchor_idx[t] = cur_a

    # 5. Combine forward + backward geometrically
    raw_H: list[np.ndarray | None] = [None] * n
    for t in range(n):
        if t in clean_anchors:
            raw_H[t] = clean_anchors[t]
            continue
        hf, hb = H_fwd[t], H_bwd[t]
        ap, an = prev_anchor_idx[t], next_anchor_idx[t]
        if hf is not None and hb is not None and ap >= 0 and an > ap:
            alpha = (t - ap) / float(an - ap)
            blended = _blend_homographies(hf, hb, alpha, width, height)
            raw_H[t] = blended if blended is not None else (hf if alpha <= 0.5 else hb)
        elif hf is not None:
            raw_H[t] = hf
        elif hb is not None:
            raw_H[t] = hb

    # 6. Mild 5-frame Gaussian smoothing on the 4 canonical projected pitch corners to remove micro-jitter
    grid = np.array(
        [
            [0.20 * width, 0.35 * height],
            [0.80 * width, 0.35 * height],
            [0.80 * width, 0.78 * height],
            [0.20 * width, 0.78 * height],
        ],
        dtype=np.float32,
    )
    proj_corners: list[np.ndarray | None] = []
    for hm in raw_H:
        if hm is not None:
            proj_corners.append(cv2.perspectiveTransform(grid.reshape(-1, 1, 2), hm).reshape(4, 2))
        else:
            proj_corners.append(None)

    kernel = [0.10, 0.20, 0.40, 0.20, 0.10]
    smoothed_H: list[np.ndarray | None] = list(raw_H)
    for t in range(n):
        if proj_corners[t] is None:
            continue
        acc = np.zeros((4, 2), dtype=np.float64)
        w_sum = 0.0
        for offset, kw in zip((-2, -1, 0, 1, 2), kernel):
            j = t + offset
            if 0 <= j < n and proj_corners[j] is not None:
                acc += kw * proj_corners[j]
                w_sum += kw
        if w_sum > 0:
            H_sm = cv2.getPerspectiveTransform(grid, (acc / w_sum).astype(np.float32))
            if is_valid_broadcast_homography(H_sm, width, height):
                smoothed_H[t] = H_sm
    return smoothed_H


_CENTER_CROSS_KEYPOINTS = frozenset({11, 12, 13, 14, 15, 27, 28})


def _solve_sideline_homography_lsq(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray | None:
    """Solve 7-DOF sideline broadcast Homography (h31 = 0) via normalized linear least squares.

    For a sideline TV camera looking across the pitch, the horizontal vanishing term h31 ~ 0.
    Constraining h31 = 0 eliminates projective banana-warping when all visible keypoints lie
    on the center-circle cross (x=60 and y=40), where 8-DOF findHomography is singular.
    """
    n = len(src_pts)
    if n < 4:
        return None
    u = (src_pts[:, 0].astype(np.float64) - 0.5 * width) / float(width)
    v = (src_pts[:, 1].astype(np.float64) - 0.5 * height) / float(height)
    x = dst_pts[:, 0].astype(np.float64)
    y = dst_pts[:, 1].astype(np.float64)

    A = np.zeros((2 * n, 7), dtype=np.float64)
    b = np.zeros(2 * n, dtype=np.float64)
    A[0::2, 0] = u
    A[0::2, 1] = v
    A[0::2, 2] = 1.0
    A[0::2, 6] = -x * v
    b[0::2] = x
    A[1::2, 3] = u
    A[1::2, 4] = v
    A[1::2, 5] = 1.0
    A[1::2, 6] = -y * v
    b[1::2] = y

    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    if not np.isfinite(sol).all():
        return None
    H_norm = np.array(
        [
            [sol[0], sol[1], sol[2]],
            [sol[3], sol[4], sol[5]],
            [0.0, sol[6], 1.0],
        ],
        dtype=np.float64,
    )
    T = np.array(
        [
            [1.0 / width, 0.0, -0.5],
            [0.0, 1.0 / height, -0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    H = H_norm @ T
    return H if is_valid_broadcast_homography(H, width, height) else None


def _fit_sideline_homography_ransac(
    src_arr: np.ndarray,
    dst_arr: np.ndarray,
    width: int,
    height: int,
    inlier_thresh: float = 3.0,
) -> tuple[np.ndarray | None, float | None, int]:
    """Robust 7-DOF sideline Homography with deterministic subset consensus (drops 1-2 outlier keypoints)."""
    import cv2  # type: ignore
    from itertools import combinations

    n = len(src_arr)
    if n < 4:
        return None, None, n

    best_H: np.ndarray | None = None
    best_inliers = 0
    best_err = float("inf")

    # Evaluate full set + all 4-point (and leave-one-out) subsets when n is small (n <= 14)
    subsets: list[tuple[int, ...]] = [tuple(range(n))]
    if n <= 12:
        if n >= 5:
            subsets.extend(combinations(range(n), n - 1))
        if n >= 6:
            subsets.extend(combinations(range(n), 4))
    else:
        rng = np.random.default_rng(42)
        for _ in range(40):
            subsets.append(tuple(int(i) for i in rng.choice(n, size=4, replace=False)))

    for idxs in subsets:
        sub_s = src_arr[list(idxs)]
        sub_d = dst_arr[list(idxs)]
        if (float(sub_d[:, 0].max() - sub_d[:, 0].min()) < 6.0) or (
            float(sub_d[:, 1].max() - sub_d[:, 1].min()) < 10.0
        ):
            continue
        H_cand = _solve_sideline_homography_lsq(sub_s, sub_d, width, height)
        if H_cand is None:
            continue
        reproj = cv2.perspectiveTransform(src_arr.reshape(-1, 1, 2), H_cand).reshape(-1, 2)
        errs = np.linalg.norm(reproj - dst_arr, axis=1)
        mask = errs <= inlier_thresh
        n_inl = int(mask.sum())
        if n_inl < 4:
            continue
        inl_d = dst_arr[mask]
        if float(np.std(inl_d[:, 0])) < 3.0 or float(np.std(inl_d[:, 1])) < 4.0:
            continue
        mean_e = float(np.mean(errs[mask]))
        if (n_inl > best_inliers) or (n_inl == best_inliers and mean_e < best_err):
            # Refit cleanly on all inliers
            H_refit = _solve_sideline_homography_lsq(src_arr[mask], dst_arr[mask], width, height)
            if H_refit is not None:
                reproj_r = cv2.perspectiveTransform(src_arr[mask].reshape(-1, 1, 2), H_refit).reshape(-1, 2)
                mean_e = float(np.mean(np.linalg.norm(reproj_r - dst_arr[mask], axis=1)))
                best_H = H_refit
                best_inliers = n_inl
                best_err = mean_e

    if best_H is None:
        return None, None, n
    return best_H, best_err, best_inliers


def compute_homography_from_keypoints(
    kp_xy: np.ndarray,
    kp_conf: np.ndarray,
    conf_thresh: float = 0.45,
    max_reproj_err: float = 3.5,
    frame_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray | None, float | None, int]:
    """Fit a robust pixel->120x80 Homography from detected Soccana 29 pitch keypoints."""
    import cv2  # type: ignore

    src_pts: list[list[float]] = []
    dst_pts: list[list[float]] = []
    used_indices: list[int] = []
    fw, fh = frame_size if frame_size is not None else (0, 0)
    for idx, ((px, py), c) in enumerate(zip(kp_xy, kp_conf)):
        fpx, fpy = float(px), float(py)
        if float(c) < conf_thresh or fpx <= 1.0 or fpy <= 1.0 or idx not in SOCCANA_29_PITCH_COORDS:
            continue
        # Reject out-of-frame keypoints that YOLO clamps onto the image borders (e.g. kp 28/24 on right edge)
        if fw > 0 and fh > 0:
            if not (0.015 * fw < fpx < 0.985 * fw and 0.015 * fh < fpy < 0.985 * fh):
                continue
        src_pts.append([fpx, fpy])
        dst_pts.append(list(SOCCANA_29_PITCH_COORDS[idx]))
        used_indices.append(idx)

    if len(src_pts) < 4:
        return None, None, len(src_pts)

    src_arr = np.asarray(src_pts, dtype=np.float32)
    dst_arr = np.asarray(dst_pts, dtype=np.float32)
    # Require genuine 2D non-collinear spread on the pitch
    if (float(dst_arr[:, 0].max() - dst_arr[:, 0].min()) < 6.0) or (
        float(dst_arr[:, 1].max() - dst_arr[:, 1].min()) < 10.0
    ):
        return None, None, len(src_pts)
    hull_area = float(cv2.contourArea(cv2.convexHull(dst_arr)))
    if hull_area < 60.0:
        return None, None, len(src_pts)

    # If all keypoints lie on the center-circle cross (x=60 & y=40), unconstrained 8-DOF Homography
    # is projectively under-constrained in h31 and causes banana-warping; use 7-DOF Sideline RANSAC directly!
    is_center_cross_only = all(idx in _CENTER_CROSS_KEYPOINTS for idx in used_indices)
    if frame_size is not None and is_center_cross_only:
        H_side, err_side, n_side = _fit_sideline_homography_ransac(src_arr, dst_arr, fw, fh)
        if H_side is not None and err_side is not None and err_side <= max_reproj_err:
            return H_side, err_side, n_side
        return None, err_side, n_side

    H_mat, inliers = cv2.findHomography(src_arr, dst_arr, cv2.RANSAC, 4.0)
    valid_8dof = False
    mean_err: float | None = None
    n_used = len(src_pts)
    if H_mat is not None and np.isfinite(H_mat).all() and abs(float(np.linalg.det(H_mat))) >= 1e-12:
        reproj = cv2.perspectiveTransform(src_arr.reshape(-1, 1, 2), H_mat).reshape(-1, 2)
        errs = np.linalg.norm(reproj - dst_arr, axis=1)
        if inliers is not None and int(inliers.sum()) >= 4:
            mask = inliers.ravel().astype(bool)
            mean_err = float(np.mean(errs[mask]))
            n_used = int(mask.sum())
            inl_dst = dst_arr[mask]
            inl_indices = [used_indices[i] for i, m in enumerate(mask) if m]
            # If RANSAC kept ONLY center-circle cross inliers (e.g. dropped 1 bad box point),
            # reject 8-DOF and let 7-DOF Sideline RANSAC solve it without banana-warp!
            if not all(idx in _CENTER_CROSS_KEYPOINTS for idx in inl_indices):
                if (
                    float(np.std(inl_dst[:, 0])) >= 3.0
                    and float(np.std(inl_dst[:, 1])) >= 4.0
                    and float(cv2.contourArea(cv2.convexHull(inl_dst))) >= 55.0
                    and mean_err <= max_reproj_err
                ):
                    if frame_size is None or is_valid_broadcast_homography(H_mat, fw, fh):
                        valid_8dof = True
        else:
            mean_err = float(np.mean(errs))
            if mean_err <= max_reproj_err and (frame_size is None or is_valid_broadcast_homography(H_mat, fw, fh)):
                valid_8dof = True

    if valid_8dof and H_mat is not None:
        return H_mat, mean_err, n_used

    # Fallback to 7-DOF Sideline RANSAC (handles midfield frames with 1 noisy box outlier like Frame 64!)
    if frame_size is not None:
        H_side, err_side, n_side = _fit_sideline_homography_ransac(src_arr, dst_arr, fw, fh)
        if H_side is not None and err_side is not None and err_side <= max_reproj_err:
            return H_side, err_side, n_side

    return None, mean_err, n_used


def ensure_keypoint_model(root: Path = ROOT) -> Path | None:
    """Return local path to Soccana 29-keypoint pitch model, downloading once with timeout if absent."""
    kp_path = root / "models" / "soccana_pitch_keypoints.pt"
    if kp_path.is_file() and kp_path.stat().st_size > 1_000_000:
        return kp_path
    try:
        kp_path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(KEYPOINT_MODEL_URL, timeout=60) as resp:
            tmp_path = kp_path.with_suffix(".pt.part")
            tmp_path.write_bytes(resp.read())
            tmp_path.replace(kp_path)
        return kp_path if kp_path.is_file() else None
    except (OSError, urllib.error.URLError, TimeoutError):
        return None


def ensure_ball_model(root: Path = ROOT) -> Path | None:
    """Return local path to specialized Soccana football detector (`Player/Ball/Referee`), downloading once if absent."""
    b_path = root / "models" / "soccana_det.pt"
    if b_path.is_file() and b_path.stat().st_size > 1_000_000:
        return b_path
    try:
        b_path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(BALL_MODEL_URL, timeout=60) as resp:
            tmp_path = b_path.with_suffix(".pt.part")
            tmp_path.write_bytes(resp.read())
            tmp_path.replace(b_path)
        return b_path if b_path.is_file() else None
    except (OSError, urllib.error.URLError, TimeoutError):
        return None


def extract_clean_ball_track(
    raw_cands: list[list[tuple[float, float, float]]],
    fps: float,
) -> list[list[float] | None]:
    """Viterbi kinematic path finder over per-frame `(conf, x, y)` ball candidates.

    Eliminates spare sideline balls, static penalty-spot paint marks, and isolated
    white-sock blips, interpolating only short motion-blur gaps (`<= 0.65s`).
    """
    n = len(raw_cands)
    if n == 0:
        return []

    # Pre-filter stationary sideline spare balls & painted spots (persistent clusters across >= 20% of frames)
    all_pts = [(f_i, float(c), float(px), float(py)) for f_i, fc in enumerate(raw_cands) for (c, px, py) in fc]
    min_static_frames = max(12, int(0.20 * n)) if n >= 30 else (n + 1)

    nodes: list[tuple[int, float, float, float]] = []
    for f_idx, cands in enumerate(raw_cands):
        for conf, px, py in cands:
            near_spot = (
                (math.hypot(px - 108.0, py - 40.0) < 2.4)
                or (math.hypot(px - 12.0, py - 40.0) < 2.4)
                or (math.hypot(px - 60.0, py - 40.0) < 2.2)
            )
            if near_spot and conf < 0.76:
                continue
            if n >= 30 and (py >= 68.0 or py <= 12.0 or near_spot):
                near_frames = len({fj for (fj, _, x2, y2) in all_pts if math.hypot(px - x2, py - y2) <= 4.8})
                if near_frames >= min_static_frames:
                    continue
            nodes.append((f_idx, float(conf), float(px), float(py)))

    if len(nodes) < 4:
        return [None] * n

    m = len(nodes)
    dp = np.zeros(m, dtype=float)
    parent = np.full(m, -1, dtype=int)
    chain_len = np.ones(m, dtype=int)
    strong_cnt = np.array([1 if nd[1] >= 0.48 else 0 for nd in nodes], dtype=int)

    max_gap_frames = max(12, int(round(2.5 * max(fps, 10.0))))
    max_speed = 45.0  # StatsBomb units / sec (~140 km/h)
    jitter_tol = 2.4  # Measurement jitter allowance (units) over short frame intervals

    for j in range(m):
        fj, cj, xj, yj = nodes[j]
        base_j = cj if cj >= 0.45 else (cj - 0.35)
        best_score = base_j
        best_p = -1
        for i in range(j - 1, -1, -1):
            fi, _, xi, yi = nodes[i]
            df = fj - fi
            if df == 0:
                continue
            if df > max_gap_frames:
                break
            dt_s = df / max(fps, 1.0)
            dist = math.hypot(xj - xi, yj - yi)
            if dist > max_speed * dt_s + jitter_tol:
                continue
            # Pitch-replay style stationary-run penalty: motionless marks earn 5% reward
            # so any static object anywhere on the pitch loses to the real moving ball.
            eff_reward = (base_j * 0.05) if (dist / dt_s < 0.55 and base_j > 0) else base_j
            cand_score = dp[i] + eff_reward - 0.025 * dist - 0.008 * df
            if cand_score > best_score:
                best_score = cand_score
                best_p = i
        dp[j] = best_score
        parent[j] = best_p
        if best_p != -1:
            chain_len[j] = chain_len[best_p] + 1
            strong_cnt[j] = strong_cnt[best_p] + (1 if cj >= 0.48 else 0)

    best_end = int(np.argmax(dp))
    if chain_len[best_end] < 4 or strong_cnt[best_end] < 3:
        return [None] * n

    path: list[tuple[int, float, float]] = []
    cur = best_end
    while cur != -1:
        f_i, _, x_i, y_i = nodes[cur]
        path.append((f_i, x_i, y_i))
        cur = int(parent[cur])
    path.reverse()

    xs = [p[1] for p in path]
    ys = [p[2] for p in path]
    if math.hypot(max(xs) - min(xs), max(ys) - min(ys)) < 3.0:
        return [None] * n

    ball_per_frame: list[list[float] | None] = [None] * n
    interp_max_gap = max(4, int(round(0.65 * max(fps, 10.0))))
    for k, (f1, x1, y1) in enumerate(path):
        ball_per_frame[f1] = [round(x1, 2), round(y1, 2)]
        if k + 1 < len(path):
            f2, x2, y2 = path[k + 1]
            gap = f2 - f1
            if 1 < gap <= interp_max_gap:
                for step in range(1, gap):
                    alpha = step / float(gap)
                    ix = x1 + alpha * (x2 - x1)
                    iy = y1 + alpha * (y2 - y1)
                    ball_per_frame[f1 + step] = [round(ix, 2), round(iy, 2)]

    smoothed: list[list[float] | None] = list(ball_per_frame)
    for i in range(1, n - 1):
        if ball_per_frame[i - 1] and ball_per_frame[i] and ball_per_frame[i + 1]:
            sx = 0.25 * ball_per_frame[i - 1][0] + 0.5 * ball_per_frame[i][0] + 0.25 * ball_per_frame[i + 1][0]
            sy = 0.25 * ball_per_frame[i - 1][1] + 0.5 * ball_per_frame[i][1] + 0.25 * ball_per_frame[i + 1][1]
            smoothed[i] = [round(sx, 2), round(sy, 2)]
    return smoothed


def _extract_torso_lab(frame_bgr: np.ndarray, xyxy: np.ndarray) -> np.ndarray | None:
    """Extract robust median Lab jersey color from a player's upper torso excluding green grass."""
    import cv2  # type: ignore

    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    bh = max(1, y2 - y1)
    bw = max(1, x2 - x1)
    cy1 = max(0, y1 + int(0.18 * bh))
    cy2 = min(h_img, y1 + int(0.46 * bh))
    cx1 = max(0, x1 + int(0.28 * bw))
    cx2 = min(w_img, x2 - int(0.28 * bw))
    crop = frame_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    non_grass = ~((hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] > 38) & (hsv[:, :, 2] > 35))
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    pixels = lab[non_grass]
    if len(pixels) < 8:
        pixels = lab.reshape(-1, 3)
    return np.median(pixels.astype(np.float32), axis=0)


def _encode_frames_h264_faststart(frames_bgr: list[np.ndarray], fps: float, out_path: Path) -> None:
    """Encode BGR frames directly to H.264 yuv420p MP4 with +faststart using bundled imageio-ffmpeg."""
    import imageio_ffmpeg  # type: ignore

    if not frames_bgr:
        raise ValueError("Aucune frame à encoder.")
    h, w = frames_bgr[0].shape[:2]
    # libx264 requires even width/height
    even_w = w - (w % 2)
    even_h = h - (h % 2)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{even_w}x{even_h}",
        "-r",
        f"{max(1.0, fps):.3f}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in frames_bgr:
            if fr.shape[0] != even_h or fr.shape[1] != even_w:
                fr = fr[:even_h, :even_w]
            proc.stdin.write(fr.tobytes())
    finally:
        proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0 or not out_path.is_file():
        raise RuntimeError(f"Échec encodage FFmpeg H.264 (code {ret}): {stderr_out[-400:]}")


def process_broadcast_video(
    video_bytes: bytes,
    source_filename: str,
    match_title: str,
    attacking_team: str,
    defending_team: str,
    shooter_name: str = "",
    attack_direction: str = "right",
    attacking_color_hint: str = "Auto",
    shot_time_fraction: float = 0.72,
    max_seconds: float = 15.0,
    save_to_library: bool = True,
    root: Path = ROOT,
    progress_callback: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Run local GPU YOLOv8 + ByteTrack + KMeans jersey clustering -> 120x80 JSON + H.264 MP4."""
    import cv2  # type: ignore
    import torch  # type: ignore
    from ultralytics import YOLO  # type: ignore

    def _prog(pct: float, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(min(1.0, max(0.0, pct)), msg)

    _prog(0.03, "Préparation de la vidéo et détection du GPU…")
    device = 0 if torch.cuda.is_available() else "cpu"
    gpu_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        in_video = tmp_path / (Path(source_filename).name or "input.mp4")
        in_video.write_bytes(video_bytes)

        cap = cv2.VideoCapture(str(in_video))
        try:
            if not cap.isOpened():
                raise ValueError("Impossible de lire cette vidéo. Vérifiez le format (.mp4 / .mov / .mkv).")
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if not math.isfinite(fps) or fps <= 1.0 or fps > 120.0:
                fps = 25.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            max_frames = int(round(max_seconds * fps))

            frames_bgr: list[np.ndarray] = []
            while len(frames_bgr) < max_frames:
                ok, fr = cap.read()
                if not ok:
                    break
                frames_bgr.append(fr)
        finally:
            cap.release()

        if len(frames_bgr) < 5:
            raise ValueError("Vidéo trop courte (< 5 frames lisibles).")

        n_frames = len(frames_bgr)
        _prog(0.10, f"Vidéo chargée ({w}×{h}, {n_frames} frames @ {fps:.1f} FPS) — Chargement YOLOv8 sur {gpu_label}…")

        model_path = root / "models" / "yolov8m.pt"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(model_path))

        kp_model = None
        kp_path = ensure_keypoint_model(root)
        if kp_path is not None:
            _prog(0.11, "Chargement du détecteur de lignes & surface de réparation (29 points)…")
            kp_model = YOLO(str(kp_path))

        ball_model = None
        b_path = ensure_ball_model(root)
        if b_path is not None:
            ball_model = YOLO(str(b_path))

        H_fallback = _default_broadcast_homography(w, h, attack_direction=attack_direction)

        # Pass 0: True per-frame pitch-line Homography via 29-keypoint anchors + bidirectional Lucas-Kanade camera-pan bridging
        frame_homographies: list[np.ndarray | None] = [None] * n_frames
        kp_errors: list[float] = []
        anchor_homographies: dict[int, np.ndarray] = {}
        if kp_model is not None:
            _prog(0.13, f"Calibration géométrique des lignes du terrain ({gpu_label})…")
            kp_imgsz = 960 if device != "cpu" else 640
            for f_idx in range(0, n_frames, 2):
                kp_res = kp_model.predict(frames_bgr[f_idx], conf=0.20, imgsz=kp_imgsz, device=device, verbose=False)[0]
                if kp_res.keypoints is not None and len(kp_res.keypoints.xy) > 0:
                    xy_k = kp_res.keypoints.xy[0].cpu().numpy()
                    cf_k = (
                        kp_res.keypoints.conf[0].cpu().numpy()
                        if kp_res.keypoints.conf is not None
                        else np.ones(len(xy_k), dtype=float)
                    )
                    H_est, err_est, _ = compute_homography_from_keypoints(
                        xy_k,
                        cf_k,
                        conf_thresh=0.25,
                        frame_size=(w, h),
                    )
                    if H_est is not None:
                        anchor_homographies[f_idx] = H_est
                        if err_est is not None:
                            kp_errors.append(err_est)
            if anchor_homographies:
                _prog(0.17, "Stabilisation du mouvement de caméra (flux optique bidirectionnel)…")
                frame_homographies = propagate_homographies_with_camera_motion(
                    frames_bgr,
                    anchor_homographies,
                    width=w,
                    height=h,
                )

        calibrated_count = len(anchor_homographies)
        using_true_homography = calibrated_count > 0
        mean_kp_err = round(float(np.mean(kp_errors)), 2) if kp_errors else None

        # Pass 1: Run specialized football detector (`soccana_det.pt` @ 1280px when available, else YOLOv8m)
        # + ByteTrack across all frames, collecting Lab jersey colors & ball candidates
        raw_detections: list[list[dict[str, Any]]] = []
        raw_ball_cands: list[list[tuple[float, float, float]]] = []
        track_labs: dict[int, list[np.ndarray]] = defaultdict(list)
        track_xs: dict[int, list[float]] = defaultdict(list)
        track_ys: dict[int, list[float]] = defaultdict(list)
        ball_imgsz = 1280 if device != "cpu" else 640
        use_soccana_players = ball_model is not None
        player_model = ball_model if use_soccana_players else model
        player_imgsz = 1280 if device != "cpu" else 640

        for f_idx, fr in enumerate(frames_bgr):
            if f_idx % 8 == 0:
                _prog(
                    0.20 + 0.46 * (f_idx / max(1, n_frames)),
                    f"Tracking IA Joueurs & Ballon ({gpu_label}) : frame {f_idx + 1}/{n_frames}…",
                )

            # Compute green-grass pitch mask (every 3 frames for speed, reused smoothly)
            if f_idx % 3 == 0:
                pitch_mask = _build_pitch_mask(fr)

            H_cur = frame_homographies[f_idx] if frame_homographies[f_idx] is not None else H_fallback

            res = player_model.track(
                fr,
                persist=True,
                tracker="bytetrack.yaml",
                conf=0.22,
                imgsz=player_imgsz,
                # Include class 2 (Referee) on soccana_det so teams wearing all-black kits
                # (e.g. Canada) are never dropped; Lab KMeans outlier filter still removes true refs!
                classes=[0, 2] if use_soccana_players else [0],
                device=device,
                verbose=False,
            )[0]

            f_dets: list[dict[str, Any]] = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxys = res.boxes.xyxy.cpu().numpy()
                ids = (
                    res.boxes.id.cpu().numpy().astype(int)
                    if res.boxes.id is not None
                    else np.arange(len(xyxys), dtype=int) + 1
                )
                for xyxy, tid in zip(xyxys, ids):
                    bh = float(xyxy[3] - xyxy[1])
                    bw = float(xyxy[2] - xyxy[0])
                    if bh < 0.022 * h or bw < 0.006 * w:
                        continue
                    # Reject stewards, security guards, coaches & crowd outside the green grass pitch!
                    if not _is_on_pitch(fr, pitch_mask, xyxy):
                        continue
                    foot_u = 0.5 * float(xyxy[0] + xyxy[2])
                    foot_v = float(xyxy[3])
                    pt = _project_pixel(H_cur, foot_u, foot_v, strict_pitch=using_true_homography)
                    if pt is None:
                        continue
                    px, py = pt
                    # Standardize attacking direction left -> right (toward x = 120) when true homography is active
                    if using_true_homography and attack_direction == "left":
                        px, py = 120.0 - px, 80.0 - py
                    lab_vec = _extract_torso_lab(fr, xyxy)
                    if lab_vec is not None:
                        track_labs[int(tid)].append(lab_vec)
                    track_xs[int(tid)].append(px)
                    track_ys[int(tid)].append(py)
                    f_dets.append(
                        {
                            "track_id": int(tid),
                            "xyxy": xyxy.tolist(),
                            "x": px,
                            "y": py,
                        }
                    )
            raw_detections.append(f_dets)

            # Specialized football ball detection (filtered strictly inside inner pitch + Viterbi kinematics)
            f_balls: list[tuple[float, float, float]] = []
            if ball_model is not None and H_cur is not None:
                b_res = ball_model.predict(fr, conf=0.22, imgsz=ball_imgsz, classes=[1], device=device, verbose=False)[
                    0
                ]
                if b_res.boxes is not None and len(b_res.boxes) > 0:
                    for b_xyxy, b_conf in zip(b_res.boxes.xyxy.cpu().numpy(), b_res.boxes.conf.cpu().numpy()):
                        bw_b = float(b_xyxy[2] - b_xyxy[0])
                        bh_b = float(b_xyxy[3] - b_xyxy[1])
                        if bw_b > 0.035 * w or bh_b > 0.055 * h or bw_b < 5 or bh_b < 5:
                            continue
                        if max(bw_b, bh_b) / max(1.0, min(bw_b, bh_b)) > 2.2:
                            continue
                        bu = 0.5 * float(b_xyxy[0] + b_xyxy[2])
                        bv = 0.5 * float(b_xyxy[1] + b_xyxy[3])
                        ibu = int(np.clip(round(bu), 0, w - 1))
                        ibv = int(np.clip(round(bv), 0, h - 1))
                        if pitch_mask[ibv, ibu] == 0:
                            continue
                        b_pt = _project_pixel(H_cur, bu, bv, strict_pitch=using_true_homography)
                        if b_pt is None:
                            continue
                        bx, by = b_pt
                        if using_true_homography and attack_direction == "left":
                            bx, by = 120.0 - bx, 80.0 - by
                        # Inner-pitch margin excludes spare balls resting near touchlines
                        if 1.0 <= bx <= 120.0 and 1.8 <= by <= 78.2:
                            f_balls.append((float(b_conf), bx, by))
            raw_ball_cands.append(f_balls)

        clean_ball_track = extract_clean_ball_track(raw_ball_cands, fps=fps)

        _prog(0.68, "Classification automatique des maillots (KMeans Lab + détection gardien & arbitre)…")
        min_track_obs = 1 if use_soccana_players else 2
        track_lab_medians = {
            tid: np.median(np.vstack(vecs), axis=0) for tid, vecs in track_labs.items() if len(vecs) >= min_track_obs
        }
        track_x_medians = {tid: float(np.median(xs)) for tid, xs in track_xs.items()}
        track_y_medians = {tid: float(np.median(ys)) for tid, ys in track_ys.items()}

        team_map, gk_ids, ref_ids = assign_teams_from_track_colors(
            track_lab_medians=track_lab_medians,
            track_x_medians=track_x_medians,
            track_y_medians=track_y_medians,
            attacking_team=attacking_team,
            defending_team=defending_team,
            attacking_color_hint=attacking_color_hint,
        )

        # Pass 2: Smooth 2D trajectories (EMA) & render clean annotated frames
        _prog(0.74, "Lissage des trajectoires 120×80 et rendu vidéo annotée…")
        smooth_xy: dict[int, tuple[float, float]] = {}
        ema_alpha = 0.48
        tracked_frames: list[dict[str, Any]] = []
        annotated_frames: list[np.ndarray] = []

        for f_idx, (fr, f_dets) in enumerate(zip(frames_bgr, raw_detections)):
            canvas = fr.copy()
            frame_players: list[dict[str, Any]] = []

            for det in f_dets:
                tid = det["track_id"]
                x1, y1, x2, y2 = [int(round(v)) for v in det["xyxy"]]
                if tid in ref_ids:
                    # Draw referee subtly on video, exclude from 120x80 tactical players
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), (180, 180, 180), 1)
                    cv2.putText(
                        canvas,
                        "REF",
                        (x1, max(16, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (200, 200, 200),
                        1,
                        cv2.LINE_AA,
                    )
                    continue
                if tid not in team_map:
                    continue
                team = team_map[tid]
                is_gk = tid in gk_ids
                rx, ry = det["x"], det["y"]
                if tid in smooth_xy:
                    px, py = smooth_xy[tid]
                    sx = ema_alpha * rx + (1.0 - ema_alpha) * px
                    sy = ema_alpha * ry + (1.0 - ema_alpha) * py
                else:
                    sx, sy = rx, ry
                smooth_xy[tid] = (sx, sy)

                if is_gk:
                    box_color = (155, 229, 0)  # Neon green-cyan BGR
                elif team == attacking_team:
                    box_color = (94, 63, 244)  # Coral red BGR (#F43F5E)
                else:
                    box_color = (248, 189, 56)  # Tactical sky blue BGR (#38BDF8)

                cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)
                lbl = f"GK #{tid}" if is_gk else f"#{tid}"
                cv2.putText(
                    canvas,
                    lbl,
                    (x1, max(16, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    box_color,
                    2,
                    cv2.LINE_AA,
                )

                frame_players.append(
                    {
                        "track_id": tid,
                        "team": team,
                        "is_gk": bool(is_gk),
                        "x": round(float(np.clip(sx, 0.0, 120.0)), 2),
                        "y": round(float(np.clip(sy, 0.0, 80.0)), 2),
                    }
                )

            annotated_frames.append(canvas)
            tracked_frames.append(
                {
                    "frame_idx": f_idx,
                    "time_s": round(f_idx / fps, 3),
                    "players": frame_players,
                    "ball": clean_ball_track[f_idx] if f_idx < len(clean_ball_track) else None,
                }
            )

        # Select default shot frame and most dangerous attacking shooter on that frame
        shot_idx = min(max(0, int(round(shot_time_fraction * (n_frames - 1)))), n_frames - 1)
        shot_att = [p for p in tracked_frames[shot_idx]["players"] if p["team"] == attacking_team]
        default_shooter_tid = None
        if shot_att:
            # Prefer attacking player closest to penalty spot / arc (104, 40)
            best_sh = min(shot_att, key=lambda p: math.hypot(p["x"] - 104.0, p["y"] - 40.0))
            default_shooter_tid = int(best_sh["track_id"])

        homography_desc = (
            f"29-Keypoint Pitch-Line Homography (err={mean_kp_err}u)"
            if using_true_homography
            else "Fallback Broadcast Homography"
        )
        payload: dict[str, Any] = {
            "metadata": {
                "match_title": match_title.strip() or f"{attacking_team} vs {defending_team}",
                "attacking_team": attacking_team,
                "defending_team": defending_team,
                "shooter_name": shooter_name.strip(),
                "fps": round(fps, 2),
                "shot_frame_idx": shot_idx,
                "default_shooter_track_id": default_shooter_tid,
                "source_video": Path(source_filename).name,
                "homography_mode": homography_desc,
                "pipeline": f"YOLOv8m + ByteTrack + {homography_desc} ({gpu_label}) -> 120x80",
            },
            "frames": tracked_frames,
        }
        # Validate schema cleanly before saving
        payload = load_video_tracking_json(json.dumps(payload, ensure_ascii=False).encode("utf-8"))

        _prog(0.84, "Encodage vidéo H.264 Faststart (compatible navigateur)…")
        out_mp4 = tmp_path / "tracked.mp4"
        _encode_frames_h264_faststart(annotated_frames, fps=fps, out_path=out_mp4)
        tracked_video_bytes = out_mp4.read_bytes()

        saved_info = None
        if save_to_library:
            _prog(0.95, "Sauvegarde dans la bibliothèque locale des clips…")
            saved_info = save_clip_to_library(
                tracking_payload=payload,
                video_bytes=tracked_video_bytes,
                clip_name=match_title or f"{attacking_team}_vs_{defending_team}",
                root=root,
            )

        _prog(1.0, "Analyse terminée !")
        return {
            "tracking_payload": payload,
            "video_bytes": tracked_video_bytes,
            "saved": saved_info,
            "device": gpu_label,
            "n_frames": n_frames,
            "fps": fps,
        }
