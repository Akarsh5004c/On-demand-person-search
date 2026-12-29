import argparse
import json
import os

import cv2
import numpy as np
from ultralytics import YOLO

from src.features import AppearanceExtractor, compute_geometric_ratios
from src.gait_fusion import (
    ConfirmationBuffer,
    GaitExtractor,
    compute_gated_similarity,
    estimate_viewpoint_and_torso,
)
from src.m1_detect_track import run_tracking


def load_query_profile(profile_dir):
    json_path = os.path.join(profile_dir, "profile.json")
    with open(json_path, "r") as f:
        meta = json.load(f)

    npy_path = os.path.join(profile_dir, meta["npy_filename"])
    vec = np.load(npy_path).astype(np.float32)

    gait_valid = bool(meta.get("gait_valid", False)) and len(vec) == 548
    return {
        "geo": vec[:32],
        "app": vec[32:544],
        "gait": vec[544:548] if gait_valid else None,
        "gait_valid": gait_valid,
        "geo_quality": float(meta.get("geo_quality", 1.0)),
        "viewpoint": meta.get("viewpoint", "UNKNOWN"),
        "mode": meta.get("mode", "544-D_FALLBACK"),
    }


def match_video(profile_dir, video_path, elapsed_hours=0.0, show=False):
    query = load_query_profile(profile_dir)
    print(
        f"[Query Loaded] Mode={query['mode']} | View={query['viewpoint']} | "
        f"GeoQ={query['geo_quality']} | GaitValid={query['gait_valid']}"
    )

    cap_probe = cv2.VideoCapture(video_path)
    fps = cap_probe.get(cv2.CAP_PROP_FPS) or 30.0
    cap_probe.release()

    pose_model = YOLO("yolov8s-pose.pt")
    app_extractor = AppearanceExtractor()
    gait_extractor = GaitExtractor(window_size=30, fps=fps, ankle_conf_thresh=0.6)
    confirm_buf = ConfirmationBuffer(window_size=15, min_hits=10, threshold=0.85)

    for frame_idx, track_id, bbox, conf, crop, frame in run_tracking(video_path, show=False):
        x1, y1, x2, y2 = bbox

        # 1. Extract appearance
        v_app = app_extractor.extract(crop)

        # 2. Extract pose, viewpoint, and update 30-frame gait buffer
        kpts_xy, kpts_conf = None, None
        v_geo = np.zeros(32, dtype=np.float32)
        pose_res = pose_model(crop, verbose=False)
        if (
            pose_res
            and len(pose_res) > 0
            and pose_res[0].keypoints is not None
            and pose_res[0].keypoints.xy is not None
            and len(pose_res[0].keypoints.xy) > 0
        ):
            kpts_xy = pose_res[0].keypoints.xy[0].cpu().numpy()
            kpts_conf = (
                pose_res[0].keypoints.conf[0].cpu().numpy()
                if pose_res[0].keypoints.conf is not None and len(pose_res[0].keypoints.conf) > 0
                else np.ones(len(kpts_xy), dtype=np.float32)
            )
            if kpts_xy.shape[0] >= 17:
                v_geo = compute_geometric_ratios(kpts_xy)

        torso_len, view_label, geo_q = estimate_viewpoint_and_torso(kpts_xy, kpts_conf)
        gait_extractor.update(track_id, kpts_xy, kpts_conf, torso_len)
        gait_vec, gait_ok, _ = gait_extractor.extract(track_id)

        edge_profile = {
            "geo": v_geo,
            "app": v_app,
            "gait": gait_vec,
            "gait_valid": gait_ok,
            "geo_quality": geo_q if view_label != "INVALID" else 0.1,
        }

        # 3. Confidence-gated similarity + temporal decay
        res = compute_gated_similarity(query, edge_profile, elapsed_hours=elapsed_hours)
        confirmed, hits, win_len = confirm_buf.update(track_id, res["total_similarity"])

        status = "CONFIRMED MATCH" if confirmed else f"TRACKING ({hits}/{win_len})"
        if frame_idx % 10 == 0 or confirmed:
            print(
                f"F{frame_idx:04d} | ID:{track_id} | View:{view_label:7s} | "
                f"Mode:{res['mode']:14s} | Total:{res['total_similarity']:.3f} "
                f"(App:{res['sim_app']:.2f}, Geo:{res['sim_geo']:.2f}, Gait:{res['sim_gait']}) | "
                f"W:{res['weights']} | {status}"
            )

        if show:
            color = (0, 0, 255) if confirmed else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"ID:{track_id} {res['total_similarity']:.2f} [{res['mode']}] {status}"
            cv2.putText(
                frame,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )
            cv2.imshow("Edge Matcher (Viewpoint-Gated)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    if show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile_dir", required=True, help="Folder containing profile.json and .npy")
    parser.add_argument("--video_path", required=True, help="Secondary CCTV clip to scan")
    parser.add_argument("--elapsed_hours", type=float, default=0.0, help="Hours since query capture")
    parser.add_argument("--show", action="store_true", help="Display OpenCV window")
    args = parser.parse_args()
    match_video(args.profile_dir, args.video_path, args.elapsed_hours, args.show)