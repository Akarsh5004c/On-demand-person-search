import argparse
import json
import os
import shutil
from collections import Counter

import cv2
import numpy as np
from ultralytics import YOLO

from src.features import AppearanceExtractor, compute_geometric_ratios
from src.gait_fusion import (
    GaitExtractor,
    estimate_viewpoint_and_torso,
    fuse_identity_vector,
)


def extract_target_profile(video_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    detector = YOLO("yolov8s.pt")
    pose_model = YOLO("yolov8s-pose.pt")
    app_extractor = AppearanceExtractor()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    gait_extractor = GaitExtractor(window_size=30, fps=fps, ankle_conf_thresh=0.6)

    geo_vectors = []
    app_vectors = []
    geo_qualities = []
    view_labels = []

    best_gait_vec = None
    best_gait_strength = -1.0
    gait_valid = False

    best_snapshot = None
    best_snapshot_score = -1.0
    locked_track_id = None

    max_embedding_samples = 40

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = detector.track(frame, persist=True, classes=[0], verbose=False)
        if not results or results[0].boxes.id is None:
            continue

        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        track_ids = results[0].boxes.id.cpu().numpy().astype(int)
        box_confs = results[0].boxes.conf.cpu().numpy()

        if locked_track_id is None:
            locked_track_id = int(track_ids[0])

        if locked_track_id not in track_ids:
            continue

        idx = list(track_ids).index(locked_track_id)
        x1, y1, x2, y2 = boxes[idx]
        h_frame, w_frame, _ = frame.shape
        conf = float(box_confs[idx])

        if x2 <= x1 or y2 <= y1:
            continue

        box_w = x2 - x1
        box_h = y2 - y1
        box_area = box_w * box_h

        # 1. High-Quality Snapshot Selection (12% portrait margin + sharpness)
        pad_x = int(box_w * 0.12)
        pad_y = int(box_h * 0.12)
        sx1, sy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        sx2, sy2 = min(w_frame, x2 + pad_x), min(h_frame, y2 + pad_y)
        display_crop = frame[sy1:sy2, sx1:sx2]

        if display_crop.size > 0:
            gray_crop = cv2.cvtColor(display_crop, cv2.COLOR_BGR2GRAY)
            sharpness = cv2.Laplacian(gray_crop, cv2.CV_64F).var()
            quality_score = box_area * conf * (sharpness if sharpness > 40 else 10)
            if quality_score > best_snapshot_score:
                best_snapshot_score = quality_score
                best_snapshot = display_crop.copy()

        # 2. Pose, Viewpoint, and Gait Extraction (run across full clip so walking window is captured)
        raw_crop = frame[max(0, y1):min(h_frame, y2), max(0, x1):min(w_frame, x2)]
        if raw_crop.size == 0:
            continue

        kpts_xy = None
        kpts_conf = None
        v_geo = np.zeros(32, dtype=np.float32)

        try:
            pose_res = pose_model(raw_crop, verbose=False)
            if (
                pose_res
                and len(pose_res) > 0
                and pose_res[0].keypoints is not None
                and pose_res[0].keypoints.xy is not None
                and len(pose_res[0].keypoints.xy) > 0
            ):
                kpts_xy = pose_res[0].keypoints.xy[0].cpu().numpy()
                if pose_res[0].keypoints.conf is not None and len(pose_res[0].keypoints.conf) > 0:
                    kpts_conf = pose_res[0].keypoints.conf[0].cpu().numpy()
                else:
                    kpts_conf = np.ones(len(kpts_xy), dtype=np.float32)

                if kpts_xy.shape[0] >= 17:
                    v_geo = compute_geometric_ratios(kpts_xy)
        except Exception:
            pass

        torso_len, view_label, geo_q = estimate_viewpoint_and_torso(kpts_xy, kpts_conf)
        if view_label != "INVALID":
            geo_qualities.append(geo_q)
            view_labels.append(view_label)

        # Update 30-frame rolling gait buffer and keep strongest valid walking window
        gait_extractor.update(locked_track_id, kpts_xy, kpts_conf, torso_len)
        g_vec, g_ok, g_strength = gait_extractor.extract(locked_track_id)
        if g_ok and g_strength > best_gait_strength:
            best_gait_vec = g_vec
            best_gait_strength = g_strength
            gait_valid = True

        # 3. Sample Appearance + Geometry embeddings up to max_embedding_samples
        if len(app_vectors) < max_embedding_samples:
            v_app = app_extractor.extract(raw_crop)
            geo_vectors.append(v_geo)
            app_vectors.append(v_app)

    cap.release()

    if len(app_vectors) == 0:
        raise RuntimeError("No person tracklet was detected in the uploaded video.")

    # Rolling temporal stability score across sampled frames
    stability_scores = []
    for i in range(len(app_vectors) - 1):
        v1 = np.concatenate([geo_vectors[i], app_vectors[i]])
        v2 = np.concatenate([geo_vectors[i + 1], app_vectors[i + 1]])
        stability_scores.append(
            float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6))
        )
    avg_stability = float(np.mean(stability_scores)) if stability_scores else 1.0

    # Aggregate geometry and appearance
    master_geo = np.mean(geo_vectors, axis=0)
    master_geo = master_geo / (np.linalg.norm(master_geo) + 1e-6)

    master_app = np.mean(app_vectors, axis=0)
    master_app = master_app / (np.linalg.norm(master_app) + 1e-6)

    # Confidence-Gated Fusion: 548-D if gait passed, else 544-D fallback
    master_vec = fuse_identity_vector(
        master_geo, master_app, best_gait_vec, gait_valid=gait_valid
    )

    avg_geo_quality = float(np.mean(geo_qualities)) if geo_qualities else 0.5
    dominant_view = (
        Counter(view_labels).most_common(1)[0][0] if view_labels else "UNKNOWN"
    )

    vec_filename = "vector_548d.npy" if gait_valid else "vector_544d.npy"
    npy_path = os.path.join(output_dir, vec_filename)
    json_path = os.path.join(output_dir, "profile.json")
    img_path = os.path.join(output_dir, "best_snapshot.jpg")

    np.save(npy_path, master_vec)
    if best_snapshot is not None:
        cv2.imwrite(img_path, best_snapshot)

    # Local edge folder forwarding
    EDGE_NODE_DIR = "/mnt/d/main_project"
    try:
        shutil.copy(npy_path, os.path.join(EDGE_NODE_DIR, f"person_1_{vec_filename}"))
        shutil.copy(json_path, os.path.join(EDGE_NODE_DIR, "person_1_target_profile.json"))
        if best_snapshot is not None:
            shutil.copy(img_path, os.path.join(EDGE_NODE_DIR, "person_1_best_snapshot.jpg"))
    except Exception as e:
        print(f"[AI Pipeline] Edge copy warning: {e}")

    metadata = {
        "status": "success",
        "mode": "548-D" if gait_valid else "544-D_FALLBACK",
        "dimensions": int(master_vec.shape[0]),
        "geo_dimensions": int(master_geo.shape[0]),
        "app_dimensions": int(master_app.shape[0]),
        "gait_dimensions": 4 if gait_valid else 0,
        "gait_valid": bool(gait_valid),
        "geo_quality": round(avg_geo_quality, 3),
        "viewpoint": dominant_view,
        "frames_sampled": len(app_vectors),
        "stability_score": round(avg_stability * 100, 2),
        "sample_vector": [round(float(x), 4) for x in master_vec[:10]],
        "npy_filename": vec_filename,
        "snapshot_filename": "best_snapshot.jpg",
    }

    with open(json_path, "w") as f:
        json.dump(metadata, f, indent=4)

    # Copy updated JSON after writing it
    try:
        shutil.copy(json_path, os.path.join(EDGE_NODE_DIR, "person_1_target_profile.json"))
    except Exception:
        pass

    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    result = extract_target_profile(args.video_path, args.output_dir)
    print(json.dumps(result, indent=2))