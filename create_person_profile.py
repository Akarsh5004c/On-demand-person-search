from pathlib import Path
import json
import cv2
import numpy as np
from ultralytics import YOLO
from src.features import compute_geometric_ratios, AppearanceExtractor

SRC_DIR = Path(__file__).resolve().parent / "src"
TRACKER_CONFIG = SRC_DIR / "custom_bytetrack.yaml"

def is_complete_look(keypoints_xy, confidences, bbox_area, min_area=3500, min_conf=0.45):
    """Quality Gate: Ensures core skeletal joints are visible before sampling."""
    if bbox_area < min_area or keypoints_xy is None or len(keypoints_xy) < 17 or confidences is None:
        return False
    critical_joints = [5, 6, 11, 12, 13, 14, 15, 16]
    valid_joints = sum(1 for idx in critical_joints if confidences[idx] >= min_conf)
    return valid_joints >= 6

def run_profile_generator(video_path="src/test1.mp4", target_frames=30):
    video_file = Path(video_path)
    if not video_file.exists():
        video_file = Path("test1.mp4")

    detector = YOLO("yolov8s.pt")
    pose_model = YOLO("yolov8s-pose.pt")
    extractor = AppearanceExtractor()

    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        print(f"Error: Unable to open {video_file}")
        return

    capturing = False
    locked_id = None
    
    # Storage buffers for the 30-frame sequence
    app_vectors = []
    geo_vectors = []
    frame_crops = []
    frame_scores = []
    frame_indices = []

    print("\nScanning feed for target subject (waiting for quality gate)...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        h, w = frame.shape[:2]

        results = detector.track(
            frame,
            persist=True,
            classes=[0],
            tracker=str(TRACKER_CONFIG),
            conf=0.35,
            iou=0.5,
            imgsz=960,
            verbose=False
        )

        boxes = results[0].boxes
        if boxes is not None and boxes.id is not None:
            track_ids = boxes.id.int().cpu().tolist()
            coords = boxes.xyxy.int().cpu().tolist()

            for trk_id, (x1, y1, x2, y2) in zip(track_ids, coords):
                x1_c, y1_c = max(0, x1 - 10), max(0, y1 - 10)
                x2_c, y2_c = min(w, x2 + 10), min(h, y2 + 10)
                crop = frame[y1_c:y2_c, x1_c:x2_c]
                area = (x2 - x1) * (y2 - y1)

                if crop.size == 0:
                    continue

                pose_res = pose_model(crop, conf=0.25, verbose=False)
                has_kp = (
                    pose_res[0].keypoints is not None
                    and len(pose_res[0].keypoints.xy) > 0
                    and len(pose_res[0].keypoints.xy[0]) > 0
                )

                kp_xy = pose_res[0].keypoints.xy[0].cpu().numpy() if has_kp else None
                kp_conf = pose_res[0].keypoints.conf[0].cpu().numpy() if (has_kp and pose_res[0].keypoints.conf is not None) else None

                # Trigger Quality Gate
                if not capturing:
                    if is_complete_look(kp_xy, kp_conf, area):
                        capturing = True
                        locked_id = trk_id
                        print(f"\n[✓] Quality Gate Passed at Frame {frame_idx} for Person ID {locked_id}")
                        print(f"Sampling {target_frames} consecutive frames for vector profile...")

                # Record sequence for locked Person ID
                if capturing and trk_id == locked_id:
                    app_vec = extractor.extract(crop)
                    geo_vec = compute_geometric_ratios(kp_xy) if kp_xy is not None else np.zeros(32, dtype=np.float32)
                    
                    # Quality score for selecting the best photo: mean keypoint conf * normalized area
                    mean_kp_conf = float(np.mean(kp_conf)) if kp_conf is not None else 0.0
                    frame_quality = mean_kp_conf * area

                    app_vectors.append(app_vec)
                    geo_vectors.append(geo_vec)
                    frame_crops.append(crop.copy())
                    frame_scores.append(frame_quality)
                    frame_indices.append(frame_idx)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, f"PROFILE CAPTURE: {len(app_vectors)}/{target_frames}",
                                (x1, max(25, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

        cv2.imshow("Profile Generator", frame)
        if cv2.waitKey(1) & 0xFF == ord('q') or len(app_vectors) >= target_frames:
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(app_vectors) < 5:
        print("Error: Could not gather enough frames to build a profile.")
        return

    # --- MATHEMATICAL STABILITY VERIFICATION ---
    app_mat = np.array(app_vectors)  # Shape: (N, 512)
    
    # Compute Pairwise Cosine Similarity matrix across all captured frames
    # (Since vectors are L2-normalized, pairwise similarity is matrix multiplication)
    similarity_matrix = np.dot(app_mat, app_mat.T)
    mean_stability = float(np.mean(similarity_matrix))
    min_stability = float(np.min(similarity_matrix))

    print("\n" + "=" * 65)
    print("TEMPORAL VECTOR STABILITY VERIFICATION REPORT")
    print("=" * 65)
    print(f"Captured Frames       : {len(app_vectors)}")
    print(f"Average Similarity    : {mean_stability * 100:.2f}% (Target >= 88%)")
    print(f"Worst-Case Similarity : {min_stability * 100:.2f}%")
    if mean_stability >= 0.85:
        print("Verdict               : STABLE (Feature extraction invariant over time)")
    else:
        print("Verdict               : UNSTABLE (Check lighting or occlusion)")
    print("=" * 65)

    # --- BEST PHOTO & MASTER FUSED VECTOR EXPORT ---
    best_idx = int(np.argmax(frame_scores))
    best_frame_num = frame_indices[best_idx]
    best_image = frame_crops[best_idx]

    # Save highest quality photo crop
    image_filename = f"person_{locked_id}_best_snapshot.jpg"
    cv2.imwrite(image_filename, best_image)
    print(f"\n[✓] Saved best visible photo to: {image_filename} (from Frame {best_frame_num})")

    # Construct Master Fused 544-dim Vector (Mean-pooled over stable frames)
    master_app = np.mean(app_vectors, axis=0)
    master_app = master_app / (np.linalg.norm(master_app) + 1e-6)  # Re-normalize

    master_geo = np.mean(geo_vectors, axis=0)
    
    # 544-dim fused vector: [32-dim Geo, 512-dim App]
    master_fused_vector = np.concatenate([master_geo, master_app])

    # Save JSON profile
    profile_data = {
        "person_id": int(locked_id),
        "source_frame": int(best_frame_num),
        "total_frames_sampled": len(app_vectors),
        "mean_cosine_stability": round(mean_stability, 4),
        "best_snapshot_file": image_filename,
        "vector_dimensions": {
            "geometric": 32,
            "appearance": 512,
            "fused_total": len(master_fused_vector)
        },
        "master_geometric_vector": [round(float(v), 5) for v in master_geo],
        "master_appearance_vector": [round(float(v), 5) for v in master_app],
        "fused_identity_vector_544d": [round(float(v), 5) for v in master_fused_vector]
    }

    json_filename = f"person_{locked_id}_target_profile.json"
    with open(json_filename, "w") as f:
        json.dump(profile_data, f, indent=2)

    np.save(f"person_{locked_id}_vector_544d.npy", master_fused_vector)

    print(f"[✓] Saved target profile JSON to: {json_filename}")
    print(f"[✓] Saved target binary vector to: person_{locked_id}_vector_544d.npy\n")

if __name__ == "__main__":
    run_profile_generator()