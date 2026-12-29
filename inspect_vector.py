from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from src.features import compute_geometric_ratios, AppearanceExtractor

# Dynamic directory resolution
SRC_DIR = Path(__file__).resolve().parent / "src"
TRACKER_CONFIG = SRC_DIR / "custom_bytetrack.yaml"

def is_complete_look(keypoints_xy, confidences, bbox_area, min_area=3500, min_conf=0.45):
    """
    Quality Gate: Validates if the detection presents a complete, unoccluded view.
    Checks bounding box area and visibility of core skeletal joints:
    Shoulders (5, 6), Hips (11, 12), Knees (13, 14), and Ankles (15, 16).
    """
    if bbox_area < min_area:
        return False

    if keypoints_xy is None or len(keypoints_xy) < 17 or confidences is None:
        return False

    # Core keypoint indices in COCO format
    critical_joints = [5, 6, 11, 12, 13, 14, 15, 16]
    valid_joints = sum(1 for idx in critical_joints if confidences[idx] >= min_conf)

    # Requires at least 6 of the 8 critical torso/limb joints visible
    return valid_joints >= 6

def main():
    video_path = SRC_DIR / "test1.mp4"
    if not video_path.exists():
        video_path = Path("test1.mp4")

    detector = YOLO("yolov8s.pt")
    pose_model = YOLO("yolov8s-pose.pt")
    appearance_extractor = AppearanceExtractor()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Unable to open video at {video_path}")
        return

    # Configuration for continuous 30-frame capture
    TARGET_CAPTURE_FRAMES = 30
    capturing = False
    locked_track_id = None
    frames_recorded = 0

    # Ensure full arrays are printed to the terminal without truncation
    np.set_printoptions(threshold=np.inf, precision=4, suppress=True, linewidth=100)

    print("================================================================================")
    print("SEARCHING FOR COMPLETE PERSON VIEW (QUALITY GATE ACTIVE)...")
    print("================================================================================")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("\nEnd of video reached.")
            break

        frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        h, w = frame.shape[:2]

        # M1: Person Detection and ByteTrack Association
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
                # Apply 10px boundary margin for keypoint stability
                x1_c, y1_c = max(0, x1 - 10), max(0, y1 - 10)
                x2_c, y2_c = min(w, x2 + 10), min(h, y2 + 10)
                crop = frame[y1_c:y2_c, x1_c:x2_c]
                bbox_area = (x2 - x1) * (y2 - y1)

                if crop.size == 0:
                    continue

                # Run YOLO-Pose to evaluate skeletal joints
                pose_res = pose_model(crop, conf=0.25, verbose=False)
                has_keypoints = (
                    pose_res[0].keypoints is not None
                    and len(pose_res[0].keypoints.xy) > 0
                    and len(pose_res[0].keypoints.xy[0]) > 0
                )

                kp_xy = pose_res[0].keypoints.xy[0].cpu().numpy() if has_keypoints else None
                kp_conf = pose_res[0].keypoints.conf[0].cpu().numpy() if (has_keypoints and pose_res[0].keypoints.conf is not None) else None

                # 1. TRIGGER CHECK: Check for "Complete Look" if not yet recording
                if not capturing:
                    if is_complete_look(kp_xy, kp_conf, bbox_area):
                        capturing = True
                        locked_track_id = trk_id
                        frames_recorded = 0
                        print(f"\n[!] QUALITY GATE PASSED at Frame {frame_idx} for Track ID {locked_track_id}")
                        print(f"[!] Beginning continuous 30-frame vector extraction...\n")

                # 2. EXTRACTION & PRINTING: Capture 30 continuous frames for locked Track ID
                if capturing and trk_id == locked_track_id:
                    frames_recorded += 1

                    # M4: 32-dim Geometric Vector
                    geo_vec = compute_geometric_ratios(kp_xy) if kp_xy is not None else np.zeros(32, dtype=np.float32)

                    # M3: 512-dim Appearance Vector
                    app_vec = appearance_extractor.extract(crop)

                    # Print both vectors completely to the terminal
                    print(f"================================================================================")
                    print(f"FRAME {frame_idx:04d} | RECORDING [{frames_recorded:02d}/{TARGET_CAPTURE_FRAMES}] | TRACK ID: {locked_track_id}")
                    print(f"BBox: [{x1}, {y1}, {x2}, {y2}] | Area: {bbox_area} px | App L2-Norm: {np.linalg.norm(app_vec):.4f}")
                    print(f"--------------------------------------------------------------------------------")
                    print(f"--- 32-DIM GEOMETRIC BONE RATIO VECTOR (M4) ---")
                    print(f"Shape: {geo_vec.shape}")
                    print(geo_vec)
                    print(f"\n--- 512-DIM OSNet APPEARANCE EMBEDDING VECTOR (M3) ---")
                    print(f"Shape: {app_vec.shape}")
                    print(app_vec)
                    print(f"================================================================================\n")

                    # Draw visual recording indicator
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    label = f"RECORDING ID {trk_id}: [{frames_recorded}/{TARGET_CAPTURE_FRAMES}]"
                    cv2.putText(frame, label, (x1, max(25, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
                else:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"ID: {trk_id}", (x1, max(20, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # On-screen HUD status
        hud_text = f"Frames Captured: {frames_recorded}/{TARGET_CAPTURE_FRAMES}" if capturing else "Status: Waiting for complete look..."
        hud_color = (0, 0, 255) if capturing else (0, 255, 255)
        cv2.putText(frame, f"Frame: {frame_idx:04d} | {hud_text}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, hud_color, 2)

        cv2.imshow("Continuous Vector Inspection", frame)
        
        # Paced delay so terminal logs and frames can be observed
        delay = 80 if capturing else 25
        if cv2.waitKey(delay) & 0xFF == ord('q'):
            break

        # Stop once continuous 30-frame capture completes
        if frames_recorded >= TARGET_CAPTURE_FRAMES:
            print(f"[✓] Successfully captured and logged {TARGET_CAPTURE_FRAMES} continuous frames for Track ID {locked_track_id}.")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()