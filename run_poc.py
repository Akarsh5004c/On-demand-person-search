from pathlib import Path
import csv
import cv2
import numpy as np
from ultralytics import YOLO
from src.features import compute_geometric_ratios, AppearanceExtractor

SRC_DIR = Path(__file__).resolve().parent / "src"
TRACKER_CONFIG = SRC_DIR / "custom_bytetrack.yaml"

def main():
    print("Initializing 30% PoC Perception Pipeline...")
    detector = YOLO("yolov8s.pt")
    pose_model = YOLO("yolov8s-pose.pt")
    appearance_extractor = AppearanceExtractor()

    # Search for video in src/ or the root project folder
    video_path = SRC_DIR / "test1.mp4"
    if not video_path.exists():
        video_path = Path("test1.mp4")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Unable to open video source at {video_path}")
        return

    log_file = "30_percent_log.csv"
    with open(log_file, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Frame", "TrackID", "BBox_Area", "Geo_Dim", "App_Dim", "Geo_Sample", "App_Sample"])

        print(f"Running pipeline. Logging vectors to {log_file}. Press 'q' to stop.")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            h, w = frame.shape[:2]

            # M1: Person Detection & Persistent Tracking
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

                for track_id, (x1, y1, x2, y2) in zip(track_ids, coords):
                    # Add small padding for pose estimation keypoint boundary stability
                    pad = 10
                    x1_c, y1_c = max(0, x1 - pad), max(0, y1 - pad)
                    x2_c, y2_c = min(w, x2 + pad), min(h, y2 + pad)
                    crop = frame[y1_c:y2_c, x1_c:x2_c]
                    if crop.size == 0:
                        continue

                    # M3: 512-dim Appearance Vector
                    app_vec = appearance_extractor.extract(crop)

                    # M2 & M4: 17 Keypoints -> 32-dim Geometric Vector
                    pose_res = pose_model(crop, conf=0.25, verbose=False)
                    
                    # Safe validation: check if keypoints tensor actually detected at least one pose
                    if (
                        pose_res[0].keypoints is not None 
                        and len(pose_res[0].keypoints.xy) > 0 
                        and len(pose_res[0].keypoints.xy[0]) > 0
                    ):
                        kp = pose_res[0].keypoints.xy[0].cpu().numpy()
                        geo_vec = compute_geometric_ratios(kp)
                    else:
                        geo_vec = np.zeros(32, dtype=np.float32)

                    # Write vector metadata to local log
                    writer.writerow([
                        frame_idx,
                        track_id,
                        (x2 - x1) * (y2 - y1),
                        len(geo_vec),
                        len(app_vec),
                        round(float(geo_vec[0]), 4),
                        round(float(app_vec[0]), 4)
                    ])

                    # Render UI bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f"ID: {track_id} | Geo: 32d | App: 512d",
                        (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2
                    )

            cv2.imshow("30% PoC: M1-M4 Pipeline", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nExecution finished successfully. Output saved to {log_file}")

if __name__ == "__main__":
    main()