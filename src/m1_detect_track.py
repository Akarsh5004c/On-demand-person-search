from pathlib import Path
import cv2
from ultralytics import YOLO

# Resolve directory locations dynamically
SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
TRACKER_CONFIG = SRC_DIR / "custom_bytetrack.yaml"

def find_video_file(filename="test1.mp4"):
    """Locates the video in src/ or the project root directory."""
    candidates = [
        SRC_DIR / filename,
        ROOT_DIR / filename,
        Path(filename)
    ]
    for path in candidates:
        if path.exists():
            return path
    return None

def run_tracking(video_path=None):
    if not TRACKER_CONFIG.exists():
        print(f"Error: Tracker config not found at {TRACKER_CONFIG}")
        return

    # Automatically find test1.mp4 if no valid path provided
    if video_path is None or not Path(video_path).exists():
        resolved_video = find_video_file("test1.mp4")
        if resolved_video is None:
            print("Error: Could not find 'test1.mp4' in 'src/' or project root.")
            return
        video_path = resolved_video

    print(f"Loading video from: {video_path}")
    model = YOLO("yolov8s.pt")
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Error: Cannot open {video_path}")
        return

    print("Starting M1: Detection & Tracking. Press 'q' to quit.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(
            frame,
            persist=True,
            classes=[0],
            tracker=str(TRACKER_CONFIG),
            conf=0.30,
            iou=0.5,
            imgsz=960,
            verbose=False
        )

        annotated_frame = results[0].plot() if results[0].boxes else frame

        cv2.imshow("M1 Tracking", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_tracking()