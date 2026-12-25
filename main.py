"""
Drone Landing Zone Suitability — Computer Vision Demonstration
--------------------------------------------------------------
A classroom prototype that proposes a visually simple candidate region
from an image or video, flags some detected objects, and displays a
GREEN candidate / RED no-candidate result.

IMPORTANT:
- This is an educational visual-assessment prototype, NOT a flight-safety system.
- It cannot reliably assess slope, ground strength, wind, hidden hazards,
  power lines, landing gear clearance, or true physical landing suitability.
- A green box means only that a region passed the prototype's visual rules.
"""

from pathlib import Path
import time
import cv2
import numpy as np
from ultralytics import YOLO

# -------------------- CONFIGURATION --------------------

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_NAME = "yolov8n.pt"  # Downloads automatically the first time if needed
YOLO_CONFIDENCE = 0.30

# These are demo heuristics, NOT safety standards.
WINDOW_FRACTIONS = (0.28, 0.36, 0.44)
MIN_AREA_RATIO = 0.06
MAX_EDGE_DENSITY = 0.16
MAX_WATER_RATIO = 0.18

# Common COCO classes that should make an overlapping candidate invalid.
# The model will not detect every real-world hazard.
HAZARD_NAMES = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant",
    "bear", "zebra", "giraffe", "backpack", "umbrella", "chair", "couch",
    "potted plant", "dining table", "tv", "laptop", "refrigerator"
}

# -------------------- VISUAL HELPERS --------------------

GREEN = (40, 230, 70)       # OpenCV uses BGR
RED = (40, 40, 240)
ORANGE = (0, 165, 255)
WHITE = (245, 245, 245)
DARK = (28, 32, 40)
CYAN = (230, 220, 80)


def resize_for_demo(frame, max_dimension=1100):
    """Resize large frames while preserving their aspect ratio."""
    h, w = frame.shape[:2]
    largest = max(h, w)
    if largest <= max_dimension:
        return frame
    scale = max_dimension / largest
    return cv2.resize(
        frame, (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_AREA
    )


def intersection_over_union(box_a, box_b):
    """Calculate IoU between boxes in (x1, y1, x2, y2) format."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    intersection = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def detect_objects(frame, model):
    """Run YOLO and return detected boxes with names and confidences."""
    detections = []
    result = model.predict(
        source=frame,
        conf=YOLO_CONFIDENCE,
        verbose=False
    )[0]

    if result.boxes is None:
        return detections

    for box in result.boxes:
        class_id = int(box.cls[0].item())
        name = model.names.get(class_id, str(class_id))
        confidence = float(box.conf[0].item())
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        detections.append({
            "box": (x1, y1, x2, y2),
            "name": name,
            "confidence": confidence,
            "is_hazard": name in HAZARD_NAMES
        })
    return detections


def make_water_mask(frame):
    """
    Rough blue/cyan color filter. It is not semantic water detection and
    can confuse sky, shadows, roofs, or water with other colors.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([80, 35, 35], dtype=np.uint8)
    upper = np.array([130, 255, 255], dtype=np.uint8)
    return cv2.inRange(hsv, lower, upper)


def find_candidate(frame, detections):
    """
    Generate multiple square windows and rank them by edge density.
    Reject candidates with too much blue/cyan color or overlapping detected
    hazard objects. Returns (best_candidate, debug_edges, debug_info).
    """
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    water_mask = make_water_mask(frame)

    # Expand edge areas a little so candidates avoid some boundaries.
    kernel = np.ones((3, 3), np.uint8)
    dilated_edges = cv2.dilate(edges, kernel, iterations=1)

    hazard_boxes = [
        item["box"] for item in detections if item["is_hazard"]
    ]

    short_side = min(h, w)
    candidate_sizes = sorted({
        max(24, int(short_side * fraction))
        for fraction in WINDOW_FRACTIONS
        if int(short_side * fraction) <= short_side
    })

    candidates = []
    total_windows = 0

    for size in candidate_sizes:
        step = max(1, size // 4)
        for y in range(0, h - size + 1, step):
            for x in range(0, w - size + 1, step):
                total_windows += 1
                box = (x, y, x + size, y + size)

                # Reject if a YOLO-detected hazard overlaps the candidate.
                # IoU alone can miss partial overlap, so use intersection ratio.
                candidate_area = size * size
                overlaps_hazard = False
                for hx1, hy1, hx2, hy2 in hazard_boxes:
                    ix1, iy1 = max(x, hx1), max(y, hy1)
                    ix2, iy2 = min(x + size, hx2), min(y + size, hy2)
                    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                    if inter / candidate_area > 0.015:
                        overlaps_hazard = True
                        break
                if overlaps_hazard:
                    continue

                edge_roi = dilated_edges[y:y + size, x:x + size]
                water_roi = water_mask[y:y + size, x:x + size]
                edge_density = float(np.mean(edge_roi > 0))
                water_ratio = float(np.mean(water_roi > 0))
                area_ratio = candidate_area / float(h * w)

                if area_ratio < MIN_AREA_RATIO:
                    continue
                if water_ratio > MAX_WATER_RATIO:
                    continue
                if edge_density > MAX_EDGE_DENSITY:
                    continue

                # A lower score means fewer edges and less blue/cyan content.
                # Area is included as a mild preference for larger candidates.
                score = edge_density + (0.8 * water_ratio) - (0.03 * area_ratio)
                candidates.append({
                    "box": box,
                    "score": score,
                    "edge_density": edge_density,
                    "water_ratio": water_ratio,
                    "area_ratio": area_ratio
                })

    best = min(candidates, key=lambda item: item["score"]) if candidates else None
    debug_info = {
        "candidate_count": len(candidates),
        "windows_checked": total_windows,
        "hazard_count": len(hazard_boxes)
    }
    return best, edges, debug_info


def draw_dashboard(frame, detections, best, debug_info, elapsed_ms):
    """Draw detection boxes, the candidate rectangle, and a readable banner."""
    output = frame.copy()
    h, w = output.shape[:2]
    banner_h = 86
    banner = np.full((banner_h, w, 3), DARK, dtype=np.uint8)

    if best is not None:
        status = "VISUAL CANDIDATE - MANUAL REVIEW REQUIRED"
        status_color = GREEN
        x1, y1, x2, y2 = best["box"]
        cv2.rectangle(output, (x1, y1), (x2, y2), GREEN, 3)
        cv2.putText(
            output, "Candidate region", (x1, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREEN, 2, cv2.LINE_AA
        )
        metrics = (
            f"Edge density: {best['edge_density']:.3f} | "
            f"Blue/cyan ratio: {best['water_ratio']:.3f} | "
            f"Area ratio: {best['area_ratio']:.3f}"
        )
    else:
        status = "NO CANDIDATE PASSED - REVIEW REQUIRED"
        status_color = RED
        metrics = "No region passed the current visual filters."

    # Draw object detections; orange = detected hazard class, cyan = other class.
    for item in detections:
        x1, y1, x2, y2 = item["box"]
        color = ORANGE if item["is_hazard"] else CYAN
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        text = f"{item['name']} {item['confidence']:.2f}"
        cv2.putText(
            output, text, (x1, max(18, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA
        )

    cv2.putText(
        banner, "DRONE LANDING ZONE ANALYZER",
        (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.72, WHITE, 2, cv2.LINE_AA
    )
    cv2.putText(
        banner, status, (16, 57),
        cv2.FONT_HERSHEY_SIMPLEX, 0.52, status_color, 2, cv2.LINE_AA
    )
    output = np.vstack([banner, output])

    # Add metrics in a footer.
    footer = np.full((36, w, 3), DARK, dtype=np.uint8)
    footer_text = (
        f"{metrics} | YOLO hazards: {debug_info['hazard_count']} | "
        f"Time: {elapsed_ms:.0f} ms"
    )
    cv2.putText(
        footer, footer_text[:150], (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX, 0.43, WHITE, 1, cv2.LINE_AA
    )
    output = np.vstack([output, footer])
    return output


def process_frame(frame, model):
    """Analyze one frame and return the annotated frame and details."""
    start = time.perf_counter()
    frame = resize_for_demo(frame)
    detections = detect_objects(frame, model)
    best, edges, debug_info = find_candidate(frame, detections)
    elapsed_ms = (time.perf_counter() - start) * 1000
    output = draw_dashboard(frame, detections, best, debug_info, elapsed_ms)
    return output, edges, best


def choose_file():
    """Open a native file picker for image or video input."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        file_path = filedialog.askopenfilename(
            title="Choose a land image or video",
            filetypes=[
                ("Images and videos", "*.jpg *.jpeg *.png *.bmp *.mp4 *.avi *.mov *.mkv"),
                ("Images", "*.jpg *.jpeg *.png *.bmp"),
                ("Videos", "*.mp4 *.avi *.mov *.mkv"),
                ("All files", "*.*")
            ]
        )
        root.destroy()
        return file_path
    except Exception as exc:
        print("File picker unavailable:", exc)
        return input("Enter the full path to your image/video: ").strip().strip('"')


def is_video_file(path):
    return Path(path).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v"}


def run_image(path, model):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not read image: {path}")

    output, edges, best = process_frame(image, model)
    output_path = OUTPUT_DIR / f"{Path(path).stem}_landing_analysis.jpg"
    cv2.imwrite(str(output_path), output)

    cv2.imshow("Drone Landing Zone Analyzer - Image", output)
    cv2.imshow("Diagnostic - Canny Edges", edges)
    print(f"\nSaved annotated result: {output_path.resolve()}")
    print("Press any key while an image window is selected to close it.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_video(path, model):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, 1100 / max(width, height))
    out_width = max(1, int(width * scale))
    out_height = max(1, int(height * scale))

    output_path = OUTPUT_DIR / f"{Path(path).stem}_landing_analysis.mp4"
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (out_width, out_height + 86 + 36)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create output video. Check codec/path.")

    print("\nProcessing video. Press Q in the video window to stop early.")
    frame_number = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        output, edges, best = process_frame(frame, model)
        # Ensure output dimensions remain fixed for VideoWriter.
        expected_size = (out_width, out_height + 86 + 36)
        if (output.shape[1], output.shape[0]) != expected_size:
            output = cv2.resize(output, expected_size)

        writer.write(output)
        frame_number += 1
        cv2.imshow("Drone Landing Zone Analyzer - Video", output)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"Processed frames: {frame_number}")
    print(f"Saved annotated video: {output_path.resolve()}")


def main():
    print("=" * 58)
    print("       DRONE LANDING ZONE COMPUTER VISION DEMO")
    print("=" * 58)
    print("Choose a land image or recorded video in the file dialog.")
    print("The YOLO model may download weights the first time.")
    print("This is a classroom prototype, not flight-safety software.\n")

    selected = choose_file()
    if not selected:
        print("No file selected. Exiting.")
        return

    print("Loading YOLO model:", MODEL_NAME)
    model = YOLO(MODEL_NAME)
    print("Model loaded.")

    if is_video_file(selected):
        run_video(selected, model)
    else:
        run_image(selected, model)


if __name__ == "__main__":
    main()
