import cv2
import os
import time
import argparse

# Command-line arguments
parser = argparse.ArgumentParser()

parser.add_argument("--name", required=True)
parser.add_argument("--count", type=int, default=100)
parser.add_argument("--device", type=int, default=0)

args = parser.parse_args()

# Create dataset folder
folder = os.path.expanduser(f"~/dataset/{args.name}")
os.makedirs(folder, exist_ok=True)

# Open USB camera
cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise SystemExit("Could not open camera")

# Count existing images
existing = len([
    f for f in os.listdir(folder)
    if f.endswith(".jpg")
])

captured = 0

print(f"Dataset: {args.name}")
print(f"Existing images: {existing}")
print(f"New images required: {args.count}")
print("SPACE = capture image")
print("Q = quit")

try:
    while captured < args.count:

        ret, frame = cap.read()

        if not ret:
            print("Failed to read camera frame")
            break

        # Copy frame for live preview
        preview = frame.copy()

        # Display dataset name
        cv2.putText(
            preview,
            f"Dataset: {args.name}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Display session counter
        cv2.putText(
            preview,
            f"Captured: {captured}/{args.count}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Display total images
        cv2.putText(
            preview,
            f"Total: {existing + captured}",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Display controls
        cv2.putText(
            preview,
            "SPACE: Capture | Q: Quit",
            (10, 460),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow("Dataset Capture", preview)

        key = cv2.waitKey(1) & 0xFF

        # Capture image using spacebar
        if key == 32:

            filename = os.path.join(
                folder,
                f"{args.name}_{time.time_ns()}.jpg"
            )

            if cv2.imwrite(filename, frame):
                captured += 1
                print(f"[{captured}/{args.count}] Saved: {filename}")
            else:
                print("Failed to save image")

        # Quit using Q
        elif key == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()

print("\nCapture finished")
print(f"New images: {captured}")
print(f"Total images: {existing + captured}")
print(f"Saved in: {folder}")