import cv2
import os
import time
import argparse

# Command-line arguments
p = argparse.ArgumentParser()
p.add_argument("--device", type=int, default=0)
p.add_argument("--count", type=int, default=25)
p.add_argument("--cols", type=int, default=9)
p.add_argument("--rows", type=int, default=6)
args = p.parse_args()

# Camera settings
WIDTH = 640
HEIGHT = 480
PATTERN = (args.cols, args.rows)

# Create output directory
folder = os.path.expanduser("~/dataset/calib")
os.makedirs(folder, exist_ok=True)

# Open USB camera
cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

if not cap.isOpened():
    raise SystemExit("Cannot open camera")

count = 0

print("SPACE = Capture image")
print("Q = Quit")

try:
    while count < args.count:

        # Read live camera frame
        ret, frame = cap.read()

        if not ret:
            print("Cannot read camera frame")
            break

        if frame.shape[:2] != (HEIGHT, WIDTH):
            print("Incorrect camera resolution")
            break

        # Keep the original image unchanged
        preview = frame.copy()

        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect chessboard corners
        found, corners = cv2.findChessboardCorners(
            gray,
            PATTERN,
            cv2.CALIB_CB_ADAPTIVE_THRESH
            | cv2.CALIB_CB_NORMALIZE_IMAGE
            | cv2.CALIB_CB_FAST_CHECK
        )

        if found:
            cv2.drawChessboardCorners(
                preview, PATTERN, corners, found
            )

            status = "Chessboard detected"
            color = (0, 255, 0)

        else:
            status = "Chessboard NOT detected"
            color = (0, 0, 255)

        # Display detection status
        cv2.putText(
            preview, status,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, color, 2
        )

        # Display image counter
        cv2.putText(
            preview,
            f"Images saved: {count}/{args.count}",
            (10, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 2
        )

        # Display keyboard controls
        cv2.putText(
            preview,
            "SPACE: Capture | Q: Quit",
            (10, 460),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 2
        )

        # Show live camera
        cv2.imshow("Camera Calibration", preview)

        key = cv2.waitKey(1) & 0xFF

        # Spacebar pressed
        if key == 32:

            if found:
                filename = os.path.join(
                    folder,
                    f"calib_{time.time_ns()}_{count:03d}.jpg"
                )

                # Save original image without overlays
                if cv2.imwrite(filename, frame):
                    count += 1
                    print(f"Saved {count}/{args.count}: {filename}")
                else:
                    print("Failed to save image")

            else:
                print("Cannot save: chessboard not detected")

        # Q pressed
        elif key == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()

print(f"Capture finished. {count} images saved.")
print(f"Folder: {folder}")