import cv2
import numpy as np
import os
import time
from pathlib import Path

# Camera calibration

calib_path = Path(__file__).parent / "calib.npz"

calib = np.load(calib_path)

K = calib["K"]
dist = calib["dist"]

# Marker configuration

MARKER_SIZE = 0.066

MARKERS = {
    0: "tagged_book",
    2: "tagged_box"
}

dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

detector = cv2.aruco.ArucoDetector(
    dictionary,
    cv2.aruco.DetectorParameters()
)

# 3D marker corners in metres

half = MARKER_SIZE / 2

object_points = np.array([
    [-half,  half, 0],
    [ half,  half, 0],
    [ half, -half, 0],
    [-half, -half, 0]
], dtype=np.float32)

# Screenshot folder

save_dir = os.path.expanduser(
    "~/dataset/aruco_tests"
)

os.makedirs(save_dir, exist_ok=True)

saved_count = 0

# Open USB camera

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 15)

if not cap.isOpened():
    raise SystemExit("Could not open camera")

print("ArUco pose estimation started")
print("SPACE = Save screenshot")
print("Q = Quit")
print(f"Screenshots saved in: {save_dir}")

# Main loop

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Failed to read camera")
            break

        if frame.shape[:2] != (480, 640):
            raise SystemExit(
                "Incorrect camera resolution"
            )

        gray = cv2.cvtColor(
            frame, cv2.COLOR_BGR2GRAY
        )

        corners, ids, rejected = detector.detectMarkers(
            gray
        )

        detected_count = 0
        pose_results = []

        if ids is not None:

            for i, marker_id in enumerate(ids.flatten()):

                # Ignore unwanted markers
                if marker_id not in MARKERS:
                    continue

                image_points = corners[i].reshape(4, 2)

                # Estimate 3D pose
                success, rvec, tvec = cv2.solvePnP(
                    object_points,
                    image_points,
                    K,
                    dist,
                    flags=cv2.SOLVEPNP_IPPE_SQUARE
                )

                if not success:
                    continue

                x, y, z = tvec.flatten()

                if z <= 0:
                    continue

                detected_count += 1

                name = MARKERS[marker_id]

                # Draw marker boundary and ID
                cv2.aruco.drawDetectedMarkers(
                    frame,
                    [corners[i]],
                    np.array(
                        [[marker_id]],
                        dtype=np.int32
                    )
                )

                # Draw orientation axes
                cv2.drawFrameAxes(
                    frame,
                    K,
                    dist,
                    rvec,
                    tvec,
                    0.033,
                    2
                )

                # Text position
                px, py = image_points[0].astype(int)

                px = max(5, min(px, 350))
                py = max(110, py)

                label = (
                    f"X:{x*100:.1f} "
                    f"Y:{y*100:.1f} "
                    f"Z:{z*100:.1f} cm"
                )

                cv2.putText(
                    frame,
                    f"{name} | ID:{marker_id}",
                    (px, py - 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    label,
                    (px, py - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )

                pose_results.append(
                    f"ID {marker_id} | {name} | {label}"
                )

        # Display information

        cv2.putText(
            frame,
            f"Markers detected: {detected_count}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Screenshots saved: {saved_count}",
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "SPACE: Save | Q: Quit",
            (10, 460),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "ArUco Pose Estimation",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        # SPACEBAR - Save screenshot

        if key == 32:

            filename = os.path.join(
                save_dir,
                f"aruco_{time.time_ns()}.jpg"
            )

            if cv2.imwrite(filename, frame):

                saved_count += 1

                print(
                    f"\nScreenshot {saved_count} saved:"
                )
                print(filename)

                for result in pose_results:
                    print(result)

            else:
                print("Failed to save screenshot")

        # Q - Quit
        elif key == ord("q"):
            break

finally:

    cap.release()
    cv2.destroyAllWindows()

print("\nTest finished")
print(f"Screenshots saved: {saved_count}")
print(f"Folder: {save_dir}")