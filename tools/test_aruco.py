import cv2

# ArUco dictionaries to test
dictionary_names = [
    "DICT_4X4_50",
    "DICT_4X4_100",
    "DICT_4X4_250",
    "DICT_4X4_1000",
    "DICT_5X5_50",
    "DICT_5X5_100",
    "DICT_5X5_250",
    "DICT_5X5_1000",
    "DICT_6X6_50",
    "DICT_6X6_100",
    "DICT_6X6_250",
    "DICT_6X6_1000",
    "DICT_7X7_50",
    "DICT_7X7_100",
    "DICT_7X7_250",
    "DICT_7X7_1000",
    "DICT_ARUCO_ORIGINAL"
]

# Create ArUco detectors
detectors = {}

for name in dictionary_names:
    dictionary = cv2.aruco.getPredefinedDictionary(
        getattr(cv2.aruco, name)
    )

    detectors[name] = cv2.aruco.ArucoDetector(
        dictionary,
        cv2.aruco.DetectorParameters()
    )

# Open USB camera
cap = cv2.VideoCapture(0, cv2.CAP_V4L2)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise SystemExit("Could not open camera")

previous_results = None

print("Show your ArUco markers to the camera.")
print("Press Q to quit.")

try:
    while True:

        ret, frame = cap.read()

        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        results = []
        drawn = False

        for name, detector in detectors.items():

            corners, ids, rejected = detector.detectMarkers(gray)

            if ids is not None:

                results.append(
                    (name, ids.flatten().tolist())
                )

                if not drawn:
                    cv2.aruco.drawDetectedMarkers(
                        frame, corners, ids
                    )
                    drawn = True

        if results != previous_results:

            if results:
                print("\nDetected markers:")

                for name, ids in results:
                    print(f"{name}: IDs {ids}")

            previous_results = results

        cv2.putText(
            frame,
            "Marker detected" if results else "Searching...",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0) if results else (0, 0, 255),
            2
        )

        cv2.imshow("ArUco Detection Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()