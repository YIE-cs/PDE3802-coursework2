# PDE3802 – coursework2- 3D Object Detection and Pose Estimation

## 1. Project Overview

This project was developed for PDE3802 – Artificial Intelligence in Robotics, Assessment 2, by Group 01.

The system detects five physical objects and estimates their 3D position and orientation using a USB webcam connected to a Raspberry Pi. ArUco markers are used for two tagged objects, while a custom-trained YOLOv8n-pose model detects keypoints for three markerless objects. OpenCV's solvePnP algorithms estimate the object poses, which are published as TF frames through ROS 2 Jazzy and visualised in RViz.

## 2. Group Members

| Name         | Student ID   | Responsibilities and contributions                                                                                                                                                  |
| ------------ | ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Ish Emerit   | M01002570    | Dataset annotation, YOLO training and evaluation, NCNN export,pose estimation, performance optimisation and debugging, Rviz configuration & visualisation, TF broadcasting          |
| Ushika Jeeta | M01036409 | Physical object selection and measurements, ArUco marker preparation and testing, Docker configuration, object configuration & 3D coordinates,Ros2 integration, presentation slides |

## 3. Selected Objects

| Object     | Detection method | Dimensions (cm)   | TF frame      |
| ---------- | ---------------- | ----------------- | ------------- |
| Book       | ArUco – ID 0     | 21.3 × 15 × 2.3   | `tagged_book` |
| Small box  | ArUco – ID 2     | 8.6 × 7.4 × 4.3   | `tagged_box`  |
| Stapler    | YOLO-pose        | 13 × 3.5 × 5      | `stapler`     |
| Calculator | YOLO-pose        | 16 × 7.1 × 0.5    | `calculator`  |
| Game case  | YOLO-pose        | 16.9 × 13.4 × 1.3 | `game_case`   |

All object poses are published relative to `camera_optical_frame`, where X points right, Y points down and Z points forward. Distances are expressed in metres.

## 4. Requirements

**Hardware:** Raspberry Pi, USB webcam, monitor or remote desktop access, chessboard calibration pattern, two printed ArUco markers and the five selected objects.

**Software:** Docker and Docker Compose, ROS 2 Jazzy, Python 3, OpenCV 4.11, NumPy 1.x, Ultralytics YOLO, CPU-only PyTorch, NCNN and RViz.

The required software environment is defined in the Dockerfile.

## 5. Installation and Setup

These instructions are intended for a Linux-based Raspberry Pi with Docker and Docker Compose installed and an active desktop session.

### Clone the repository

```bash
git clone [GitHub Repository – PDE3802 Coursework 2](https://github.com/YIE-cs/PDE3802-coursework2.git)
cd PDE3802-coursework2
```

### Build and start Docker

```bash
cd pde3802_docker
docker compose up -d --build
```

### Configure display authentication

On the Raspberry Pi host, outside Docker:

```bash
docker cp "$HOME/.Xauthority" ros_dev:/root/.Xauthority
```

This assumes the desktop session uses display `:0` and its authentication file is located at `$HOME/.Xauthority`.

### Enter the container

```bash
docker exec -it ros_dev bash
```

Configure the display for RViz:

```bash
chmod 600 /root/.Xauthority
export DISPLAY=:0
export XAUTHORITY=/root/.Xauthority
export QT_X11_NO_MITSHM=1
export QT_QPA_PLATFORM=xcb
```

### Build the ROS 2 package

Inside Docker:

```bash
source /opt/ros/jazzy/setup.bash
cd /root/ros2_ws
colcon build --symlink-install --packages-select pde3802_pose
source install/setup.bash
```

The system was tested on the group's Raspberry Pi. A complete clean installation from the final repository has not been independently tested.

## 6. Running the System

### Combined launch

```bash
ros2 launch pde3802_pose pose_demo.launch.py
```

This starts the static camera transformation, object pose estimation node and RViz. By default, YOLO inference runs on every processed frame.

### Alternative launch options

Reduce inference frequency to improve image publishing speed:

```bash
ros2 launch pde3802_pose pose_demo.launch.py inference_interval:=3
```

Run without RViz:

```bash
ros2 launch pde3802_pose pose_demo.launch.py rviz:=false
```

### Manual launch

Terminal 1 (inside Docker):

```bash
ros2 run pde3802_pose object_pose_node --ros-args -p inference_interval:=1
```

Terminal 2 (inside Docker, with ROS and display environment configured):

```bash
rviz2 -d /root/ros2_ws/src/pde3802_pose/rviz/pose_demo.rviz
```

Stop existing node and RViz processes with Ctrl+C before switching launch methods.

### Expected Output

Example of a successful pose estimation:

```text
stapler: t=(+0.135, -0.008, +0.306) m reproj=5.8px
```

RViz displays the annotated camera feed from `/object_pose/image` and the corresponding object TF frames. The frames respond to changes in object position and orientation.

## 7. Camera Calibration and Configuration

The USB webcam was calibrated at 640 × 480 resolution using a 9 × 6 chessboard with 25 mm squares, achieving an RMS reprojection error of 0.845 pixels. The camera parameters are stored in `calib.npz`.

The `objects.yaml` file defines camera settings, ArUco marker IDs, 3D keypoint coordinates and detection thresholds.

The system uses a detection and keypoint confidence threshold of 0.5, a maximum markerless reprojection error of 8 pixels and a smoothing factor of 0.6.

Recalibration is required if the camera or its resolution changes.

## 8. Model Evaluation

The trained model achieved the following results on the held-out test dataset:

| Metric    | Bounding box |  Pose |
| --------- | -----------: | ----: |
| Precision |        93.6% | 96.6% |
| Recall    |        88.4% | 91.3% |
| mAP@50    |        87.5% | 93.3% |
| mAP@50–95 |        63.2% | 79.9% |

These metrics evaluate detection and keypoint prediction performance, rather than absolute 3D pose accuracy.

## 8. Testing and Optimisation

All five objects were successfully detected and their estimated poses visualised in RViz. Individual and simultaneous object detection were tested, including combinations of ArUco and markerless objects.

Performance optimisation included NCNN deployment, configurable inference frequency and using unannotated camera frames for YOLO inference.

| Measurement           | Original | Optimise(interval 3) |
| --------------------- | -------: | -------------------: |
| Image publishing rate | 3.24 FPS |             5.95 FPS |
| CPU temperature       |   84.7°C |               81.3°C |
| CPU clock             | 1.53 GHz |             1.80 GHz |

These are experimental observations rather than controlled benchmark averages. An inference interval of 1 was selected for the final demonstration to avoid intermittent keypoint overlays caused by frame skipping and i used interval 3 for testing as it was quicker as the raspberry pi was overheating .

### Calculator Pose Correction

During testing, the calculator produced reprojection errors of approximately 50–54 pixels despite detecting all six keypoints. Temporary keypoint numbering revealed a mismatch between the predicted keypoint order and the configured 3D coordinates.

Swapping KP3 and KP4 in `objects.yaml` resolved the pose estimation issue in live testing without retraining the model or increasing the reprojection error threshold. The underlying cause of the reversed predictions was not conclusively established.

## 9. Troubleshooting

| Problem                           | Solution                                                                               |
| --------------------------------- | -------------------------------------------------------------------------------------- |
| Camera cannot open                | Check `/dev/video0` and ensure no other process is using the camera.                   |
| RViz display authentication error | Refresh the `.Xauthority` file and export the display variables as shown in Section 6. |
| Keypoints visible but no TF frame | Check keypoint confidence, 3D correspondence and reprojection error warnings.          |
| Low frame rate                    | Increase the inference interval to reduce computational workload.                      |
| ROS 2 package not found           | Source the ROS environment and workspace setup files.                                  |

Monitor image publishing rate inside Docker:

```bash
ros2 topic hz /object_pose/image
```

Monitor temperature and throttling outside Docker:

```bash
vcgencmd measure_temp
vcgencmd get_throttled
```

## 10. Limitations

- The camera feed is not always smooth due to the Raspberry Pi's limited processing power.
- Certain viewing angles make keypoints difficult to detect.
- Occlusion and unsuitable viewing angles can reduce detection reliability.
- The Raspberry Pi heats up during prolonged operation, reducing performance.
- Increasing the inference interval reduces markerless pose update frequency and this had to be done as it was lagging.
- Partially covered objects or ArUco markers may not be detected correctly.

## 11. Demonstration Videos

Backup demonstration videos show individual object detection, simultaneous detection, pose estimation and TF movement in RViz.

## Photos & videos: https://drive.google.com/drive/folders/103m--tB6qhSjFvdZTbE81L7U9W0NaNuo?usp=sharing

## Use of AI

AI tools helped us throughout the project by providing guidance on technical concepts, assisting with coding, identifying and debugging errors, and suggesting optimisation techniques. They also supported documentation and improved our understanding of pose estimation and ROS 2 integration. We critically evaluated the AI-generated suggestions and adapted them to our project requirements.