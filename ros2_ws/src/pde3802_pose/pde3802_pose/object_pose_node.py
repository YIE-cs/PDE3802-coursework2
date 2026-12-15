import cv2
import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import Image
from tf2_ros import TransformBroadcaster
from pde3802_pose import pose_utils as pu
DEFAULT_CONFIG = '/root/ros2_ws/src/pde3802_pose/config/objects.yaml'

class ObjectPoseNode(Node):

    def __init__(self):
        super().__init__('object_pose_node')
        self.declare_parameter('config_file', DEFAULT_CONFIG)
        self.declare_parameter('publish_image', True)
        self.declare_parameter('image_scale', 0.5)
        self.declare_parameter('inference_interval', 3)
        self.frame_count = 0
        cfg_path = self.get_parameter('config_file').value
        with open(cfg_path) as f:
            self.cfg = yaml.safe_load(f)
        self.get_logger().info(f'Loaded config {cfg_path}')
        self.parent_frame = self.cfg.get('parent_frame', 'camera_optical_frame')
        cam = self.cfg['camera']
        self.K, self.dist = pu.load_calibration(cam['calib_file'])
        self.cap = cv2.VideoCapture(int(cam.get('device', 0)), cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam.get('width', 640)))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam.get('height', 480)))
        self.cap.set(cv2.CAP_PROP_FPS, float(cam.get('fps', 15)))
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError('Cannot open camera. Is another program using it? ls /dev/video*')
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.get_logger().info(f'Camera open at {w}x{h}, FPS={actual_fps:.1f}')
        a = self.cfg.get('aruco', {}) or {}
        self.aruco_enabled = bool(a.get('enabled', True))
        if self.aruco_enabled:
            dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, a['dictionary']))
            self.aruco = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
            self.marker_length = float(a['marker_length_m'])
            self.marker_frames = {int(k): str(v) for k, v in a['markers'].items()}
        kp = self.cfg.get('keypoint_model', {}) or {}
        self.kp_enabled = bool(kp.get('enabled', False))
        if self.kp_enabled:
            from ultralytics import YOLO
            self.model = YOLO(kp['path'], task='pose')
            self.kp_imgsz = int(kp.get('imgsz', 416))
            self.kp_conf = float(kp.get('conf', 0.5))
            self.kpt_min_conf = float(kp.get('kpt_conf', 0.5))
            self.max_reproj = float(kp.get('max_reproj_px', 8.0))
            self.kp_objects = {}
            for cls_name, obj in kp['objects'].items():
                self.kp_objects[str(cls_name)] = {'frame': str(obj.get('frame', cls_name)), 'points': np.array(obj['points'], dtype=np.float64)}
            self.get_logger().info(f"Keypoint model loaded: {kp['path']}")
            interval = max(1, int(self.get_parameter('inference_interval').value))
            self.get_logger().info(f'YOLO inference interval: every {interval} frame(s)')
        self.tf_broadcaster = TransformBroadcaster(self)
        self.image_pub = self.create_publisher(Image, 'object_pose/image', 1)
        self.alpha = float(self.cfg.get('smoothing_alpha', 1.0))
        self.smoothers = {}
        fps = float(cam.get('fps', 15))
        self.timer = self.create_timer(1.0 / fps, self.tick)

    def make_transform(self, child_frame, t, q, stamp):
        msg = TransformStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = self.parent_frame
        msg.child_frame_id = child_frame
        msg.transform.translation.x = float(t[0])
        msg.transform.translation.y = float(t[1])
        msg.transform.translation.z = float(t[2])
        msg.transform.rotation.x = float(q[0])
        msg.transform.rotation.y = float(q[1])
        msg.transform.rotation.z = float(q[2])
        msg.transform.rotation.w = float(q[3])
        return msg

    def detect_aruco(self, frame, gray):
        found = []
        corners, ids, _ = self.aruco.detectMarkers(gray)
        if ids is None:
            return found
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        for c, marker_id in zip(corners, ids.flatten()):
            name = self.marker_frames.get(int(marker_id))
            if name is None:
                continue
            res = pu.solve_marker_pose(c, self.marker_length, self.K, self.dist)
            if res is None:
                continue
            rvec, tvec, err = res
            found.append((name, rvec, tvec, err))
        return found

    def detect_keypoints(self, frame, raw_frame):
        found = []
        r = self.model.predict(raw_frame, imgsz=self.kp_imgsz, conf=self.kp_conf, verbose=False)[0]
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return found
        xy = r.keypoints.xy.cpu().numpy()
        kc = None if r.keypoints.conf is None else r.keypoints.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        best = {}
        for i in range(len(cls)):
            name = r.names[int(cls[i])]
            if name in self.kp_objects:
                if name not in best or conf[i] > conf[best[name]]:
                    best[name] = i
        for name, i in best.items():
            obj = self.kp_objects[name]
            for u, v in xy[i]:
                cv2.circle(frame, (int(u), int(v)), 4, (0, 255, 255), -1)          
            res = pu.solve_keypoint_pose(obj['points'], xy[i], None if kc is None else kc[i], self.K, self.dist, min_conf=self.kpt_min_conf)
            if res is None:
                self.get_logger().warn(f'{name}: Pose estimation failed', throttle_duration_sec=1.0)
                if kc is not None:
                    self.get_logger().warn(f'{name}: Keypoint confidence={kc[i].round(2)}', throttle_duration_sec=1.0)
                continue
            rvec, tvec, err, n_used = res
            if err > self.max_reproj:
                self.get_logger().warn(f'{name}: Pose rejected | Reprojection error={err:.2f}px | Keypoints used={n_used} | Threshold={self.max_reproj}px', throttle_duration_sec=1.0)
                continue
            found.append((obj['frame'], rvec, tvec, err))
        return found

    def tick(self):
        ok, frame = self.cap.read()
        if not ok:
            self.get_logger().warn('No camera frame', throttle_duration_sec=2.0)
            return
        stamp = self.get_clock().now().to_msg()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.frame_count += 1
        interval = max(1, int(self.get_parameter('inference_interval').value))
        run_yolo = self.kp_enabled and (self.frame_count - 1) % interval == 0
        raw_frame = frame.copy() if run_yolo else None
        detections = []
        if self.aruco_enabled:
            detections += self.detect_aruco(frame, gray)
        if run_yolo:
            detections += self.detect_keypoints(frame, raw_frame)
        transforms = []
        for name, rvec, tvec, err in detections:
            t = tvec.reshape(3)
            q = pu.rvec_to_quaternion(rvec)
            if self.alpha < 1.0:
                sm = self.smoothers.setdefault(name, pu.PoseSmoother(self.alpha))
                t, q = sm.update(t, q)
            transforms.append(self.make_transform(name, t, q, stamp))
            cv2.drawFrameAxes(frame, self.K, self.dist, rvec, tvec, 0.03)
            cv2.putText(frame, f'{name} z={t[2]:.2f}m', (10, 25 + 22 * len(transforms)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            self.get_logger().info(f'{name}: t=({t[0]:+.3f}, {t[1]:+.3f}, {t[2]:+.3f}) m reproj={err:.1f}px', throttle_duration_sec=1.0)
        if transforms:
            self.tf_broadcaster.sendTransform(transforms)
        if self.get_parameter('publish_image').value and self.image_pub.get_subscription_count() > 0:
            s = float(self.get_parameter('image_scale').value)
            small = cv2.resize(frame, None, fx=s, fy=s) if s != 1.0 else frame
            msg = Image()
            msg.header.stamp = stamp
            msg.header.frame_id = self.parent_frame
            self.image_pub.publish(pu.fill_image_msg(msg, small))

    def destroy_node(self):
        self.cap.release()
        super().destroy_node()

def main():
    rclpy.init()
    node = ObjectPoseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
if __name__ == '__main__':
    main()
