"""Offline check of keypoint model + 3D model + calibration (laptop or Colab).

    python kp_pnp_check.py --model best.pt --calib calib.npz --config objects.yaml img1.jpg img2.jpg

Draws the detected keypoints, their index numbers, the re-projected 3D model
(red circles) and the object axes, then saves *_pnp.jpg next to each image.
If the red circles do not sit on the yellow dots, your 3D points or their
ORDER do not match the labels.
"""
import argparse
import os
import sys

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ros2_ws', 'src', 'pde3802_pose'))
try:
    from pde3802_pose import pose_utils as pu      # run from the repository
except ImportError:
    import pose_utils as pu                        # pose_utils.py copied next to this script (Colab)

p = argparse.ArgumentParser()
p.add_argument('--model', required=True)
p.add_argument('--calib', required=True)
p.add_argument('--config', required=True)
p.add_argument('--imgsz', type=int, default=416)
p.add_argument('images', nargs='+')
args = p.parse_args()

K, dist = pu.load_calibration(args.calib)
objects = yaml.safe_load(open(args.config))['keypoint_model']['objects']
model = YOLO(args.model, task='pose')

for path in args.images:
    img = cv2.imread(path)
    r = model.predict(img, imgsz=args.imgsz, conf=0.4, verbose=False)[0]
    if r.keypoints is None or len(r.boxes) == 0:
        print(path, ': nothing detected'); continue
    xy = r.keypoints.xy.cpu().numpy()
    kc = None if r.keypoints.conf is None else r.keypoints.conf.cpu().numpy()
    for i, c in enumerate(r.boxes.cls.cpu().numpy().astype(int)):
        name = r.names[int(c)]
        for j, (u, v) in enumerate(xy[i]):
            cv2.circle(img, (int(u), int(v)), 5, (0, 255, 255), -1)
            cv2.putText(img, str(j + 1), (int(u) + 6, int(v) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        if name not in objects:
            print(f'{path}: class {name} not in config'); continue
        model_pts = np.array(objects[name]['points'], dtype=np.float64)
        res = pu.solve_keypoint_pose(model_pts, xy[i], None if kc is None else kc[i], K, dist)
        if res is None:
            print(f'{path}: {name}: too few confident keypoints'); continue
        rvec, tvec, err, n = res
        proj, _ = cv2.projectPoints(model_pts, rvec, tvec, K, dist)
        for (u, v) in proj.reshape(-1, 2):
            cv2.circle(img, (int(u), int(v)), 8, (0, 0, 255), 2)
        cv2.drawFrameAxes(img, K, dist, rvec, tvec, 0.05)
        rpy = pu.rvec_to_euler_deg(rvec)
        print(f'{path}: {name}: t = {tvec.ravel().round(3)} m, rpy = {rpy.round(1)} deg, '
              f'reproj = {err:.1f} px using {n} keypoints')
    out = os.path.splitext(path)[0] + '_pnp.jpg'
    cv2.imwrite(out, img)
    print('saved', out)
