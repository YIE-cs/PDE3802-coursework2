"""Chessboard camera calibration -> calib.npz with K and dist.

1. Print a chessboard (e.g. 9x6 INNER corners), measure one square in metres.
2. Capture ~20 images of it at 640x480 from many angles/distances:
       python3 capture_images.py --name calib --count 25 --interval 1.5
3. python3 calibrate_camera.py ~/dataset/calib --cols 9 --rows 6 --square 0.025
"""
import argparse
import glob
import os

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('folder')
p.add_argument('--cols', type=int, default=9, help='inner corners per row')
p.add_argument('--rows', type=int, default=6, help='inner corners per column')
p.add_argument('--square', type=float, default=0.025, help='square size in metres')
p.add_argument('--out', default='calib.npz')
args = p.parse_args()

objp = np.zeros((args.rows * args.cols, 3), np.float32)
objp[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square
obj_pts, img_pts, size = [], [], None
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)

for f in sorted(glob.glob(os.path.join(args.folder, '*.jpg'))):
    gray = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY)
    size = gray.shape[::-1]
    ok, corners = cv2.findChessboardCorners(gray, (args.cols, args.rows))
    print(('OK   ' if ok else 'skip ') + f)
    if ok:
        obj_pts.append(objp)
        img_pts.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit))

if len(obj_pts) < 8:
    raise SystemExit('Need at least 8 good images')
rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
np.savez(args.out, K=K, dist=dist, width=size[0], height=size[1])
print(f'RMS re-projection error: {rms:.3f} px (good: < 0.5, acceptable: < 1.0)')
print('K =\n', K, '\ndist =', dist.ravel())
print('Saved', args.out)
