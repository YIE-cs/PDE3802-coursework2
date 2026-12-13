"""Capture training images with the Pi camera (runs on the Pi, NOT in Docker).

    python3 capture_images.py --name mug --count 80 --interval 0.7

Move/rotate the object (and change background, distance, lighting) while it runs.
Images are saved to ~/dataset/<name>/. Needs: sudo apt install -y python3-opencv
"""
import argparse
import os
import time

import cv2

p = argparse.ArgumentParser()
p.add_argument('--name', required=True, help='object name, used as folder name')
p.add_argument('--count', type=int, default=80)
p.add_argument('--interval', type=float, default=0.7, help='seconds between images')
p.add_argument('--device', type=int, default=0)
args = p.parse_args()

out = os.path.expanduser(f'~/dataset/{args.name}')
os.makedirs(out, exist_ok=True)
cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)      # same resolution as calibration and run time
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
if not cap.isOpened():
    raise SystemExit('Cannot open camera: check ls /dev/video* and that nothing else uses it')

print('Starting in 3 s ...')
time.sleep(3)
for i in range(args.count):
    for _ in range(3):              # flush old frames from the buffer
        cap.grab()
    ok, frame = cap.read()
    if not ok:
        print('frame grab failed'); continue
    path = os.path.join(out, f'{args.name}_{int(time.time())}_{i:03d}.jpg')
    cv2.imwrite(path, frame)
    print(f'[{i + 1}/{args.count}] {path}')
    time.sleep(args.interval)
cap.release()
