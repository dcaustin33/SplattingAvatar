#!/usr/bin/env python3
"""Render 10 random MHR mesh overlays on images for visual inspection.

Standalone script — no pytorch3d/libcore needed.
Outputs to output/mhr_overlays/.
"""
import os
import sys
import pickle
import random
import cv2
import numpy as np

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SUBJECT = 'male-3-casual'
DAT_DIR = f'datasets/people_snapshot_corrected/{SUBJECT}'
OUT_DIR = 'output/mhr_overlays'
NUM_SAMPLES = 10

os.makedirs(OUT_DIR, exist_ok=True)

# --- Load camera ---
with open(os.path.join(DAT_DIR, 'cam000/camera.pkl'), 'rb') as f:
    cam_data = pickle.load(f)
fx, fy = float(cam_data['camera_f'][0]), float(cam_data['camera_f'][1])
cx, cy = float(cam_data['camera_c'][0]), float(cam_data['camera_c'][1])

# --- Load faces ---
faces = np.load('mesh_models/mhr/mhr_faces.npy').astype(np.int64)

# --- Estimate MHR focal from all train frames ---
raw_dir = os.path.join(DAT_DIR, 'cam000/mhr/raw')
all_frames = sorted([int(f.replace('.npz', '')) for f in os.listdir(raw_dir) if f.endswith('.npz')])
print(f'Total frames available: {len(all_frames)}')

focal_estimates = []
for frm_idx in all_frames[::4]:  # subsample for speed
    data = np.load(os.path.join(raw_dir, f'{frm_idx:06d}.npz'))
    kp3d_cam = data['pred_keypoints_3d'] + data['pred_cam_t'][None, :]
    kp2d = data['pred_keypoints_2d']
    xz = kp3d_cam[:, 0] / kp3d_cam[:, 2]
    A = np.stack([xz, np.ones(len(xz))], axis=1)
    f_est = np.linalg.lstsq(A, kp2d[:, 0], rcond=None)[0][0]
    focal_estimates.append(f_est)
f_mhr = np.median(focal_estimates)
print(f'Estimated MHR focal: {f_mhr:.1f}')

# --- Pick 10 random frames ---
sample_frames = sorted(random.sample(all_frames, min(NUM_SAMPLES, len(all_frames))))
print(f'Sampling frames: {sample_frames}')

for frm_idx in sample_frames:
    # Load image (RGBA)
    img_path = os.path.join(DAT_DIR, 'cam000/images', f'{frm_idx:06d}.png')
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)  # BGRA
    if img.shape[2] == 4:
        # Composite RGBA onto white background for visibility
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32)
        bg = np.full_like(rgb, 255.0)
        overlay = (rgb * alpha + bg * (1 - alpha)).astype(np.uint8)
    else:
        overlay = img.copy()

    # Load MHR mesh
    data = np.load(os.path.join(raw_dir, f'{frm_idx:06d}.npz'))
    verts_mhr = data['pred_vertices'] + data['pred_cam_t'][None, :]

    # Project to 2D with MHR internal camera
    u_mhr = f_mhr * verts_mhr[:, 0] / verts_mhr[:, 2] + 540.0
    v_mhr = f_mhr * verts_mhr[:, 1] / verts_mhr[:, 2] + 540.0

    # Unproject into real camera space
    Z = verts_mhr[:, 2] * fx / f_mhr
    X = (u_mhr - cx) / fx * Z
    Y = (v_mhr - cy) / fy * Z

    # Project with real camera intrinsics
    u_proj = (fx * X / Z + cx).astype(np.int32)
    v_proj = (fy * Y / Z + cy).astype(np.int32)

    # Draw mesh edges (subsample faces for speed — every 3rd face)
    for i in range(0, len(faces), 3):
        f = faces[i]
        for e0, e1 in [(0, 1), (1, 2), (2, 0)]:
            p0 = (u_proj[f[e0]], v_proj[f[e0]])
            p1 = (u_proj[f[e1]], v_proj[f[e1]])
            cv2.line(overlay, p0, p1, (0, 255, 0), 1, cv2.LINE_AA)

    # Save
    out_path = os.path.join(OUT_DIR, f'frame_{frm_idx:06d}.png')
    cv2.imwrite(out_path, overlay)
    print(f'  Saved {out_path}')

print(f'\nDone! {len(sample_frames)} overlays saved to {OUT_DIR}/')
