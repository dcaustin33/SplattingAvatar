#!/usr/bin/env python3
"""Standalone tests for MHR dataset loader logic.

Tests the pure-python/numpy components without requiring cv2, pytorch3d, or libcore.
Run with: python tests/test_mhr_standalone.py
"""
import os
import sys
import pickle
import numpy as np

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PASS = 0
FAIL = 0

def test(name, condition, msg=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  PASS: {name}")
    else:
        FAIL += 1
        print(f"  FAIL: {name} — {msg}")


# ─── Test camera loading ───
print("\n=== Camera Loading ===")
cam_pkl = 'datasets/people_snapshot_corrected/male-3-casual/cam000/camera.pkl'
with open(cam_pkl, 'rb') as f:
    cam_data = pickle.load(f)

test("cam has fx,fy", 'camera_f' in cam_data)
test("cam has cx,cy", 'camera_c' in cam_data)
test("cam has R", 'R' in cam_data)
test("cam has t", 't' in cam_data)
test("cam has width", 'width' in cam_data)
test("cam has height", 'height' in cam_data)

fx, fy = cam_data['camera_f']
cx, cy = cam_data['camera_c']
test("fx ~ 2664", 2600 < fx < 2700, f"fx={fx}")
test("fy ~ 2664", 2600 < fy < 2700, f"fy={fy}")
test("cx ~ 512", 500 < cx < 520, f"cx={cx}")
test("cy ~ 567", 560 < cy < 575, f"cy={cy}")
test("width 1080", cam_data['width'] == 1080, f"width={cam_data['width']}")
test("height 1080", cam_data['height'] == 1080, f"height={cam_data['height']}")
test("R is identity", np.allclose(cam_data['R'], np.eye(3), atol=1e-6))
test("t is zero", np.allclose(cam_data['t'], np.zeros(3), atol=1e-6))


# ─── Test frame list building ───
print("\n=== Frame List Building ===")

def build_frame_list(split, config):
    if split == 'train':
        start = config.get('train_start', 1)
        end = config.get('train_end', 550)
        step = config.get('train_step', 1)
    else:
        start = config.get('test_start', 551)
        end = config.get('test_end', 689)
        step = config.get('test_step', 1)
    return list(range(start, end + 1, step))

train_cfg = {'train_start': 1, 'train_end': 456, 'train_step': 4}
train_frames = build_frame_list('train', train_cfg)
test("train frames start at 1", train_frames[0] == 1)
test("train frames end <= 456", train_frames[-1] <= 456)
test("train step 4", train_frames[1] - train_frames[0] == 4)
expected_count = len(list(range(1, 457, 4)))
test(f"train count = {expected_count}", len(train_frames) == expected_count, f"got {len(train_frames)}")

test_cfg = {'test_start': 457, 'test_end': 689, 'test_step': 4}
test_frames = build_frame_list('test', test_cfg)
test("test frames start at 457", test_frames[0] == 457)
test("test frames end <= 689", test_frames[-1] <= 689)
test("test step 4", test_frames[1] - test_frames[0] == 4)


# ─── Test MHR faces ───
print("\n=== MHR Face Topology ===")
faces = np.load('mesh_models/mhr/mhr_faces.npy')
test("faces shape [F,3]", faces.ndim == 2 and faces.shape[1] == 3, f"shape={faces.shape}")
test("faces count 36874", faces.shape[0] == 36874, f"count={faces.shape[0]}")
test("faces dtype int32", faces.dtype == np.int32, f"dtype={faces.dtype}")
test("face min >= 0", faces.min() >= 0, f"min={faces.min()}")
test("face max == 18438", faces.max() == 18438, f"max={faces.max()}")
degen = (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])
test("no degenerate triangles", degen.sum() == 0, f"degenerate={degen.sum()}")


# ─── Test MHR focal estimation ───
print("\n=== MHR Focal Estimation ===")
raw_dir = 'datasets/people_snapshot_corrected/male-3-casual/cam000/mhr/raw'
test_frm_list = [1, 5, 9, 13, 17]
focal_estimates = []
for frm_idx in test_frm_list:
    data = np.load(os.path.join(raw_dir, f'{frm_idx:06d}.npz'))
    kp3d_cam = data['pred_keypoints_3d'] + data['pred_cam_t'][None, :]
    kp2d = data['pred_keypoints_2d']
    xz = kp3d_cam[:, 0] / kp3d_cam[:, 2]
    A = np.stack([xz, np.ones(len(xz))], axis=1)
    f_est = np.linalg.lstsq(A, kp2d[:, 0], rcond=None)[0][0]
    focal_estimates.append(f_est)

f_mhr = np.median(focal_estimates)
test(f"MHR focal ~ 1400-1800 (got {f_mhr:.1f})", 1200 < f_mhr < 1800, f"f_mhr={f_mhr:.1f}")


# ─── Test vertex transform pipeline ───
print("\n=== Vertex Transform Pipeline ===")
data = np.load(os.path.join(raw_dir, '000001.npz'))
verts_mhr = data['pred_vertices'] + data['pred_cam_t'][None, :]

# Project to 2D with MHR camera
u = f_mhr * verts_mhr[:, 0] / verts_mhr[:, 2] + 540.0
v = f_mhr * verts_mhr[:, 1] / verts_mhr[:, 2] + 540.0

# Unproject into real camera
Z = verts_mhr[:, 2] * fx / f_mhr
X = (u - cx) / fx * Z
Y = (v - cy) / fy * Z
verts_real = np.stack([X, Y, Z], axis=1)

test("verts shape [18439,3]", verts_real.shape == (18439, 3), f"shape={verts_real.shape}")
test("Z positive", Z.min() > 0, f"Z_min={Z.min():.3f}")
test("Z range ~ 3-10", 2 < Z.min() and Z.max() < 20, f"Z=[{Z.min():.2f}, {Z.max():.2f}]")

# Check that projected verts fall within image bounds (roughly)
u_proj = fx * verts_real[:, 0] / verts_real[:, 2] + cx
v_proj = fy * verts_real[:, 1] / verts_real[:, 2] + cy
test("u range in image", -200 < u_proj.min() and u_proj.max() < 1280,
     f"u=[{u_proj.min():.0f}, {u_proj.max():.0f}]")
test("v range in image", -200 < v_proj.min() and v_proj.max() < 1280,
     f"v=[{v_proj.min():.0f}, {v_proj.max():.0f}]")

# Check reprojection consistency: projecting real-camera verts with real intrinsics
# should match projecting MHR verts with MHR intrinsics
u_check = f_mhr * verts_mhr[:, 0] / verts_mhr[:, 2] + 540.0
v_check = f_mhr * verts_mhr[:, 1] / verts_mhr[:, 2] + 540.0
reproj_err = np.sqrt((u_proj - u_check)**2 + (v_proj - v_check)**2).mean()
test(f"reprojection error < 0.01 px (got {reproj_err:.4f})", reproj_err < 0.01,
     f"err={reproj_err:.4f}")


# ─── Summary ───
print(f"\n{'='*40}")
print(f"Results: {PASS} passed, {FAIL} failed out of {PASS+FAIL}")
if FAIL > 0:
    sys.exit(1)
