#!/usr/bin/env python3
"""Verify MHR dataset loader by projecting mesh vertices onto an image.

Usage:
    python scripts/verify_mhr_loader.py
    python scripts/verify_mhr_loader.py --dat_dir datasets/people_snapshot_corrected/male-3-casual
    python scripts/verify_mhr_loader.py --output overlay.png --frame_idx 0
"""
import argparse
import os
import sys
import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class DotDict(dict):
    """Simple dot-access dict to mimic OmegaConf."""
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)
    def __setattr__(self, key, value):
        self[key] = value
    def get(self, key, default=None):
        return super().get(key, default)


def main():
    parser = argparse.ArgumentParser(description="Verify MHR dataset loader")
    parser.add_argument("--dat_dir", type=str,
                        default="datasets/people_snapshot_corrected/male-3-casual")
    parser.add_argument("--mhr_faces_path", type=str,
                        default="mesh_models/mhr/mhr_faces.npy")
    parser.add_argument("--output", type=str, default="mhr_verify_overlay.png")
    parser.add_argument("--frame_idx", type=int, default=0,
                        help="Index into dataset (not frame number)")
    args = parser.parse_args()

    config = DotDict(
        dat_dir=args.dat_dir,
        mhr_faces_path=args.mhr_faces_path,
        cameras_extent=1.0,
        resolution=1,
        data_device='cpu',
        train_start=1,
        train_end=456,
        train_step=4,
        test_start=457,
        test_end=689,
        test_step=4,
    )

    from dataset.mhr_people_snapshot_data import MHRPeopleSnapshotDataset
    ds = MHRPeopleSnapshotDataset(config, split='train')

    print(f"\n=== Dataset Info ===")
    print(f"  Split: train")
    print(f"  Num frames: {len(ds)}")
    print(f"  Vertex count: {ds.all_verts.shape[1]}")
    print(f"  Face count: {ds.faces.shape[0]}")
    z_min = ds.all_verts[:, :, 2].min().item()
    z_max = ds.all_verts[:, :, 2].max().item()
    print(f"  Z-depth range: [{z_min:.2f}, {z_max:.2f}]")
    print(f"  MHR focal: {ds.f_mhr:.1f}")

    # Load one batch
    batch = ds[args.frame_idx]
    print(f"\n=== Frame {batch['frm_idx']} (idx={args.frame_idx}) ===")

    mesh_info = batch['mesh_info']
    verts = mesh_info['mesh_verts'].numpy()
    print(f"  mesh_verts: {verts.shape}, dtype={verts.dtype}")
    print(f"  mesh_norms: {mesh_info['mesh_norms'].shape}")
    print(f"  mesh_faces: {mesh_info['mesh_faces'].shape}")

    scene_cam = batch['scene_cameras'][0]
    print(f"  Image: {scene_cam.image_width}x{scene_cam.image_height}")

    # Project vertices onto image
    fx, fy = ds.cam.fx, ds.cam.fy
    cx, cy = ds.cam.cx, ds.cam.cy

    u = fx * verts[:, 0] / verts[:, 2] + cx
    v = fy * verts[:, 1] / verts[:, 2] + cy

    # Load original image for overlay
    frm_idx = batch['frm_idx']
    image_path = os.path.join(args.dat_dir, 'cam000', 'images', f'{frm_idx:06d}.png')
    image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    overlay = image[:, :, :3].copy()

    # Draw projected vertices as small dots
    for i in range(0, len(u), 3):  # every 3rd vertex to avoid over-cluttering
        px, py = int(round(u[i])), int(round(v[i]))
        if 0 <= px < overlay.shape[1] and 0 <= py < overlay.shape[0]:
            cv2.circle(overlay, (px, py), 1, (0, 255, 0), -1)

    cv2.imwrite(args.output, overlay)
    print(f"\n  Overlay saved to: {args.output}")

    # Print projection stats
    in_bounds = ((u >= 0) & (u < 1080) & (v >= 0) & (v < 1080)).sum()
    print(f"  Vertices in image bounds: {in_bounds}/{len(u)}")
    print(f"  u range: [{u.min():.0f}, {u.max():.0f}]")
    print(f"  v range: [{v.min():.0f}, {v.max():.0f}]")


if __name__ == "__main__":
    main()
