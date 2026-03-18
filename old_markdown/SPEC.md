# SPEC: MHR DataLoader for SplattingAvatar

## Goal

Add support for training SplattingAvatar using **MHR (Multi-HMR)** body meshes from the PeopleSnapshot-corrected dataset. MHR provides 18,439-vertex posed meshes (higher resolution than SMPL's 6,890) with hands and face detail. The implementation requires a new dataset loader, config overlay, and a face topology extraction step — no changes to the core model or renderer.

## Background

SplattingAvatar is body-model-agnostic: it consumes a `mesh_info` dict with posed vertices, normals, and faces. The existing `InstantAvatarDataset` serves as the reference implementation for SMPL-based PeopleSnapshot data. This spec defines a parallel loader for MHR data that follows the same patterns.

### Data available

Located at `datasets/people_snapshot_corrected/<subject>/cam000/`:

| Path | Contents |
|------|----------|
| `camera.pkl` | Static camera: R=I, t=0, fx/fy≈2664, cx≈512, cy≈567, 1080x1080 |
| `images/NNNNNN.png` | RGBA images (689 frames, 1-indexed) |
| `mhr/raw/NNNNNN.npz` | Per-frame MHR outputs: `pred_vertices[18439,3]`, `pred_cam_t[3]`, keypoints, pose params |
| `mhr/shape.npy` | Shared shape params `[45]` |
| `mhr/vis/NNNNNN.jpg` | Debug visualizations (not used) |

Subjects: `male-3-casual`, `male-4-casual`, `female-3-casual`, `female-4-casual`.

### Coordinate space issue

MHR `pred_vertices` are in meters, Y-up body-local space. `pred_cam_t` places them in front of MHR's **internal camera** (f≈1576, cx=cy=540), which differs from the real camera (f≈2664, cx≈512, cy≈567). Direct use of `pred_cam_t` with real camera intrinsics produces ~1.7x scale error.

**Solution (Approach B from plan)**: Unproject from MHR camera, reproject into real camera. No MHR model dependency needed. Verified: reprojection error < 0.001 px (see `mhr_projection_overlay.png`).

### Missing piece: face topology

MHR `.npz` files contain only vertices, not face indices. The face array for the 18,439-vertex mesh must be extracted from the MHR model definition and saved as a shared file (e.g., `mhr_faces.npy`). This is a prerequisite that must be completed before the loader can function.

## Requirements

### R1: MHR Face Topology File

Create a script that extracts the MHR face array from the MHR model and saves it as `mhr_faces.npy` (or similar). This file should be placed alongside the data or in a shared location. The script should:
- Load the MHR/SMPLx-based model to get the face connectivity for the 18,439-vertex topology
- Save as `[F, 3]` int32 numpy array
- Verify: face indices in range `[0, 18438]`, no degenerate triangles

**Acceptance**: A `mhr_faces.npy` file exists that can be loaded and used to construct valid PyTorch3D meshes with the `pred_vertices` data.

### R2: MHR Dataset Loader

Create `dataset/mhr_people_snapshot_data.py` implementing `MHRPeopleSnapshotDataset(torch.utils.data.Dataset)`.

#### R2.1: Initialization

- Load static camera from `cam000/camera.pkl` using `libcore.Camera()`
- Build frame list from config-specified ranges (not from `config.json` — this data has no such file)
- Load MHR face topology from `mhr_faces.npy`
- Estimate median MHR focal length across all frames using 2D/3D keypoint least-squares
- Pre-compute all vertex positions in real-camera space using the unproject/reproject transform
- Pre-compute PyTorch3D mesh template for normals computation

Config-driven frame list using these keys:
```yaml
dataset:
  train_start: 1
  train_end: <subject-dependent, see below>
  train_step: 4        # sample every 4th frame (consecutive frames are very similar)
  test_start: <train_end + 1>
  test_end: 689
  test_step: 4
```

Per-subject train/test splits (train_end values):
| Subject | train_end | test_start | test_end |
|---------|-----------|------------|----------|
| male-3-casual | 456 | 457 | 689 |
| male-4-casual | 660 | 661 | 689 |
| female-3-casual | 456 | 457 | 689 |
| female-4-casual | 336 | 337 | 689 |

#### R2.2: `__getitem__` return format

Must return:
```python
{
    'idx':            int,
    'frm_idx':        int,
    'color_frames':   DataVec,
    'scene_cameras':  [Camera],
    'cameras_extent': float,
    'mesh_info': {
        'mesh_verts': Tensor[18439, 3],  # float32, real-camera space
        'mesh_norms': Tensor[18439, 3],  # float32, per-vertex normals
        'mesh_faces': Tensor[F, 3],      # int, consistent across frames
    }
}
```

#### R2.3: Image loading

- Read RGBA `.png` images directly (already RGBA, no separate mask needed)
- Pass raw cv2 BGRA output to `convert_to_scene_cameras()` (it handles BGRA→RGBA internally)

#### R2.4: Vertex transform pipeline

For each frame:
1. Load `pred_vertices[18439,3]` and `pred_cam_t[3]` from `.npz`
2. Compute `verts_mhr = pred_vertices + pred_cam_t`
3. Project to 2D with MHR internal camera: `u = f_mhr * X/Z + 540`, `v = f_mhr * Y/Z + 540`
4. Unproject into real camera space:
   - `Z_real = Z_mhr * fx_real / f_mhr`
   - `X_real = (u - cx_real) / fx_real * Z_real`
   - `Y_real = (v - cy_real) / fy_real * Z_real`

The median `f_mhr` is estimated once at init from all frames' keypoint pairs.

**Acceptance**: Vertices project correctly onto images using real camera intrinsics (visual overlay check).

### R3: Factory Registration

Register the new loader in `dataset/dataset_helper.py:make_frameset_data()`:
```python
elif dataset_config.frameset_type == 'mhr_people_snapshot':
    from .mhr_people_snapshot_data import MHRPeopleSnapshotDataset
    frameset = MHRPeopleSnapshotDataset(dataset_config, split=split, frm_list=frm_list)
```

**Acceptance**: `make_frameset_data()` returns a valid dataset when `frameset_type: mhr_people_snapshot`.

### R4: Config Overlay

Create per-subject config overlays under `configs/mhr/`:

Base: `configs/mhr_people_snapshot.yaml`:
```yaml
dataset:
  frameset_type: mhr_people_snapshot
  mhr_faces_path: mesh_models/mhr/mhr_faces.npy
  train_step: 4
  test_step: 4

model:
  with_mesh_scaling: False

optim:
  lambda_scaling: 1.0
```

Per-subject overlay example — `configs/mhr/male-3-casual.yaml`:
```yaml
dataset:
  train_start: 1
  train_end: 456
  test_start: 457
  test_end: 689
```

Other subjects: `male-4-casual.yaml` (train_end: 660), `female-3-casual.yaml` (train_end: 456), `female-4-casual.yaml` (train_end: 336).

Usage:
```bash
python train_splatting_avatar.py \
  --config "configs/splatting_avatar.yaml;configs/mhr_people_snapshot.yaml;configs/mhr/male-3-casual.yaml" \
  --dat_dir datasets/people_snapshot_corrected/male-3-casual
```

**Acceptance**: Training launches and runs at least 100 iterations without error on `male-3-casual`.

### R5: Verification Script

Create a lightweight verification script (`scripts/verify_mhr_loader.py`) that:
1. Instantiates the MHR dataset with train split
2. Loads one batch
3. Projects mesh vertices onto the image using camera intrinsics
4. Saves an overlay image for visual inspection
5. Prints: vertex count, face count, Z-depth range, image shape

This serves as a smoke test and debugging tool during development.

**Acceptance**: Overlay image shows mesh silhouette aligned with person in image (similar to `mhr_projection_overlay.png`).

## Non-requirements

- **No MHR model dependency**: Uses `pred_vertices` directly (Approach B), not re-running the MHR model
- **No changes to core model**: `splatting_avatar_model.py`, `splatting_avatar_optim.py`, renderer untouched
- **No distortion handling**: Images are assumed already undistorted ("corrected" dataset). `camera_k` ignored.
- **No multi-subject batching**: Single subject per training run (matches existing loaders)
- **No new tests**: Repo has no test infrastructure; verification script serves this purpose

## Open Questions

### OQ1: MHR face topology source
The face array must come from the MHR model. Options:
- Extract from MHR TorchScript model (`.faces` attribute)
- Extract from underlying SMPL-X model with hand/face vertices
- Check if MHR codebase provides a template mesh `.obj` or `.ply`

**Decision needed before R1 can be completed.**

### OQ2: Distortion verification
`camera_k` is non-zero but dataset is labeled "corrected". The overlay image shows good alignment without undistortion, confirming images are already undistorted. If alignment issues appear on other subjects, undistortion may need to be added.

### OQ3: Pre-compute normals at init vs. per-batch
Current plan: compute normals per-batch via PyTorch3D `update_padded()` (matches InstantAvatar pattern). With 18,439 verts this is slightly more expensive than SMPL's 6,890 but should still be fast. If profiling shows a bottleneck, normals can be pre-computed at init (~152MB + normals ≈ 300MB total).

### OQ4: Per-subject frame ranges — RESOLVED
Per-subject train_end values defined: male-3-casual=456, male-4-casual=660, female-3-casual=456, female-4-casual=336. All subjects sample every 4th frame (train_step=test_step=4). Per-subject config overlays in `configs/mhr/`.

## Dependencies

- **PyTorch3D**: Already used by `InstantAvatarDataset` for mesh normals
- **OpenCV**: Already used for image loading
- **NumPy**: Already used everywhere
- **model.libcore**: Already used for `Camera` and `DataVec`

No new dependencies required.

## Performance Considerations

- **Memory**: ~170 frames (689/4) × 18,439 verts × 3 × 4 bytes ≈ 38MB per split (pre-computed at init). Lightweight.
- **Init time**: Two passes over ~170 `.npz` files (focal estimation + vertex transform). Under 1 second.
- **Per-batch**: One image read + one PyTorch3D normals computation. Comparable to InstantAvatar.
