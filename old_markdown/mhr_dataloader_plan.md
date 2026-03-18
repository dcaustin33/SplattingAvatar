# MHR DataLoader Plan

Guide for building a dataloader that reads the PeopleSnapshot-corrected data with MHR mesh
and returns batches compatible with SplattingAvatar training.

---

## 1. Target output format

`__getitem__` must return this dict:

```python
{
    'idx':              int,              # index into dataset's frame list
    'frm_idx':          int,              # actual frame number (1-indexed in this data)
    'color_frames':     DataVec,          # intermediate; used to build scene_cameras
    'scene_cameras':    [Camera],         # list of scene.cameras.Camera (length 1, monocular)
    'cameras_extent':   float,            # spatial extent scalar (1.0)
    'mesh_info': {
        'mesh_verts':   Tensor[V, 3],     # float32, posed vertices for this frame
        'mesh_norms':   Tensor[V, 3],     # float32, per-vertex normals
        'mesh_faces':   Tensor[F, 3],     # int, triangle face indices
    }
}
```

The training loop then uses:
- `scene_cameras[i]` → a `scene.cameras.Camera` with `.original_image [3,H,W]`, `.gt_alpha_mask [1,H,W]`, projection matrices, etc.
- `mesh_info` → fed to the Gaussian embedding model (body-model-agnostic)

### Critical constraint
`mesh_info` must have **consistent topology** across all frames: same vertex count V, same face connectivity F.
MHR has 18,439 verts and consistent topology — this is satisfied.

---

## 2. Source data inventory

All paths below are relative to `<dat_dir>/` (e.g. `datasets/people_snapshot_corrected/male-3-casual/`).

### `cam000/camera.pkl` — Camera

| Key | Shape / Type | Value (male-3-casual) | Notes |
|-----|-------------|----------------------|-------|
| `R` | `[3,3]` float64 | Identity | Camera-to-world rotation (trivial) |
| `t` | `[3]` float64 | Zeros | Camera-to-world translation (trivial) |
| `camera_f` | `[2]` float64 | `[2664.2, 2664.7]` | Focal lengths `[fx, fy]` in pixels |
| `camera_c` | `[2]` float64 | `[511.8, 567.1]` | Principal point `[cx, cy]` in pixels |
| `camera_k` | `[5]` float64 | Non-zero | Distortion coefficients (OpenCV model) |
| `height` | int | 1080 | |
| `width` | int | 1080 | |

**Camera is at the origin** (R=I, t=0). All body models place vertices directly in camera space.

**Distortion**: `camera_k` is non-zero. The images appear already undistorted (the corrected dataset), but this should be verified. If images are distorted, `cv2.undistort` is needed.

### `cam000/images/NNNNNN.png` — RGBA images

- 1080x1080, RGBA, 8-bit per channel
- 689 frames, 1-indexed: `000001.png` through `000689.png`
- Alpha channel = segmentation mask (person vs background)
- RGB channels contain the full image (not pre-multiplied by alpha)

### `cam000/mhr/raw/NNNNNN.npz` — Per-frame MHR outputs

| Key | Shape | Description |
|-----|-------|-------------|
| `pred_vertices` | `[18439, 3]` float32 | **Posed mesh vertices** (body-local space) |
| `pred_cam_t` | `[3]` float32 | Translation to move verts into camera space |
| `pred_keypoints_3d` | `[70, 3]` float32 | 3D joint keypoints |
| `pred_keypoints_2d` | `[70, 2]` float32 | 2D keypoints in pixel coords |
| `pred_joint_coords` | `[127, 3]` float32 | All joint coordinates |
| `pred_global_rots` | `[127, 3, 3]` float32 | Per-joint rotation matrices |
| `bbox` | `[4]` float32 | Detection bounding box |
| `global_rot` | `[3]` float32 | Global rotation (axis-angle) |
| `body_pose_params` | `[133]` float32 | Body pose parameters |
| `hand_pose_params` | `[108]` float32 | Hand pose parameters |
| `shape_params` | `[45]` float32 | Shape/identity params |
| `scale_params` | `[28]` float32 | Scale parameters |
| `expr_params` | `[72]` float32 | Expression parameters |
| `mhr_model_params` | `[204]` float32 | Combined model parameters |
| `pred_pose_raw` | `[266]` float32 | Raw pose prediction |
| `lhand_bbox` | `[4]` float64 | Left hand bounding box |
| `rhand_bbox` | `[4]` float64 | Right hand bounding box |

### `cam000/mhr/shape.npy` — Shared shape

- Shape `[45]` float32 — MHR shape/identity params (should match `shape_params` in each npz)

### `cam000/mhr/vis/NNNNNN.jpg` — Visualizations

- 4-panel image (4320x1080): original | skeleton overlay | front mesh overlay | side mesh view
- For debugging/verification only, not needed by the loader

### Also present (for reference, not used by MHR loader)

| Path | Contents |
|------|----------|
| `smpl_template.pkl` | Canonical SMPL mesh (6890 verts), betas, gender="male" |
| `smpls/NNNNNN.pkl` | Per-frame SMPL params: betas, body_pose, global_orient, transl, v_personal |

---

## 3. Coordinate space analysis

### Two ways to use MHR data

There are two valid approaches, depending on whether you have the MHR model available.

---

### Approach A: Re-run MHR model (what gaussian_avatar does)

gaussian_avatar does NOT use `pred_vertices` from the NPZ files. Instead it:
1. Loads `mhr_model_params` (204,) and re-runs the MHR TorchScript model
2. The model outputs vertices in **centimeters, Y-up** (MHR native space)
3. Converts `pred_cam_t` to mesh space: `trans = pred_cam_t * [100, -100, -100]`
4. Adds `trans` to vertices (both now in cm, Y-up)
5. Uses a custom extrinsic matrix to convert to camera space at render time:
   ```python
   extrinsic = diag(0.01, -0.01, -0.01, 1.0)  # cm,Y-up → m,Y-down
   ```
6. Projects with the real camera intrinsics from `camera.pkl`

This approach requires the MHR model as a dependency.

---

### Approach B: Use pred_vertices directly (no MHR model needed)

`pred_vertices` in the NPZ files are already in **meters, Y-up body-local space**:
- Height span: ~1.69m (head Y ≈ -0.04, feet Y ≈ -1.73)
- Body centered around X=0, Z=0
- All Y values are negative (origin above head)

`pred_cam_t` is a translation that places these vertices in front of **MHR's internal camera**,
which has different intrinsics than the real camera:
- MHR internal camera: `f ≈ 1576` (varies slightly per frame), `cx = cy = 540` (image center)
- Real camera (`camera.pkl`): `f ≈ 2664`, `cx = 512`, `cy = 567`

**You cannot use `pred_cam_t` with `camera.pkl` intrinsics directly** — the focal length
mismatch makes the projection ~1.7x too large.

#### Correct projection with pred_vertices

`pred_vertices + pred_cam_t` projects correctly using MHR's own focal length:
```python
f_mhr = estimated_focal  # ~1576, estimated per-frame from keypoints
verts_cam = pred_vertices + pred_cam_t[None, :]
u = f_mhr * verts_cam[:, 0] / verts_cam[:, 2] + 540.0
v = f_mhr * verts_cam[:, 1] / verts_cam[:, 2] + 540.0
```

#### Estimating the MHR focal length

The MHR focal is not stored in the NPZ but can be recovered from the 2D/3D keypoint pairs
(following the same approach as gaussian_avatar's `_estimate_focal_from_keypoints`):

```python
kp3d_cam = pred_keypoints_3d + pred_cam_t[None, :]  # [70, 3]
kp2d = pred_keypoints_2d                              # [70, 2] in real pixels

# Least-squares: kp2d_x = f * X/Z + cx => solve for f, cx
xz = kp3d_cam[:, 0] / kp3d_cam[:, 2]
A = np.stack([xz, np.ones(len(xz))], axis=1)
f_mhr, cx_mhr = np.linalg.lstsq(A, kp2d[:, 0], rcond=None)[0]
# cx_mhr is always exactly 540.0; f_mhr varies per frame (~1436–1583)
```

Use the median focal across all frames for stability (gaussian_avatar does this).

#### Converting to real-camera space for SplattingAvatar

SplattingAvatar's rendering pipeline uses the real camera intrinsics. So we need to transform
`pred_vertices` from MHR-camera-space into real-camera-space. Unproject from MHR camera,
reproject into real camera:

```python
# Project to 2D with MHR camera
verts_mhr = pred_vertices + pred_cam_t[None, :]
u = f_mhr * verts_mhr[:, 0] / verts_mhr[:, 2] + 540.0
v = f_mhr * verts_mhr[:, 1] / verts_mhr[:, 2] + 540.0

# Reproject into real camera space
# Scale Z by focal ratio to preserve projection
Z_real = verts_mhr[:, 2] * fx_real / f_mhr
X_real = (u - cx_real) / fx_real * Z_real
Y_real = (v - cy_real) / fy_real * Z_real
verts_real_camera = np.stack([X_real, Y_real, Z_real], axis=1)
```

After this transform, `verts_real_camera` projects correctly with `camera.pkl` intrinsics.
Verified: reprojection error < 0.001 px, Z depth ~5.2 (matches SMPL transl Z ~5.27).

---

### Comparison

| | Approach A (re-run model) | Approach B (use pred_vertices) |
|---|---|---|
| MHR model dependency | Yes | No |
| Vertex source | Model forward pass | NPZ `pred_vertices` |
| Native space | cm, Y-up | m, Y-up (body-local) |
| Translation | `pred_cam_t * [100,-100,-100]` | Unproject/reproject transform |
| Extrinsic | `diag(0.01,-0.01,-0.01,1)` | Identity (real camera) |
| Intrinsics | Real camera (`camera.pkl`) | Real camera (`camera.pkl`) |

**Recommendation**: Use Approach B if you want to avoid the MHR model dependency. The
unproject/reproject step is cheap and gives identical 2D alignment.

---

## 4. Building the Camera object

The loader must convert `camera.pkl` into the format `scene.dataset_readers.convert_to_scene_cameras` produces.
The cleanest path:

```python
import pickle
from model import libcore

with open(camera_pkl_path, 'rb') as f:
    cam_data = pickle.load(f)

cam = libcore.Camera()
cam.w = cam_data['width']       # 1080
cam.h = cam_data['height']      # 1080
cam.fx = cam_data['camera_f'][0]  # 2664.2
cam.fy = cam_data['camera_f'][1]  # 2664.7
cam.cx = cam_data['camera_c'][0]  # 511.8
cam.cy = cam_data['camera_c'][1]  # 567.1
cam.R = cam_data['R']           # [3,3] identity
cam.setTranslation(cam_data['t'])  # [3] zeros
```

Then per frame, build a `DataVec` and call `convert_to_scene_cameras()`, same as the existing loaders.
The Camera is the **same for every frame** (static monocular camera), so it can be initialized once in `__init__`.

---

## 5. Building the image + mask

The existing `InstantAvatarDataset` loads separate RGB + mask files and concatenates them to RGBA.
Here the images are already RGBA:

```python
image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)  # [H,W,4] BGRA
# convert_to_scene_cameras expects BGRA input (it calls cv2.cvtColor(BGRA→RGBA) internally)
# So pass the raw cv2 output directly.
```

Inside `loadCam`, the image gets:
1. Resized based on `config.resolution`
2. Split into `gt_image [3,H,W]` (RGB) and `gt_alpha_mask [1,H,W]` (alpha)
3. Both normalized to float 0-1

No separate mask directory needed.

---

## 6. Building mesh_info

### Step 1: Estimate MHR focal length and transform verts to real-camera space at init

```python
fx_real, fy_real = cam_data['camera_f']  # [2664.2, 2664.7]
cx_real, cy_real = cam_data['camera_c']  # [511.8, 567.1]

# Pass 1: estimate median MHR focal across all frames
focal_estimates = []
for frm_idx in self.frm_list:
    data = np.load(mhr_raw_path(frm_idx))
    kp3d_cam = data['pred_keypoints_3d'] + data['pred_cam_t'][None, :]
    kp2d = data['pred_keypoints_2d']
    xz = kp3d_cam[:, 0] / kp3d_cam[:, 2]
    A = np.stack([xz, np.ones(len(xz))], axis=1)
    f_est = np.linalg.lstsq(A, kp2d[:, 0], rcond=None)[0][0]
    focal_estimates.append(f_est)
f_mhr = np.median(focal_estimates)

# Pass 2: transform all verts from MHR-camera to real-camera space
all_verts = []
for frm_idx in self.frm_list:
    data = np.load(mhr_raw_path(frm_idx))
    verts_mhr = data['pred_vertices'] + data['pred_cam_t'][None, :]

    # Project to 2D using MHR internal camera
    u = f_mhr * verts_mhr[:, 0] / verts_mhr[:, 2] + 540.0
    v = f_mhr * verts_mhr[:, 1] / verts_mhr[:, 2] + 540.0

    # Unproject into real camera space
    Z = verts_mhr[:, 2] * fx_real / f_mhr
    X = (u - cx_real) / fx_real * Z
    Y = (v - cy_real) / fy_real * Z
    all_verts.append(np.stack([X, Y, Z], axis=1))

self.all_verts = torch.tensor(np.stack(all_verts), dtype=torch.float32)  # [N, 18439, 3]
```

### Step 2: Get face topology

MHR `.npz` files do NOT contain faces. The face array must come from the MHR model definition.
See Section 8.1.

### Step 3: Build mesh_info at getitem time

```python
import pytorch3d.structures.meshes as py3d_meshes

# In __init__: create template for normals computation
self.mesh_py3d_template = py3d_meshes.Meshes(self.all_verts[:1], self.faces.unsqueeze(0))

# In __getitem__:
frame_mesh = self.mesh_py3d_template.update_padded(self.all_verts[idx:idx+1])
mesh_info = {
    'mesh_verts': frame_mesh.verts_packed(),          # [18439, 3]
    'mesh_norms': frame_mesh.verts_normals_packed(),  # [18439, 3]
    'mesh_faces': frame_mesh.faces_packed(),          # [F, 3]
}
```

**Performance note**: The existing `InstantAvatarDataset` pre-computes all SMPL vertices at init
(only 6,890 verts x 689 frames ≈ 57MB). With MHR at 18,439 verts x 689 frames ≈ 152MB — still
feasible to precompute. The focal estimation + unproject/reproject is pure numpy, no optimization
needed — runs in under a second for 689 frames.

---

## 7. Train/test split

No `config.json` exists in this data. You need to define splits. Options:

- **InstantAvatar convention**: Create a `config.json` alongside the data, or hardcode in the loader config YAML.
- **IMAvatar convention**: Take first N frames as train, last M as test.
- **Suggested default**: Use config YAML overrides:
  ```yaml
  dataset:
    frameset_type: mhr_people_snapshot
    train_start: 1
    train_end: 550
    train_step: 1
    test_start: 551
    test_end: 689
    test_step: 1
  ```

---

## 8. Open questions

### 8.1 MHR face topology
The MHR `.npz` files contain only vertices, not faces. The face array (triangle indices for the
18,439-vertex mesh) must come from the MHR model definition. You'll need to either:
- Extract faces from the MHR model and save as a shared file (e.g. `mhr_faces.npy`)
- Load the MHR model at init time and grab `.faces` or equivalent
- Check if the MHR codebase provides a template mesh file

**This is the single most critical missing piece.**

### 8.2 Distortion
`camera_k` is non-zero. The dataset name says "corrected" which likely means the images have
already been undistorted. Verify by projecting MHR 2D keypoints onto the image and checking
alignment. If they align well, images are undistorted and `camera_k` can be ignored.

### 8.3 Pre-computing vs. lazy loading
With 689 frames x 18,439 verts:
- Pre-compute all `verts_camera` at init: ~152 MB (fine for GPU memory)
- Pre-compute normals at init: requires running PyTorch3D mesh normals 689 times (a few seconds)
- Trade-off: init time vs. per-batch I/O. Pre-computing is strongly recommended (matches InstantAvatar pattern).

### 8.4 Scale compatibility
After the unproject/reproject transform, MHR verts end up at Z ≈ 5.2 (same depth as SMPL's
Z ≈ 5.3). Existing config values should work without rescaling.

### 8.5 cameras_extent
Currently hardcoded to `1.0` in the YAML config. Since the transformed MHR verts are at the
same scale as SMPL, this should not need adjustment.

### 8.6 MHR focal length stability
The estimated MHR focal varies per frame (~1436–1583). Using the median across all frames is
recommended for consistency (gaussian_avatar does this). The variation may cause slight
per-frame misalignment (~1-2 px) but this is acceptable for Gaussian splatting training.

---

## 9. Loader skeleton

```python
class MHRPeopleSnapshotDataset(torch.utils.data.Dataset):
    def __init__(self, config, split='train', frm_list=None):
        self.config = config
        self.split = split
        self.dat_dir = config.dat_dir
        self.cameras_extent = config.get('cameras_extent', 1.0)

        # 1. Load camera (static, shared across frames)
        self.load_camera()

        # 2. Build frame list from config or defaults
        self.build_frame_list()

        # 3. Load MHR face topology (from model or saved file)
        self.load_mhr_faces()

        # 4. Pre-compute all MHR verts in camera space + normals
        self.precompute_meshes()

    def load_camera(self):
        cam_pkl = os.path.join(self.dat_dir, 'cam000', 'camera.pkl')
        with open(cam_pkl, 'rb') as f:
            cam_data = pickle.load(f)
        cam = libcore.Camera()
        cam.w, cam.h = cam_data['width'], cam_data['height']
        cam.fx, cam.fy = cam_data['camera_f']
        cam.cx, cam.cy = cam_data['camera_c']
        cam.R = cam_data['R']
        cam.setTranslation(cam_data['t'])
        self.cam = cam

    def build_frame_list(self):
        # From config overrides or default split
        ...
        self.frm_list = [...]  # list of 1-indexed frame numbers

    def load_mhr_faces(self):
        # OPEN QUESTION: source of face topology
        # self.faces = ...  # [F, 3] int tensor
        pass

    def precompute_meshes(self):
        """Transform MHR verts from MHR-camera space to real-camera space."""
        fx_real, fy_real = self.cam.fx, self.cam.fy
        cx_real, cy_real = self.cam.cx, self.cam.cy

        # Estimate median MHR focal length from 2D/3D keypoint pairs
        focal_estimates = []
        raw_dir = os.path.join(self.dat_dir, 'cam000', 'mhr', 'raw')
        for frm_idx in self.frm_list:
            data = np.load(os.path.join(raw_dir, f'{frm_idx:06d}.npz'))
            kp3d_cam = data['pred_keypoints_3d'] + data['pred_cam_t'][None, :]
            xz = kp3d_cam[:, 0] / kp3d_cam[:, 2]
            A = np.stack([xz, np.ones(len(xz))], axis=1)
            f_est = np.linalg.lstsq(A, data['pred_keypoints_2d'][:, 0], rcond=None)[0][0]
            focal_estimates.append(f_est)
        f_mhr = np.median(focal_estimates)

        # Transform verts: MHR-camera-space → real-camera-space via unproject/reproject
        all_verts = []
        for frm_idx in tqdm(self.frm_list, desc='Loading MHR meshes'):
            data = np.load(os.path.join(raw_dir, f'{frm_idx:06d}.npz'))
            verts_mhr = data['pred_vertices'] + data['pred_cam_t'][None, :]

            # Project to 2D with MHR internal camera (f_mhr, cx=cy=540)
            u = f_mhr * verts_mhr[:, 0] / verts_mhr[:, 2] + 540.0
            v = f_mhr * verts_mhr[:, 1] / verts_mhr[:, 2] + 540.0

            # Unproject into real camera space
            Z = verts_mhr[:, 2] * fx_real / f_mhr
            X = (u - cx_real) / fx_real * Z
            Y = (v - cy_real) / fy_real * Z
            all_verts.append(np.stack([X, Y, Z], axis=1))

        self.all_verts = torch.tensor(np.stack(all_verts), dtype=torch.float32)  # [N, 18439, 3]
        self.mesh_py3d_template = py3d_meshes.Meshes(self.all_verts[:1], self.faces.unsqueeze(0))

    def __len__(self):
        return len(self.frm_list)

    def __getitem__(self, idx):
        frm_idx = self.frm_list[idx]

        # Image (RGBA → BGRA for convert_to_scene_cameras)
        image_path = os.path.join(self.dat_dir, 'cam000', 'images', f'{frm_idx:06d}.png')
        image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)  # BGRA

        # Build scene camera
        color_frames = libcore.DataVec()
        color_frames.cams = [self.cam]
        color_frames.frames = [image]
        color_frames.images_path = [image_path]
        scene_cameras = convert_to_scene_cameras(color_frames, self.config)

        # Mesh
        frame_mesh = self.mesh_py3d_template.update_padded(self.all_verts[idx:idx+1])
        mesh_info = {
            'mesh_verts': frame_mesh.verts_packed(),
            'mesh_norms': frame_mesh.verts_normals_packed(),
            'mesh_faces': frame_mesh.faces_packed(),
        }

        return {
            'idx': idx,
            'frm_idx': frm_idx,
            'color_frames': color_frames,
            'scene_cameras': scene_cameras,
            'cameras_extent': self.cameras_extent,
            'mesh_info': mesh_info,
        }
```

---

## 10. Registration in the factory

In `dataset/dataset_helper.py:make_frameset_data()`:

```python
elif dataset_config.frameset_type == 'mhr_people_snapshot':
    from .mhr_people_snapshot_data import MHRPeopleSnapshotDataset
    frameset = MHRPeopleSnapshotDataset(dataset_config, split=split, frm_list=frm_list)
```

Config overlay `configs/mhr_people_snapshot.yaml`:

```yaml
dataset:
  frameset_type: mhr_people_snapshot
  train_start: 1
  train_end: 550
  train_step: 1
  test_start: 551
  test_end: 689
  test_step: 1

model:
  with_mesh_scaling: False

optim:
  lambda_scaling: 1.0
```
