# Data Loading Pipeline

The dataset system loads multi-view images with corresponding body model parameters (SMPL or FLAME poses) and produces per-frame `mesh_info` dicts and scene cameras for training. The `frameset_type` config key selects which loader to use.

## Key Abstractions

- `make_frameset_data()` in `dataset/dataset_helper.py` - Factory function dispatching on `frameset_type`
- `make_dataloader()` in `dataset/dataset_helper.py` - Creates PyTorch DataLoader with custom collate
- `BatchSampler` in `dataset/dataset_helper.py` - PSNR-based importance sampling (harder frames sampled more)
- `convert_to_scene_cameras()` in `scene/dataset_readers.py` - Converts libcore cameras to scene Camera objects

## Dataset Formats

| `frameset_type` | Class | Body Model | Config Source | Key Files |
|---|---|---|---|---|
| `imavatar` | `IMavatarDataset` | FLAME | `flame_params.json` | `dataset/imavatar_data.py` |
| `instant_avatar` | `InstantAvatarDataset` | SMPL | `config.json` + `cameras.npz` + `poses.npz` | `dataset/instant_avatar_reader.py` |
| `frameset` / `color_frames` | `FramesetDataset` | SMPLX | `all_smplx.pt` + frame dirs | `dataset/framest_data.py` |

### IMAvatar Format (FLAME heads)

```
dat_dir/
├── flame_params.json    # intrinsics, shape_params, per-frame pose+expression+world_mat
└── images/              # PNG images (or /image/)
```

- `flame_params.json` contains: normalized intrinsics `[fx, fy, cx, cy]`, shape params `[1, 100]`, per-frame `{file_path, world_mat[3x4], pose[15], expression[50]}`
- FLAME model hardcoded at `model/imavatar/FLAME2020/generic_model.pkl`
- Pose format: `[3 global_orient, 3 neck, 3 jaw, 6 eye]`
- Train/test split via `num_for_train` config (negative = "all but last N")

### InstantAvatar Format (SMPL bodies)

```
dat_dir/
├── config.json          # gender, train/test split ranges
├── cameras.npz          # intrinsic[3x3], extrinsic[4x4], height, width
├── poses.npz            # betas[N,10], thetas[N,72] or body_pose+global_orient, transl[N,3]
├── poses/               # optional refined poses (anim_nerf_train.npz, anim_nerf_test.npz)
├── images/              # image_XXXX.png
└── masks/               # mask_XXXX.png
```

- Single camera (monocular video), SMPL params per frame
- Supports refined poses from AnimatableNeRF in `poses/` subdirectory
- Images combined with masks as RGBA

### Frameset Format (generic)

```
dat_dir/
├── train.txt / test.txt     # frame index lists
├── all_smplx.pt             # optional SMPLX params
└── XXXXXX/                  # 6-digit frame dirs
    └── color_frames/        # libcore DataVec (cams.json + images)
```

## Data Flow

```
Dataset.__getitem__(idx) returns:
├── frm_idx: int              # actual frame number
├── scene_cameras: [Camera]   # scene camera objects ready for rendering
├── cameras_extent: float     # normalization factor
└── mesh_info: dict           # {mesh_verts[V,3], mesh_norms[V,3], mesh_faces[F,3]}
```

`mesh_info` is produced by running the body model forward pass:
- IMAvatar: `FLAME.forward(shape, expression, full_pose)` -> vertices -> pytorch3d normals
- InstantAvatar: `SMPL.forward(betas, body_pose, global_orient, transl)` -> vertices -> pytorch3d normals

## Key Files

| File | Role |
|---|---|
| `dataset/dataset_helper.py` | Factory, DataLoader, BatchSampler |
| `dataset/imavatar_data.py` | FLAME/head dataset loader |
| `dataset/instant_avatar_reader.py` | SMPL/body dataset loader |
| `dataset/framest_data.py` | Generic frameset loader |
| `scene/dataset_readers.py` | Camera conversion utilities |
| `scene/cameras.py` | Camera class with projection matrices |
| `scripts/preprocess_PeopleSnapshot.py` | PeopleSnapshot -> InstantAvatar format converter |

## Non-obvious Patterns

- Camera R is stored **transposed** due to CUDA column-major convention in the Gaussian rasterizer [OBSERVED]
- IMAvatar Y/Z axes are flipped during loading: `R[1:, :] *= -1`, `T[1:] *= -1` [OBSERVED]
- FLAME outputs mesh at 4x standard scale [OBSERVED, noted in code comments]
- `BatchSampler.sample_cdf()` uses inverse PSNR weighting so harder frames are trained more [OBSERVED]
- `FramesetDataset` uses a `CacheBuffer` to avoid reloading recently accessed frames [OBSERVED]

## Adding a New Dataset Format

To add a new body model or dataset variant:

1. Create a new dataset class (e.g., `MomentumDataset`) implementing `__getitem__` that returns the standard batch dict with `mesh_info`
2. Add the new `frameset_type` string to the dispatch in `make_frameset_data()`
3. Implement the body model forward pass to produce `mesh_verts`, `mesh_norms`, `mesh_faces`
4. Optionally create a new config YAML overlay (like `configs/instant_avatar.yaml`)

The downstream model (`SplattingAvatarModel`) is body-model-agnostic - it only consumes `mesh_info`.
