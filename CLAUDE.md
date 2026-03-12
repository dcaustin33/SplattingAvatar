# SplattingAvatar - Agent Guide

## What this project is
CVPR 2024 paper implementation: real-time human avatars via 3D Gaussian Splatting embedded on parametric mesh surfaces (SMPL bodies, FLAME heads). Gaussians are anchored to mesh triangles with barycentric coordinates and follow mesh deformation through LBS.

## Architecture docs
See `docs/` for full architecture documentation. Key files:
- `docs/INDEX.md` - Navigation index
- `docs/architecture/overview.md` - System overview and subsystem map
- `docs/decisions/open-questions.md` - Unresolved questions

## Key concepts
- **mesh_info**: The universal mesh exchange dict `{mesh_verts[V,3], mesh_norms[V,3], mesh_faces[F,3]}`. All dataset loaders produce this; the avatar model consumes it. This is the integration seam between body models and the Gaussian embedding.
- **frameset_type**: Config key that selects dataset loader (`imavatar` for FLAME heads, `instant_avatar` for SMPL bodies, `frameset` for generic).
- **xyz_as_uvd**: When True (default), Gaussian positions are stored as barycentric offsets + normal depth rather than world XYZ.
- **Triangle walking**: Periodic optimization step that re-embeds Gaussians on mesh surface via C++ kernel.

## Critical file map

### Entry points
- `train_splatting_avatar.py` - Main training script (mesh-embedded avatars)
- `train_frameset_3dgs.py` - Standard 3DGS training (no mesh embedding)
- `eval_splatting_avatar.py` - Evaluation on test set
- `eval_animate.py` - Novel pose animation evaluation

### Dataset loaders (add new formats here)
- `dataset/dataset_helper.py` - **Factory function** `make_frameset_data()` dispatches on `frameset_type`
- `dataset/imavatar_data.py` - FLAME head data (`flame_params.json`)
- `dataset/instant_avatar_reader.py` - SMPL body data (`config.json` + `poses.npz`)
- `dataset/framest_data.py` - Generic frameset data

### Model (Gaussian embedding on mesh)
- `model/gauss_base.py` - Base Gaussian model (parameters, rendering, PLY I/O)
- `model/splatting_avatar_model.py` - **Core**: mesh-embedded Gaussians with barycentric coords
- `model/splatting_avatar_optim.py` - Optimizer with triangle walking
- `model/loss_base.py` - Loss computation (L1, SSIM, LPIPS, scaling reg)

### Body models (add new rigs here)
- `model/smplx_utils/smplx_utils.py` - SMPL model factory and utilities
- `model/smplx_utils/smplx/body_models.py` - SMPL/SMPLX class (LBS-based deformation)
- `model/imavatar/flame.py` - FLAME head model

### Config
- `configs/splatting_avatar.yaml` - Base config (FLAME/IMAvatar default)
- `configs/instant_avatar.yaml` - Override for SMPL/PeopleSnapshot
- Configs are composed: `--config "base.yaml;overlay.yaml"`, CLI args override everything

## How to add a new body model / dataset variant

The system is designed so the avatar model is **body-model-agnostic**. It only consumes `mesh_info`. To add support for a new rig (e.g., Momentum):

### Step 1: Create a dataset loader
Create `dataset/momentum_data.py` with a class implementing `torch.utils.data.Dataset`:
```python
class MomentumDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_config, split='train'):
        # Load your pose/shape params, camera data, image paths
        # Initialize your body model
        pass

    def __getitem__(self, idx):
        # Must return dict with at minimum:
        return {
            'frm_idx': frame_number,
            'scene_cameras': [scene_camera],  # scene.Camera objects
            'cameras_extent': float,
            'mesh_info': {
                'mesh_verts': tensor[V, 3],  # posed vertices
                'mesh_norms': tensor[V, 3],  # posed normals
                'mesh_faces': tensor[F, 3],  # face indices (int)
            }
        }
```

### Step 2: Register in factory
In `dataset/dataset_helper.py:make_frameset_data()`, add your new type:
```python
elif dataset_config.frameset_type == 'momentum':
    from dataset.momentum_data import MomentumDataset
    return MomentumDataset(dataset_config, split=split)
```

### Step 3: Create config overlay
Create `configs/momentum.yaml`:
```yaml
dataset:
  frameset_type: momentum
model:
  with_mesh_scaling: False  # or True, depending on rig
optim:
  lambda_scaling: 1.0
```

### Step 4: Use it
```bash
python train_splatting_avatar.py \
  --config "configs/splatting_avatar.yaml;configs/momentum.yaml" \
  --dat_dir /path/to/data
```

### Important constraints
- **Consistent topology**: All frames must have the same vertex count and face connectivity
- **Canonical mesh**: The first frame's mesh is used as canonical reference for Gaussian embedding
- **Normals required**: Per-vertex normals are needed for the UVD offset representation
- Camera conversion uses `scene/dataset_readers.py:convert_to_scene_cameras()` - your loader should produce `libcore.DataVec` or call this conversion directly

## Build & run
```bash
conda activate splatting
# Training (head/FLAME):
python train_splatting_avatar.py --config configs/splatting_avatar.yaml --dat_dir /path/to/subject
# Training (body/SMPL):
python train_splatting_avatar.py --config "configs/splatting_avatar.yaml;configs/instant_avatar.yaml" --dat_dir /path/to/subject
# Eval:
python eval_splatting_avatar.py --config <same_config> --dat_dir /path/to/checkpoint
```

## Code conventions
- OmegaConf for all configuration (YAML + CLI overrides)
- Images as `[C, H, W]` float tensors in 0-1 range
- Camera R stored transposed (CUDA column-major convention)
- Quaternions in `(w, x, y, z)` format
- No automated tests exist in the repo
