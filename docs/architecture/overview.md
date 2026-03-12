# Architecture Overview

SplattingAvatar is a CVPR 2024 system that creates photorealistic, real-time human avatars by embedding 3D Gaussian Splatting (3DGS) primitives onto parametric mesh surfaces (SMPL for bodies, FLAME for heads). Gaussians are anchored via barycentric coordinates on mesh triangles and deform with the mesh through linear blend skinning (LBS), enabling novel pose rendering.

## Tech Stack

- **Language**: Python 3.9 + C++/pybind11 (triangle walking kernel)
- **Framework**: PyTorch 1.13, PyTorch3D (mesh ops, quaternions)
- **Rendering**: diff-gaussian-rasterization (CUDA), simple-knn
- **Body Models**: SMPL (body, 6890 verts), FLAME (head, 5335 verts), SMPLX (extended)
- **Config**: OmegaConf (YAML configs with CLI overrides)
- **Geometry**: libigl (mesh operations), trimesh

## Subsystem Map

```
                    ┌─────────────────────┐
                    │   Training Scripts   │
                    │  train_splatting_    │
                    │  avatar.py           │
                    └────────┬────────────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
    ┌─────────▼──────┐ ┌────▼─────┐ ┌──────▼──────────┐
    │ Data Loading    │ │ Gaussian │ │ Mesh-Embedded   │
    │ Pipeline        │ │ Renderer │ │ Avatar Model    │
    │                 │ │          │ │                  │
    │ dataset/        │ │ gaussian │ │ SplattingAvatar  │
    │ IMAvatar        │ │ _renderer│ │ Model + Optim    │
    │ InstantAvatar   │ │          │ │ PhongSurface     │
    │ Frameset        │ └──────────┘ │ TriangleWalk     │
    └────────┬────────┘              └───────┬──────────┘
             │                               │
    ┌────────▼────────────────────────────────▼──────────┐
    │              Body Models & Rigging                  │
    │  SMPL (smplx_utils/) │ FLAME (imavatar/)           │
    │  Linear Blend Skinning │ Per-vertex Quaternions     │
    └────────────────────────────────────────────────────┘
```

**Data flow**: Dataset loads images + body model params per frame -> body model produces posed mesh -> SplattingAvatar embeds Gaussians on mesh via barycentric coords -> renderer produces image -> loss backpropagates through Gaussians and mesh embedding.

## Key Architectural Patterns

- **Factory pattern** for datasets: `frameset_type` config key dispatches to `IMavatarDataset`, `InstantAvatarDataset`, or `FramesetDataset` [OBSERVED]
- **Inheritance hierarchy** for Gaussian models: `GaussianBase` -> `StandardGaussModel` (static) / `SplattingAvatarModel` (mesh-embedded) [OBSERVED]
- **Separate model/optimizer** pattern: Model holds parameters, Optimizer wraps Adam + densification + loss computation (both inherit from different bases) [OBSERVED]
- **Canonical-to-posed deformation**: All Gaussians live in canonical mesh space; posed mesh is computed per-frame via LBS, then Gaussians follow via quaternion interpolation [OBSERVED]
- **Config composition**: Multiple YAML files merged via OmegaConf (e.g., `splatting_avatar.yaml;instant_avatar.yaml`) with CLI overrides [OBSERVED]

## Shared Conventions

- `mesh_info` dict is the universal mesh exchange format: `{mesh_verts, mesh_norms, mesh_faces}` [OBSERVED]
- Camera coordinate system: w2c matrices, R stored transposed for CUDA column-major [OBSERVED]
- Images stored as `[C, H, W]` float tensors in 0-1 range [OBSERVED]
- Frame indices zero-padded to 4-6 digits depending on dataset format [OBSERVED]

## External Dependencies

- **diff-gaussian-rasterization**: CUDA-based Gaussian splatting rasterizer (git submodule)
- **simple-knn**: KNN for point cloud operations (git submodule)
- **FLAME 2020**: Head model (`model/imavatar/FLAME2020/generic_model.pkl`) - must be downloaded
- **SMPL**: Body model (`model/smplx_utils/smplx_models/smpl/`) - must be downloaded
