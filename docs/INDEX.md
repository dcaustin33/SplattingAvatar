# Documentation Index

## About this project
SplattingAvatar creates photorealistic, real-time human avatars by embedding 3D Gaussian Splatting primitives onto parametric mesh surfaces (SMPL for bodies, FLAME for heads). Gaussians are anchored via barycentric coordinates and deform with the mesh through linear blend skinning, enabling novel-pose rendering at real-time speeds.

## Quick navigation

**"I need to understand the overall system"**
-> Read [Architecture Overview](architecture/overview.md)

**"I need to add a new body model or dataset format"**
-> Read [Data Loading Pipeline](architecture/data-loading.md) and [Body Models & Rigging](architecture/body-models.md)

**"I need to understand how Gaussians are embedded on meshes"**
-> Read [Mesh-Embedded Avatars](architecture/mesh-embedded-avatars.md)

**"I need to modify rendering, densification, or loss computation"**
-> Read [Gaussian Splatting Core](architecture/gaussian-core.md)

**"I need to understand config, cameras, or utilities"**
-> Read [Cross-Cutting Concerns](architecture/cross-cutting.md)

**"I see something in the code I don't understand or want to know what's undocumented"**
-> Read [Open Questions](decisions/open-questions.md)

## Subsystems at a glance

| Subsystem | Purpose | Key entry point |
|-----------|---------|-----------------|
| [Data Loading](architecture/data-loading.md) | Load images + body model params, produce mesh_info | `dataset/dataset_helper.py:make_frameset_data()` |
| [Mesh-Embedded Avatars](architecture/mesh-embedded-avatars.md) | Anchor Gaussians on mesh via barycentric coords, deform with pose | `model/splatting_avatar_model.py:SplattingAvatarModel` |
| [Body Models](architecture/body-models.md) | SMPL/FLAME parametric models, LBS deformation | `model/smplx_utils/smplx_utils.py:create_smplx_model()` |
| [Gaussian Core](architecture/gaussian-core.md) | Base Gaussian parameters, rendering, densification | `model/gauss_base.py:GaussianBase` |
| [Cross-Cutting](architecture/cross-cutting.md) | Config system, cameras, libcore utilities | `model/libcore/` |
