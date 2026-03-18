# SplattingAvatar Training Pipeline

How the system goes from a posed body mesh to rendered Gaussians, and what gets optimized along the way.

## Overview

Gaussians are anchored to triangle faces on a parametric mesh (SMPL, FLAME, etc). The mesh handles gross deformation; optimization learns fine surface detail. The model is body-model-agnostic — it only consumes a `mesh_info` dict.

## Forward Pipeline

### 1. Canonical Mesh Initialization (once)

The first frame's mesh becomes the **canonical reference**:

```python
cano_mesh = frameset_train[0]['mesh_info']
gs_model.create_from_canonical(cano_mesh)
```

This does:
- Stores canonical vertices, normals, and faces
- Precomputes per-triangle TBN frames and face areas (`PerVertQuaternion` in `utils/map.py`)
- Builds a `PhongSurfacePy3d` for triangle walking
- Randomly samples ~10k points on the mesh surface, each defined by:
  - `sample_fidxs[N]` — which triangle face
  - `sample_bary[N, 3]` — barycentric coordinates within that triangle
- Initializes all learnable `_xyz` to zeros (positions are normal-direction offsets, not world coords)

### 2. Per-Frame Pose Update

Each training iteration provides a new posed mesh:

```python
gs_model.update_to_posed_mesh(batch['mesh_info'])
```

This computes:
1. **Per-face rotations** — compares each triangle in canonical vs posed space to get a 4x4 rigid transform per face
2. **Per-vertex quaternions** — area-weighted average of adjacent face rotations, stored as `tri_quats[F, 3, 4]`
3. **Face area ratios** — posed/canonical face areas for optional scale adjustment

### 3. Gaussian Properties at Render Time

Properties are computed on-the-fly from the posed mesh + learned parameters:

**Position:**
```
anchor_point = barycentric_interp(posed_verts, faces, face_idx, bary_coords)
surface_normal = barycentric_interp(posed_norms, faces, face_idx, bary_coords)
world_position = anchor_point + surface_normal * learned_depth
```

**Rotation:**
```
mesh_rotation = barycentric_interp(per_vert_quaternions[face_idx], bary_coords)
world_rotation = mesh_rotation * learned_local_rotation
```

**Scaling:** base learned scale, optionally multiplied by face area change ratio.

**Color, opacity:** used directly (no mesh dependence).

### 4. Rendering

Standard 3D Gaussian Splatting rasterization with the posed properties above.

## What Gets Optimized

Each Gaussian has these learnable parameters:

| Parameter | Shape | Meaning |
|---|---|---|
| `_xyz` | `[N, 3]` | UV delta (first 2) + normal depth offset `d` (last 1). Only `d` affects position directly; UV deltas are consumed by triangle walking. |
| `_rotation` | `[N, 4]` | Local rotation quaternion, composed with mesh-derived rotation |
| `_scaling` | `[N, 3]` | Log-space scale of Gaussian ellipsoid |
| `_features_dc` | `[N, 1, 3]` | Base spherical harmonic color |
| `_features_rest` | `[N, K, 3]` | Higher-order SH color coefficients |
| `_opacity` | `[N, 1]` | Logit-space opacity |

The mesh embedding (`sample_fidxs`, `sample_bary`) is **not** directly in the optimizer — it's updated by triangle walking.

### Triangle Walking

Periodically during training, the UV deltas accumulated in `_xyz[:, :2]` are consumed by a C++ kernel that "walks" each Gaussian across triangle edges. After walking:
- `sample_fidxs` and `sample_bary` are updated to the new triangle
- `_xyz[:, :2]` is reset to zero

This lets Gaussians slide across the mesh surface rather than being stuck on their initial triangle.

### Adaptive Density Control

Standard 3DGS densification (clone/split) and pruning, adapted for mesh embedding:
- New Gaussians from splitting are re-embedded on the mesh via triangle walking
- Cloned Gaussians inherit the parent's face index and barycentric coords
- Pruned Gaussians have their embedding entries removed

## What the Dataset Must Provide

Each `__getitem__` returns:

```python
{
    'mesh_info': {
        'mesh_verts': tensor[V, 3],   # posed vertex positions
        'mesh_norms': tensor[V, 3],   # posed vertex normals
        'mesh_faces': tensor[F, 3],   # face indices (int, same every frame)
    },
    'scene_cameras': [camera],         # scene.Camera objects
    'cameras_extent': float,
    'frm_idx': int,
}
```

### Constraints
- **Fixed topology**: `mesh_faces` must be identical across all frames
- **Normals required**: the UVD offset representation depends on them
- **Frame 0 = canonical**: all embeddings and quaternion transfers reference it

### To add a new body model

1. Create `dataset/your_model_data.py` — produce `mesh_info` from your pose parameters
2. Register in `dataset/dataset_helper.py:make_frameset_data()`
3. Create `configs/your_model.yaml` with `dataset.frameset_type: your_model`

Everything downstream (Gaussian model, optimizer, renderer) works unchanged.
