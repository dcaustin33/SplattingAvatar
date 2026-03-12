# Body Models & Rigging

The system supports two parametric body models: SMPL for full-body avatars and FLAME for head avatars. Both produce deformed meshes via Linear Blend Skinning (LBS) from pose and shape parameters.

## Key Abstractions

- `SMPL` class in `model/smplx_utils/smplx/body_models.py` - Full body model (23 joints, 6890 vertices)
- `FLAME` class in `model/imavatar/flame.py` - Head model (15 joints, 5335 vertices)
- `lbs()` function in `model/smplx_utils/smplx/lbs.py` - Core LBS implementation
- `create_smplx_model()` in `model/smplx_utils/smplx_utils.py` - Factory for body model creation
- `PerVertQuaternion` in `utils/map.py` - Computes per-vertex rotations from mesh deformation

## SMPL Pipeline

```
Input: betas[1,10], body_pose[1,69], global_orient[1,3], transl[1,3]
  │
  ├── Shape blend: v_shaped = v_template + blend_shapes(betas, shapedirs)
  ├── Joint regression: J = J_regressor @ v_shaped
  ├── Pose blend: pose_offsets = (rot_mats[:, 1:] - I) @ posedirs
  ├── Posed verts: v_posed = v_shaped + pose_offsets
  ├── Forward kinematics: joint transforms A = batch_rigid_transform(rot_mats, J, parents)
  ├── Skinning: T = lbs_weights @ A (per-vertex transform)
  └── Output: vertices = T @ [v_posed, 1]
```

- Model files: `model/smplx_utils/smplx_models/smpl/SMPL_FEMALE.pkl`, `SMPL_MALE.pkl`
- Axis-angle to rotation: `batch_rodrigues()` converts `[N, 3]` axis-angle to `[N, 3, 3]` matrices
- 72 DOF total: 3 (global orient) + 23*3 (joint rotations)

## FLAME Pipeline

```
Input: shape_params[1,100], expression_params[1,50], full_pose[1,15]
  │
  ├── Shape: v = v_template + shape_dirs @ betas + expression_dirs @ expression
  ├── Pose processing: full_pose split into [global, neck, jaw, eyes]
  ├── LBS deformation (similar to SMPL)
  └── Output: vertices (at 4x standard scale)
```

- Model file: `model/imavatar/FLAME2020/generic_model.pkl`
- Pose format: `[3 global, 3 neck, 3 jaw, 6 eye]` = 15 DOF
- Has expression blendshapes (50 coefficients) in addition to pose/shape
- `forward_pts()` method can skin arbitrary points (not just template vertices)

## Per-Vertex Quaternion System

For mesh-embedded Gaussians to follow the mesh deformation, the system computes rotation quaternions at each vertex:

1. `calc_per_face_Rt()` - For each triangle, compute the rotation from canonical to deformed triangle
2. `calc_per_vert_quaternion()` - Average face rotations weighted by triangle area to get per-vertex rotation
3. At each Gaussian, interpolate vertex quaternions via barycentric coordinates

This is implemented as `PerVertQuaternion` module in `utils/map.py`, used by `SplattingAvatarModel.update_to_posed_mesh()`.

## Model-Agnostic Interface

The downstream avatar model (`SplattingAvatarModel`) never imports SMPL or FLAME directly. It only receives `mesh_info`:

```python
mesh_info = {
    'mesh_verts': tensor[V, 3],   # posed vertex positions
    'mesh_norms': tensor[V, 3],   # posed vertex normals
    'mesh_faces': tensor[F, 3],   # face indices (same topology always)
}
```

This abstraction means **any body model** that can produce vertices + normals + faces is compatible.

## Key Files

| File | Role |
|---|---|
| `model/smplx_utils/smplx/body_models.py` | SMPL/SMPLX class definitions |
| `model/smplx_utils/smplx/lbs.py` | Linear blend skinning implementation |
| `model/smplx_utils/smplx_utils.py` | Factory functions, coordinate conversion |
| `model/imavatar/flame.py` | FLAME head model |
| `model/imavatar/lbs.py` | FLAME-specific LBS variant |
| `utils/map.py` | Per-vertex quaternions, mesh deformation math |

## Adding a New Body Model

To integrate a new rig (e.g., Momentum):

1. Implement a model class with a `forward()` that returns vertices given pose/shape params
2. Create a dataset loader that reads the new format's pose parameters and calls the model
3. Return `mesh_info` from `__getitem__()` - the avatar model handles the rest
4. The canonical mesh (first frame) must have consistent topology across all frames
