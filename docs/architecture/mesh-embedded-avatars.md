# Mesh-Embedded Avatar System

The core innovation of SplattingAvatar: 3D Gaussian primitives are anchored to mesh triangle surfaces via barycentric coordinates and deform with the mesh. This enables pose-dependent rendering while maintaining real-time performance.

## Key Abstractions

- `SplattingAvatarModel` in `model/splatting_avatar_model.py` - Gaussian model with mesh embedding (inherits `GaussianBase`)
- `SplattingAvatarOptimizer` in `model/splatting_avatar_optim.py` - Optimizer with triangle walking (inherits `LossBase`)
- `PhongSurfacePy3d` in `model/simple_phongsurf/simple_phongsurf/phongsurf_py3d.py` - Surface point finding and triangle walking
- `PerVertQuaternion` in `utils/map.py` - Per-vertex rotation computation for mesh deformation

## Embedding Representation

Each Gaussian stores:
- `sample_fidxs[N]` - Which triangle face it's on
- `sample_bary[N, 3]` - Barycentric coordinates `(u, v, w)` on that triangle
- `_xyz[N, 3]` - When `xyz_as_uvd=True`: stored as `(u_offset, v_offset, depth)` instead of world XYZ

Position reconstruction:
```
base_xyz = sample_bary @ triangle_vertices[sample_fidxs]   # point on surface
base_normal = sample_bary @ triangle_normals[sample_fidxs]  # surface normal
get_xyz = base_xyz + base_normal * _xyz[..., -1]            # offset along normal
```

## Data Flow

### Initialization (`create_from_canonical`)
1. Store canonical mesh: `cano_verts`, `cano_norms`, `cano_faces`
2. Sample N points on mesh triangles via `sample_bary_on_triangles()`
3. Initialize `sample_fidxs` and `sample_bary`
4. Create `PhongSurfacePy3d` for triangle walking
5. Create `PerVertQuaternion` for deformation tracking
6. If `xyz_as_uvd`: set `_xyz` to zeros (pure surface embedding)

### Per-frame Update (`update_to_posed_mesh`)
1. Receive `mesh_info` with posed vertices/normals
2. Compute per-vertex quaternions via `PerVertQuaternion`
3. Interpolate per-triangle quaternions at Gaussian positions via barycentric weighting
4. These quaternions rotate Gaussian orientations to follow mesh deformation

### Rendering (`render_to_camera`)
1. `get_xyz`: Compute world positions from mesh embedding + normal offset
2. `get_rotation`: `quaternion_multiply(base_quat, _rotation)` - mesh rotation composed with local rotation
3. `get_scaling`: `scaling_activation(_scaling) * _face_scaling` (optional per-face scaling)
4. Pass to standard Gaussian rasterizer

### Triangle Walking (`walking_on_triangles`)
Periodically (every `triangle_walk_interval` iterations):
1. Compute target positions from current `_xyz` offsets
2. Use `PhongSurfacePy3d.triwalk_update()` to walk Gaussians across mesh surface
3. Update `sample_fidxs` and `sample_bary` to new triangle positions
4. Reset UV optimizer state to prevent stale gradients

The C++ kernel `triwalk.Triwalk(F)` handles the actual mesh traversal.

### Densification
When splitting/cloning Gaussians:
1. New Gaussians inherit parent's face index and barycentric coordinates
2. If `xyz_as_uvd`: Use `PhongSurfacePy3d.find_corres_spt()` to find surface embedding for new positions
3. Extend `sample_fidxs` and `sample_bary` arrays accordingly

## Key Configuration

| Config Key | Default | Effect |
|---|---|---|
| `model.xyz_as_uvd` | True | Store positions as UVD (surface-relative) vs world XYZ |
| `model.with_mesh_scaling` | True (head) / False (body) | Per-face scaling from mesh deformation |
| `model.num_init_samples` | 10000 | Initial Gaussians sampled on mesh |
| `model.max_n_gauss` | -1 (unlimited) | Cap on total Gaussian count |
| `optim.triangle_walk_interval` | 100 | Iterations between triangle walk updates |
| `optim.densify_grad_threshold` | 0.0002 | Gradient threshold for densification |

## Key Files

| File | Role |
|---|---|
| `model/splatting_avatar_model.py` | Mesh-embedded Gaussian model |
| `model/splatting_avatar_optim.py` | Optimizer with triangle walking |
| `model/gauss_base.py` | Base class: Gaussian parameters, rendering, save/load |
| `model/simple_phongsurf/` | C++/Python triangle walking implementation |
| `utils/map.py` | `PerVertQuaternion`, mesh deformation math |
| `utils/general_utils.py` | Barycentric sampling, quaternion ops |

## Non-obvious Patterns

- `with_mesh_scaling` is True for head avatars (FLAME) but False for body avatars (SMPL) - the FLAME mesh deforms more locally so per-face scaling helps [INFERRED]
- Triangle walking resets optimizer state for UV parameters after each walk to prevent accumulated gradients from pre-walk positions [OBSERVED]
- SH color evaluation applies inverse mesh rotation to view direction: this makes color view-dependent in canonical space rather than posed space [OBSERVED in `gaussian_renderer/__init__.py`]
- The `_face_scaling` tensor is computed as the ratio of deformed to canonical face areas [OBSERVED]
