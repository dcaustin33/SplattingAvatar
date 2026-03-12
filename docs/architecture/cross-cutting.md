# Cross-Cutting Concerns

## Configuration System

Uses OmegaConf with YAML files. Multiple configs can be composed by semicolon separation:

```bash
--config "configs/splatting_avatar.yaml;configs/instant_avatar.yaml"
```

Later files override earlier ones. CLI args override everything:
```bash
python train_splatting_avatar.py ... model.max_n_gauss=300000
```

Config loading: `libcore.load_from_config(config_paths, cli_args)` in `model/libcore/omegaconf_utils.py`.

Top-level config sections:
- `dataset.*` - Data loading params (`frameset_type`, `dat_dir`, `resolution`, `num_for_train`)
- `model.*` - Gaussian model params (`sh_degree`, `xyz_as_uvd`, `with_mesh_scaling`, `max_n_gauss`)
- `pipe.*` - Pipeline flags (`convert_SHs_python`, `compute_cov3D_python`, `debug`)
- `optim.*` - Training params (learning rates, densification schedule, loss weights)

## libcore Utilities (`model/libcore/`)

Shared library used throughout:

| Module | Purpose |
|---|---|
| `camera.py` | Camera class with intrinsics/extrinsics, projection functions |
| `mesh_data.py` | `MeshCpu` class - mesh I/O (OBJ, PLY), normals, colors |
| `data_vec.py` | `DataVec` - paired camera+image data, parallel loading |
| `transform.py` | 3D transform operations (project, unproject, depth/disparity) |
| `img_utils.py` | Image read/write, tensor conversion |
| `json_utils.py` | JSON serialization helpers |
| `ply_utils.py` | PLY file I/O |
| `obj_utils.py` | OBJ file I/O |
| `timer.py` | CUDA-aware timing/profiling |
| `omegaconf_utils.py` | Config loading and merging |
| `comm_utils.py` | Communication utilities |

## Camera System

Two camera representations coexist:

1. **`libcore.Camera`** (`model/libcore/camera.py`) - Used during data loading
   - Stores: `fx, fy, cx, cy, R, c` (camera center)
   - Supports intrinsic scaling, projection operations

2. **`scene.Camera`** (`scene/cameras.py`) - Used during rendering
   - Stores: precomputed projection matrices, image tensors on device
   - Supports both FOV-based and intrinsics-based projection
   - Created from libcore cameras via `convert_to_scene_cameras()`

Conversion: `scene/dataset_readers.py:convert_to_scene_cameras()` bridges the two.

## Coordinate Systems

- Cameras: OpenCV convention (X-right, Y-down, Z-forward) [INFERRED]
- IMAvatar data: Y and Z axes flipped during loading [OBSERVED]
- SMPL: Standard body model coordinates
- FLAME: 4x scale factor in vertex positions [OBSERVED]
- Gaussian rasterizer: Expects column-major R (hence R is stored transposed) [OBSERVED]

## Checkpoint Format

Saved by optimizers at `{model_path}/point_cloud/iteration_{N}/`:
- `point_cloud.ply` - Standard 3DGS PLY with all Gaussian parameters
- `embedding.json` - Mesh embedding data (face indices, barycentric coords, canonical mesh path)
- `gt_image.jpg`, `render.jpg` - Visual snapshots
- `config.yaml` - Copy of training config
