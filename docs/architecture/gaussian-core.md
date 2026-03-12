# Gaussian Splatting Core

The foundational 3D Gaussian Splatting implementation: parameter storage, rendering, densification, and optimization.

## Key Abstractions

- `GaussianBase` in `model/gauss_base.py` - Base class for all Gaussian models
- `StandardGaussModel` in `model/std_gauss_model.py` - Static 3DGS (no mesh embedding)
- `StandardGaussOptimizer` in `model/std_gauss_optim.py` - Adam optimizer + densification
- `LossBase` in `model/loss_base.py` - Loss computation base class
- `render()` in `gaussian_renderer/__init__.py` - Core rasterization call

## Gaussian Parameters

Each Gaussian stores (in `GaussianBase`):

| Parameter | Shape | Activation | Purpose |
|---|---|---|---|
| `_xyz` | `[N, 3]` | none | Position (or UVD in avatar mode) |
| `_features_dc` | `[N, 1, 3]` | none | DC spherical harmonic coefficient |
| `_features_rest` | `[N, K, 3]` | none | Higher-order SH coefficients |
| `_scaling` | `[N, 3]` | exp | Anisotropic scale |
| `_rotation` | `[N, 4]` | normalize | Quaternion rotation |
| `_opacity` | `[N, 1]` | sigmoid | Opacity |

## Rendering Pipeline

```
GaussianBase.render_to_camera(viewpoint_cam, pipe)
  │
  ├── get_xyz, get_rotation, get_scaling, get_opacity, get_features
  │   (overridden by subclasses for mesh embedding)
  │
  ├── gaussian_renderer.render(viewpoint_cam, self, pipe, bg_color)
  │   ├── Create GaussianRasterizationSettings (FOV, image dims, transforms)
  │   ├── Prepare SH coefficients or pre-computed colors
  │   ├── Prepare covariance (from scale+rotation or pre-computed)
  │   └── GaussianRasterizer.__call__() -> rendered_image, radii
  │
  └── Return: {render, gt_image, gt_alpha_mask, viewspace_points, visibility_filter, radii}
```

## Densification

`StandardGaussOptimizer.adaptive_density_control()`:
1. Track screen-space gradient magnitudes per Gaussian
2. If gradient > `densify_grad_threshold`:
   - **Split** if Gaussian is large (scale > `size_threshold`)
   - **Clone** if Gaussian is small
3. **Prune** Gaussians with opacity < `min_opacity`
4. Periodically reset all opacities to force re-evaluation

`SplattingAvatarOptimizer` extends this with triangle walking to re-embed new Gaussians.

## Loss Computation (`LossBase`)

Configurable weighted sum:
- `lambda_rgb_mse` * MSE loss (default 10.0 for avatar, not used for standard)
- `(1 - lambda_ssim)` * L1 loss + `lambda_ssim` * (1 - SSIM)
- `lambda_perceptual` * LPIPS perceptual loss
- `lambda_scaling` * scaling regularization (penalizes large scales and high anisotropy)
- `lambda_sparsity` * opacity sparsity regularization

## Key Files

| File | Role |
|---|---|
| `model/gauss_base.py` | Base Gaussian parameters, rendering, save/load PLY |
| `model/std_gauss_model.py` | Standard (static) Gaussian model |
| `model/std_gauss_optim.py` | Standard optimizer + densification |
| `model/loss_base.py` | Loss computation, testing routine |
| `gaussian_renderer/__init__.py` | Core render function calling CUDA rasterizer |
| `gaussian_renderer/network_gui.py` | Real-time visualization via network socket |
| `utils/sh_utils.py` | Spherical harmonics evaluation (degrees 0-4) |
| `utils/loss_utils.py` | L1, L2, SSIM, LPIPS implementations |
