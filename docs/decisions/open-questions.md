# Open Questions

Aspects of the system that could not be determined from code analysis alone. A developer with project context should review and fill these in.

## Architecture Decisions

- [ ] Why is FLAME output at 4x standard scale? Is this a deliberate design choice or inherited from IMAvatar preprocessing? (Relevant in `dataset/imavatar_data.py`)
- [ ] Why does `with_mesh_scaling` default to True for FLAME but False for SMPL? Is this empirically determined or theoretically motivated? (Relevant in config files)
- [ ] Why is `sh_degree` defaulted to 0 in all configs with a comment "(experimental) please set pipe.convert_SHs_python=True if sh_degree>0"? What issues arise with higher SH degrees? (Relevant in `configs/splatting_avatar.yaml`)

## Unclear Design Patterns

- [ ] `FramesetDataset` (`dataset/framest_data.py`) appears to be a third data format but has less usage/documentation than the other two. Is it the primary production format or legacy? What populates the `all_smplx.pt` file?
- [ ] The `BatchSampler` class with PSNR-based importance sampling exists but it's unclear if/when it's used in the main training loops (training scripts use simple DataLoader iteration)
- [ ] `build_scaling_rotation_tet()` in `utils/general_utils.py` references tetrahedral Jacobians but no tetrahedral mesh code is visible - is this for a planned feature or deprecated?

## Missing Context

- [ ] No automated tests found anywhere in the repository - is testing done externally?
- [ ] The `submodules/` directory (diff-gaussian-rasterization, simple-knn) is referenced in `.gitmodules` but not present in the file listing - these are git submodules that need `--recursive` clone
- [ ] `model/smplx_utils/smplx_models/smplx/` and `model/smplx_utils/smplx_models/smpl/` contain README.md placeholders - the actual model files (PKL) must be downloaded separately per license requirements
- [ ] The `config.cache_dir` is set but it's unclear what gets cached there and when the cache should be invalidated

## Momentum / New Rig Integration

- [ ] What body model does Momentum use? SMPL-based, custom skeleton, or other?
- [ ] What is the pose parameter format for Momentum rigs?
- [ ] Are there multiple dataset variants expected (different capture setups, camera counts, image formats)?
- [ ] Should the canonical pose be T-pose, A-pose, or first-frame-dependent?
- [ ] Does Momentum provide its own LBS weights or should existing SMPL weights be reused?
