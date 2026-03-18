#!/usr/bin/env python3
"""Extract MHR face topology from mhr_model.pt and save as mhr_faces.npy.

Usage:
    python scripts/extract_mhr_faces.py
    python scripts/extract_mhr_faces.py --model-path mesh_models/mhr/assets/mhr_model.pt --output mesh_models/mhr/mhr_faces.npy
"""
import argparse
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description="Extract MHR face topology")
    parser.add_argument("--model-path", type=str, default="mesh_models/mhr/assets/mhr_model.pt")
    parser.add_argument("--output", type=str, default="mesh_models/mhr/mhr_faces.npy")
    args = parser.parse_args()

    model = torch.jit.load(args.model_path, map_location="cpu")
    faces = model.character_torch.mesh.faces.numpy().astype(np.int32)

    # Validate
    assert faces.ndim == 2 and faces.shape[1] == 3, f"Unexpected shape: {faces.shape}"
    assert faces.min() >= 0, f"Negative face index: {faces.min()}"
    assert faces.max() == 18438, f"Max face index {faces.max()} != 18438"
    # No degenerate triangles
    assert np.all(faces[:, 0] != faces[:, 1])
    assert np.all(faces[:, 1] != faces[:, 2])
    assert np.all(faces[:, 0] != faces[:, 2])

    np.save(args.output, faces)
    print(f"Saved {args.output}: shape={faces.shape}, dtype={faces.dtype}")
    print(f"  Vertices: 0..{faces.max()}, Faces: {faces.shape[0]}")


if __name__ == "__main__":
    main()
