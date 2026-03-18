#!/usr/bin/env python3
"""Download and set up MHR (Momentum Human Rig) model assets.

Downloads the MHR assets from the official GitHub release and extracts them
to the expected location (mesh_models/mhr/assets/).

The MHR model (Apache 2.0 license) is developed by Meta and available at:
    https://github.com/facebookresearch/MHR

Usage:
    python scripts/setup_mhr_assets.py

    # Dry run (show what would be done):
    python scripts/setup_mhr_assets.py --dry-run

    # Custom output directory:
    python scripts/setup_mhr_assets.py --output-dir /path/to/mesh_models/mhr
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ASSETS_URL = "https://github.com/facebookresearch/MHR/releases/download/v1.0.0/assets.zip"

EXPECTED_FILES = [
    "compact_v6_1.model",
    "corrective_activation.npz",
    "corrective_blendshapes_lod0.npz",
    "corrective_blendshapes_lod1.npz",
    "corrective_blendshapes_lod2.npz",
    "corrective_blendshapes_lod3.npz",
    "corrective_blendshapes_lod4.npz",
    "corrective_blendshapes_lod5.npz",
    "corrective_blendshapes_lod6.npz",
    "lod0.fbx",
    "lod1.fbx",
    "lod2.fbx",
    "lod3.fbx",
    "lod4.fbx",
    "lod5.fbx",
    "lod6.fbx",
    "mhr_model.pt",
]


def verify_assets(assets_dir: Path) -> tuple[list[str], list[str]]:
    """Verify that all expected MHR asset files exist.

    Args:
        assets_dir: Path to the assets directory.

    Returns:
        Tuple of (found_files, missing_files).
    """
    found = []
    missing = []
    for filename in EXPECTED_FILES:
        filepath = assets_dir / filename
        if filepath.exists():
            found.append(filename)
        else:
            missing.append(filename)
    return found, missing


def download_and_extract(output_dir: Path, dry_run: bool = False) -> bool:
    """Download MHR assets zip and extract to output directory.

    Args:
        output_dir: Directory to place the assets (e.g., mesh_models/mhr).
        dry_run: If True, only print what would be done.

    Returns:
        True if successful.
    """
    assets_dir = output_dir / "assets"

    # Check if already downloaded
    found, missing = verify_assets(assets_dir)
    if not missing:
        print(f"All {len(EXPECTED_FILES)} MHR asset files already present in {assets_dir}")
        return True

    if dry_run:
        print(f"Would download MHR assets from:\n  {ASSETS_URL}")
        print(f"Would extract to:\n  {assets_dir}")
        if found:
            print(f"\nAlready present: {len(found)}/{len(EXPECTED_FILES)} files")
        if missing:
            print(f"Missing: {', '.join(missing)}")
        return True

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    zip_path = output_dir / "assets.zip"

    print(f"Downloading MHR assets from:\n  {ASSETS_URL}")
    print(f"Saving to: {zip_path}\n")

    # Download using curl
    try:
        subprocess.run(
            ["curl", "-OL", ASSETS_URL],
            cwd=str(output_dir),
            check=True,
        )
    except subprocess.CalledProcessError as e:
        print(f"Error downloading assets: {e}")
        return False
    except FileNotFoundError:
        print("Error: 'curl' not found. Please install curl and try again.")
        return False

    if not zip_path.exists():
        print(f"Error: Download failed, {zip_path} not found")
        return False

    print(f"\nExtracting to {output_dir}...")
    try:
        subprocess.run(
            ["unzip", "-o", str(zip_path)],
            cwd=str(output_dir),
            check=True,
        )
    except subprocess.CalledProcessError as e:
        print(f"Error extracting assets: {e}")
        return False
    except FileNotFoundError:
        print("Error: 'unzip' not found. Please install unzip and try again.")
        return False

    # Clean up zip and macOS artifacts
    zip_path.unlink(missing_ok=True)
    macosx_dir = output_dir / "__MACOSX"
    if macosx_dir.exists():
        shutil.rmtree(macosx_dir)

    # Verify extraction
    found, missing = verify_assets(assets_dir)
    if missing:
        print(f"\nWarning: {len(missing)} files still missing after extraction:")
        for f in missing:
            print(f"  - {f}")
        return False

    print(f"\nSuccessfully extracted {len(found)} MHR asset files to {assets_dir}")
    return True


def setup_native_deps(venv_dir: Path | None = None, dry_run: bool = False) -> None:
    """Print instructions for setting up native dependencies.

    pymomentum-cpu requires native libraries (libdeflate, libezc3d, libre2,
    liburdfdom_model, libdispenso) that are not bundled in the pip wheel.
    These must be installed via pixi/conda.

    Args:
        venv_dir: Path to the virtual environment (for rpath fixing).
        dry_run: If True, only print what would be done.
    """
    print("\n--- Native Dependencies ---")
    print("pymomentum-cpu requires native libraries not in the pip wheel.")
    print("Install them with pixi (recommended):\n")
    print("  # Create a pixi env for native deps:")
    print("  mkdir -p .mhr_deps && cd .mhr_deps")
    print("  pixi init --channel conda-forge")
    print("  pixi add libdeflate ezc3d re2 urdfdom dispenso")
    print("  pixi install")
    print()
    print("  # Symlink libs into torch's lib dir (on the rpath):")
    print("  PIXI_LIB=.mhr_deps/.pixi/envs/default/lib")
    print("  TORCH_LIB=.venv/lib/python3.12/site-packages/torch/lib")
    print("  for lib in libdeflate.0.dylib libezc3d.dylib libre2.11.dylib libdispenso.1.dylib; do")
    print('    ln -sf "$PIXI_LIB/$lib" "$TORCH_LIB/$lib"')
    print("  done")
    print()
    print("  # Add rpath to pymomentum .so files:")
    print("  PYM_DIR=.venv/lib/python3.12/site-packages/pymomentum")
    print('  for so in "$PYM_DIR"/*.so; do')
    print('    install_name_tool -add_rpath "$TORCH_LIB" "$so" 2>/dev/null || true')
    print("  done")


def main():
    parser = argparse.ArgumentParser(
        description="Download and set up MHR model assets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("mesh_models/mhr"),
        help="Output directory for MHR assets (default: mesh_models/mhr)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without making changes",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing assets, don't download",
    )

    args = parser.parse_args()

    if args.verify_only:
        assets_dir = args.output_dir / "assets"
        found, missing = verify_assets(assets_dir)
        print(f"MHR assets in {assets_dir}:")
        print(f"  Found: {len(found)}/{len(EXPECTED_FILES)} files")
        if missing:
            print(f"  Missing:")
            for f in missing:
                print(f"    - {f}")
            sys.exit(1)
        else:
            print("  All files present!")
            sys.exit(0)

    success = download_and_extract(args.output_dir, args.dry_run)

    if success and not args.dry_run:
        setup_native_deps(dry_run=args.dry_run)

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
