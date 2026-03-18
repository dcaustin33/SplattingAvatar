"""Tests for Task 2: MHR dataset camera and frame list loading."""
import os
import sys
import pytest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class DotDict(dict):
    """Simple dot-access dict to mimic OmegaConf."""
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)
    def __setattr__(self, key, value):
        self[key] = value
    def get(self, key, default=None):
        return super().get(key, default)


def make_config(**overrides):
    base = DotDict(
        dat_dir='datasets/people_snapshot_corrected/male-3-casual',
        mhr_faces_path='mesh_models/mhr/mhr_faces.npy',
        cameras_extent=1.0,
        resolution=1,
        data_device='cpu',
        train_start=1,
        train_end=456,
        train_step=4,
        test_start=457,
        test_end=689,
        test_step=4,
    )
    base.update(overrides)
    return base


# Use a small frm_list to speed up init (avoids loading all 114 frames)
SMALL_FRM_LIST = [1, 5, 9]


class TestCameraLoading:
    """R2.1: Load static camera from cam000/camera.pkl."""

    def test_camera_loads_without_error(self):
        from dataset.mhr_people_snapshot_data import MHRPeopleSnapshotDataset
        config = make_config()
        ds = MHRPeopleSnapshotDataset(config, split='train', frm_list=SMALL_FRM_LIST)
        assert ds.cam is not None

    def test_camera_intrinsics(self):
        from dataset.mhr_people_snapshot_data import MHRPeopleSnapshotDataset
        config = make_config()
        ds = MHRPeopleSnapshotDataset(config, split='train', frm_list=SMALL_FRM_LIST)
        cam = ds.cam
        assert cam.w == 1080
        assert cam.h == 1080
        assert 2600 < cam.fx < 2700
        assert 2600 < cam.fy < 2700
        assert 500 < cam.cx < 520
        assert 560 < cam.cy < 575

    def test_camera_extrinsics_identity(self):
        from dataset.mhr_people_snapshot_data import MHRPeopleSnapshotDataset
        config = make_config()
        ds = MHRPeopleSnapshotDataset(config, split='train', frm_list=SMALL_FRM_LIST)
        cam = ds.cam
        np.testing.assert_allclose(cam.R, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(cam.c, np.zeros(3), atol=1e-6)


class TestFrameList:
    """R2.1: Config-driven frame list construction."""

    def test_train_frame_list_from_config(self):
        from dataset.mhr_people_snapshot_data import MHRPeopleSnapshotDataset
        config = make_config(train_start=1, train_end=456, train_step=4)
        ds = MHRPeopleSnapshotDataset(config, split='train')
        expected = list(range(1, 457, 4))
        assert ds.frm_list == expected
        assert len(ds) == len(expected)

    def test_test_frame_list_from_config(self):
        from dataset.mhr_people_snapshot_data import MHRPeopleSnapshotDataset
        config = make_config(test_start=457, test_end=689, test_step=4)
        ds = MHRPeopleSnapshotDataset(config, split='test')
        expected = list(range(457, 690, 4))
        assert ds.frm_list == expected

    def test_frm_list_override(self):
        from dataset.mhr_people_snapshot_data import MHRPeopleSnapshotDataset
        config = make_config()
        ds = MHRPeopleSnapshotDataset(config, split='train', frm_list=[1, 5, 9])
        assert ds.frm_list == [1, 5, 9]
        assert len(ds) == 3


class TestMHRFaces:
    """R2.1: Load MHR face topology from mhr_faces.npy."""

    def test_faces_loaded(self):
        from dataset.mhr_people_snapshot_data import MHRPeopleSnapshotDataset
        config = make_config()
        ds = MHRPeopleSnapshotDataset(config, split='train', frm_list=SMALL_FRM_LIST)
        assert ds.faces.ndim == 2
        assert ds.faces.shape[1] == 3
        assert ds.faces.shape[0] == 36874
        assert ds.faces.min() >= 0
        assert ds.faces.max() == 18438


class TestPrecomputedVerts:
    """R2.4: Vertex transform pipeline produces correct shapes and ranges."""

    def test_all_verts_shape(self):
        from dataset.mhr_people_snapshot_data import MHRPeopleSnapshotDataset
        config = make_config()
        ds = MHRPeopleSnapshotDataset(config, split='train', frm_list=SMALL_FRM_LIST)
        assert ds.all_verts.shape == (3, 18439, 3)

    def test_z_depth_reasonable(self):
        from dataset.mhr_people_snapshot_data import MHRPeopleSnapshotDataset
        config = make_config()
        ds = MHRPeopleSnapshotDataset(config, split='train', frm_list=SMALL_FRM_LIST)
        z_min = ds.all_verts[:, :, 2].min().item()
        z_max = ds.all_verts[:, :, 2].max().item()
        # Z should be positive and around 3-10 (similar to SMPL ~5.3)
        assert z_min > 0, f"Z should be positive, got {z_min}"
        assert z_max < 20, f"Z unreasonably large: {z_max}"

    def test_mhr_focal_reasonable(self):
        from dataset.mhr_people_snapshot_data import MHRPeopleSnapshotDataset
        config = make_config()
        ds = MHRPeopleSnapshotDataset(config, split='train', frm_list=SMALL_FRM_LIST)
        # Expected ~1436-1583
        assert 1200 < ds.f_mhr < 1800, f"MHR focal {ds.f_mhr} outside expected range"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
