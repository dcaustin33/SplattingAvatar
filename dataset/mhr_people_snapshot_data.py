# MHR PeopleSnapshot-corrected data reader.
# Reads MHR mesh predictions and images for SplattingAvatar training.
import os
import pickle
import cv2
import torch
import numpy as np
from scene.dataset_readers import convert_to_scene_cameras
from model import libcore
import pytorch3d.structures.meshes as py3d_meshes


def read_mhr_frameset(dat_dir, frm_idx, cam):
    """Load one RGBA frame as a DataVec for convert_to_scene_cameras."""
    image_path = os.path.join(dat_dir, 'cam000', 'images', f'{frm_idx:06d}.png')
    image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)  # BGRA
    color_frames = libcore.DataVec()
    color_frames.cams = [cam]
    color_frames.frames = [image]
    color_frames.images_path = [image_path]
    return color_frames


class MHRPeopleSnapshotDataset(torch.utils.data.Dataset):
    def __init__(self, config, split='train', frm_list=None):
        self.config = config
        self.split = split
        self.dat_dir = config.dat_dir
        self.cameras_extent = config.get('cameras_extent', 1.0)

        self.load_camera()
        self.build_frame_list(frm_list)
        self.load_mhr_faces()
        self.precompute_meshes()

        self.num_frames = len(self.frm_list)
        print(f'[MHRPeopleSnapshotDataset][{self.split}] num_frames = {self.num_frames}')

    def load_camera(self):
        cam_pkl = os.path.join(self.dat_dir, 'cam000', 'camera.pkl')
        with open(cam_pkl, 'rb') as f:
            cam_data = pickle.load(f)
        cam = libcore.Camera()
        cam.w = cam_data['width']
        cam.h = cam_data['height']
        cam.fx = float(cam_data['camera_f'][0])
        cam.fy = float(cam_data['camera_f'][1])
        cam.cx = float(cam_data['camera_c'][0])
        cam.cy = float(cam_data['camera_c'][1])
        cam.R = cam_data['R']
        cam.setTranslation(cam_data['t'])
        self.cam = cam

    def build_frame_list(self, frm_list=None):
        if frm_list is not None:
            self.frm_list = list(frm_list)
            return

        if self.split == 'train':
            start = self.config.get('train_start', 1)
            end = self.config.get('train_end', 550)
            step = self.config.get('train_step', 1)
        else:
            start = self.config.get('test_start', 551)
            end = self.config.get('test_end', 689)
            step = self.config.get('test_step', 1)
        self.frm_list = list(range(start, end + 1, step))

    def load_mhr_faces(self):
        faces_path = self.config.get('mhr_faces_path', 'mesh_models/mhr/mhr_faces.npy')
        if not os.path.isabs(faces_path):
            # Try relative to working dir first, then relative to dat_dir
            if not os.path.exists(faces_path):
                faces_path = os.path.join(self.dat_dir, faces_path)
        faces = np.load(faces_path).astype(np.int64)
        self.faces = torch.tensor(faces)

    def estimate_mhr_focal(self):
        """Estimate median MHR internal focal length from 2D/3D keypoint pairs."""
        raw_dir = os.path.join(self.dat_dir, 'cam000', 'mhr', 'raw')
        focal_estimates = []
        for frm_idx in self.frm_list:
            data = np.load(os.path.join(raw_dir, f'{frm_idx:06d}.npz'))
            kp3d_cam = data['pred_keypoints_3d'] + data['pred_cam_t'][None, :]
            kp2d = data['pred_keypoints_2d']
            xz = kp3d_cam[:, 0] / kp3d_cam[:, 2]
            A = np.stack([xz, np.ones(len(xz))], axis=1)
            f_est = np.linalg.lstsq(A, kp2d[:, 0], rcond=None)[0][0]
            focal_estimates.append(f_est)
        return np.median(focal_estimates)

    def precompute_meshes(self):
        """Transform all MHR vertices from MHR-camera space to real-camera space."""
        fx_real = self.cam.fx
        fy_real = self.cam.fy
        cx_real = self.cam.cx
        cy_real = self.cam.cy

        f_mhr = self.estimate_mhr_focal()
        self.f_mhr = f_mhr
        print(f'[MHRPeopleSnapshotDataset] estimated MHR focal = {f_mhr:.1f}')

        raw_dir = os.path.join(self.dat_dir, 'cam000', 'mhr', 'raw')
        all_verts = []
        for frm_idx in self.frm_list:
            data = np.load(os.path.join(raw_dir, f'{frm_idx:06d}.npz'))
            verts_mhr = data['pred_vertices'] + data['pred_cam_t'][None, :]

            # Project to 2D with MHR internal camera (f_mhr, cx=cy=540)
            u = f_mhr * verts_mhr[:, 0] / verts_mhr[:, 2] + 540.0
            v = f_mhr * verts_mhr[:, 1] / verts_mhr[:, 2] + 540.0

            # Unproject into real camera space
            Z = verts_mhr[:, 2] * fx_real / f_mhr
            X = (u - cx_real) / fx_real * Z
            Y = (v - cy_real) / fy_real * Z
            all_verts.append(np.stack([X, Y, Z], axis=1))

        self.all_verts = torch.tensor(np.stack(all_verts), dtype=torch.float32)

        # PyTorch3D mesh template for normals computation
        self.mesh_py3d = py3d_meshes.Meshes(
            self.all_verts[:1], self.faces.unsqueeze(0)
        )

        z_min = self.all_verts[:, :, 2].min().item()
        z_max = self.all_verts[:, :, 2].max().item()
        print(f'[MHRPeopleSnapshotDataset] Z-depth range: [{z_min:.2f}, {z_max:.2f}]')

    def __len__(self):
        return len(self.frm_list)

    def __getitem__(self, idx):
        if idx is None:
            idx = torch.randint(0, len(self.frm_list), (1,)).item()

        frm_idx = self.frm_list[idx]

        # Image
        color_frames = read_mhr_frameset(self.dat_dir, frm_idx, self.cam)
        scene_cameras = convert_to_scene_cameras(color_frames, self.config)

        batch = {
            'idx': idx,
            'frm_idx': frm_idx,
            'color_frames': color_frames,
            'scene_cameras': scene_cameras,
            'cameras_extent': self.cameras_extent,
        }

        # Mesh
        batch['mesh_info'] = self.get_mhr_mesh(idx)
        return batch

    def get_mhr_mesh(self, idx):
        frame_mesh = self.mesh_py3d.update_padded(self.all_verts[idx:idx + 1])
        return {
            'mesh_verts': frame_mesh.verts_packed(),
            'mesh_norms': frame_mesh.verts_normals_packed(),
            'mesh_faces': frame_mesh.faces_packed(),
        }
