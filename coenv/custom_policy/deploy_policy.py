import os
from typing import Any, Dict

# Project RoboOrchard
#
# Copyright (c) 2024-2025 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

import copy
import importlib
import os

import numpy as np
import torch


import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
import torch

import sys

import sapien.core as sapien
import traceback
from hydra import initialize, compose
from omegaconf import OmegaConf
from hydra.core.hydra_config import HydraConfig
from hydra import main as hydra_main
import pathlib

import yaml
from datetime import datetime
import importlib

from hydra import initialize, compose
from datetime import datetime
from dp3_policy import DP3

def sample_farthest_points(points: torch.Tensor, K: int, random_start_point: bool = False):
    device = points.device
    B, N, C = points.shape

    if K > N:
        raise ValueError(f"K ({K}) cannot be greater than number of points N ({N})")

    sampled_indices = torch.zeros(B, K, dtype=torch.long, device=device)
    distances = torch.ones(B, N, device=device) * 1e10

    if random_start_point:
        farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)
    else:
        farthest = torch.zeros(B, dtype=torch.long, device=device)

    batch_indices = torch.arange(B, dtype=torch.long, device=device)

    for i in range(K):
        sampled_indices[:, i] = farthest
        centroid = points[batch_indices, farthest].view(B, 1, C)
        dist = torch.sum((points - centroid) ** 2, dim=2)
        distances = torch.min(distances, dist)
        farthest = torch.max(distances, dim=1)[1]

    sampled_points = torch.gather(points, 1, sampled_indices.unsqueeze(-1).expand(-1, -1, C))

    return sampled_points, sampled_indices

def depth_image_to_point_cloud(rgb, depth, scale, intrinsic_cv, cam2world_gl):
    H, W = depth.shape
    u = np.arange(W)
    v = np.arange(H)
    u, v = np.meshgrid(u, v)
    # import pdb
    # pdb.set_trace()
    depth = depth.cpu().numpy().astype(np.float32)
    rgb = rgb.cpu().numpy()
    intrinsic_cv = intrinsic_cv.cpu().numpy()
    cam2world_gl = cam2world_gl.cpu().numpy()

    Z_cv = depth.astype(np.float32) / scale  # mm -> m

    fx, fy = intrinsic_cv[0, 0], intrinsic_cv[1, 1]
    cx, cy = intrinsic_cv[0, 2], intrinsic_cv[1, 2]
    X_cv = (u - cx) * Z_cv / fx
    Y_cv = (v - cy) * Z_cv / fy

    X_gl = X_cv
    Y_gl = -Y_cv
    Z_gl = -Z_cv

    X_gl = np.ravel(X_gl)
    Y_gl = np.ravel(Y_gl)
    Z_gl = np.ravel(Z_gl)
    depth_flat = np.ravel(depth)
    valid = (depth_flat > 0) & (depth_flat < 800)

    X_gl, Y_gl, Z_gl = X_gl[valid], Y_gl[valid], Z_gl[valid]

    pos_gl = np.vstack((X_gl, Y_gl, Z_gl, np.ones_like(X_gl)))
    pos_world = cam2world_gl @ pos_gl  # (4, N)

    R = np.ravel(rgb[:, :, 0])[valid]
    G = np.ravel(rgb[:, :, 1])[valid]
    B = np.ravel(rgb[:, :, 2])[valid]

    points = np.vstack((
        pos_world[0, :], pos_world[1, :], pos_world[2, :],
        R, G, B
    )).T

    return points

def encode_obs(obs):
    obs = obs
    points = obs['pointcloud']['xyzw'][0][:,:3].cpu()
    colors = obs['pointcloud']['rgb'][0].cpu()
    mask = (points[:, 0] >= -2.0) & (points[:, 1] <= 2.0) & (points[:,2] >= 0.002)
    points = points[mask]
    colors = colors[mask]
    
    if colors.max() > 1.0:
        colors = colors / 255.0
    colors = np.clip(colors, 0.0, 1.0)
    sampled_points = np.hstack([points,colors])
    if len(sampled_points) == 0:
        sampled_points = np.zeros((2048, 6), dtype=np.float32)
    else:
        points = sampled_points[:, :3]
        colors = sampled_points[:, 3:6]
        
        if colors.max() > 1.0:
            colors = colors / 255.0
        
        if len(points) <= 2048:
            indices = np.random.choice(len(points), 2048, replace=True)
            sampled_points = np.hstack([points[indices], colors[indices]])
        else:
            device = torch.device("cpu") 
            points_tensor = torch.from_numpy(points).float().unsqueeze(0).to(device)
            _, sampled_indices = sample_farthest_points(points_tensor, K=2048)
            sampled_indices = sampled_indices.squeeze(0).cpu().numpy()
            sampled_points = np.hstack([points[sampled_indices], colors[sampled_indices]])

    point_cloud = np.array(sampled_points,dtype=np.float32)

    left_joint_action = obs["agent"]['panda-0']['qpos']
    gripper_pos = left_joint_action[..., -2:].mean(dim=-1)
    gripper_norm = (gripper_pos / 0.04) * 2 - 1
    left_joint_action = torch.cat([left_joint_action[..., :7], gripper_norm.unsqueeze(-1)], dim=-1)
    right_joint_action = obs["agent"]['panda-1']['qpos']
    gripper_pos = right_joint_action[..., -2:].mean(dim=-1)
    gripper_norm = (gripper_pos / 0.04) * 2 - 1
    right_joint_action = torch.cat([right_joint_action[..., :7], gripper_norm.unsqueeze(-1)], dim=-1)
    joint_state = torch.cat([left_joint_action[0],right_joint_action[0]],dim = -1)
    ret = dict()
    joint_state = joint_state.cpu().numpy().astype(np.float32)
    ret['agent_pos'] = joint_state
    ret['point_cloud'] = point_cloud
    return ret


class DeployPolicy:
    """
    Policy_Runner provides a standard interface for deploying user-defined policies.
    Users should implement their own policy logic and load weights in __init__.
    Note: Reserve the method "update_obs", "get_action", and "reset" for policy execution.
    """
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize the policy runner and load model weights if necessary.
        Args:
            config (Dict[str, Any], optional): Configuration dictionary for the policy.
        """
        self.config = config or {}
        self.obs = None
        config_path = "config"
        config_name = f"robot_dp3.yaml"
        task_name = 'StrikeCubeHard'
        with initialize(config_path=config_path, version_base='1.2'):
            cfg = compose(config_name=config_name)
        now = datetime.now()
        run_dir = f"./data/outputs/{now:%Y.%m.%d}/{now:%H.%M.%S}_{config_name}_{task_name}"

        hydra_runtime_cfg = {
            "job": {
                "override_dirname": task_name
            },
            "run": {
                "dir": run_dir
            },
            "sweep": {
                "dir": run_dir,
                "subdir": "0"
            }
        }

        OmegaConf.set_struct(cfg, False)
        cfg.hydra = hydra_runtime_cfg
        cfg.task_name = task_name
        cfg.expert_data_num = 300
        cfg.raw_task_name = task_name
        cfg.policy.use_pc_color = True
        OmegaConf.set_struct(cfg, True)
        usr_args = dict()
        usr_args['ckpt_path'] = config
        self.model = DP3(cfg, usr_args)

    def update_obs(self, obs: Dict[str, Any]):
        """
        Update the current observation.
        Args:
            obs (Dict[str, Any]): The latest observation from the environment.
        """
        # TODO: Implement your observation processing logic here
        self.obs = obs
        observation = encode_obs(self.obs)
        self.model.update_obs(observation)

    def get_action(self) -> Any:
        """
        Compute and return the action based on the current observation.
        Returns:
            Any: The action to be taken by the policy.
        """
        if self.obs is None:
            raise ValueError("Observation is not set. Call update_obs() before get_action().")
        obs = encode_obs(self.obs)  # Post-Process Observation
        # instruction = TASK_ENV.get_instruction()
        if len(
                self.model.env_runner.obs
        ) == 0:  # Force an update of the observation at the first frame to avoid an empty observation window, `obs_cache` here can be modified
            self.model.update_obs(obs)
        actions = self.model.get_action()  # Get Action according to observation chunk
        # TODO: Implement your policy logic here
        # Example: action = self.model.predict(self.obs)
        return actions

    def reset(self):
        """
        Reset the policy runner at the beginning of each episode.
        This can be used to clear internal states if necessary.
        """
        self.model.env_runner.reset_obs()
        self.obs = None
        # TODO: Reset any internal state if needed 