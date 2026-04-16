from typing import Any, Dict, Tuple

import numpy as np
import sapien
import torch
import yaml

from mani_skill.agents.multi_agent import MultiAgent
from mani_skill.agents.robots import Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.types import GPUMemoryConfig, SimConfig
import utils.scenes


@register_env("CleanBox-rf", max_episode_steps=800)
class CleanBoxEnv(BaseEnv):
    """
    任务：清洁盒子 - 用刷子刷盒子
    - 2个Piper机器人（前方左右）
    - 1个Franka机器人（后方中央）
    - 1个长盒子在中间
    - 1个刷子在侧边
    """
    SUPPORTED_ROBOTS = [("piper", "piper", "panda")]

    goal_thresh = 0.1

    def __init__(
        self, *args, robot_uids=("piper", "piper", "panda"), robot_init_qpos_noise=0.02, **kwargs
    ):
        assert 'config' in kwargs
        with open(kwargs['config'], 'r', encoding='utf-8') as f:
            self.cfg = yaml.load(f.read(), Loader=yaml.FullLoader)
        del kwargs['config']
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sensor_configs(self):
        camera_cfg = self.cfg.get('cameras', {})
        sensor_cfg = camera_cfg.get('sensor', [])
        all_camera_configs = []
        for sensor in sensor_cfg:
            pose = sensor['pose']
            if pose['type'] == 'pose':
                sensor['pose'] = sapien.Pose(*pose['params'])
            elif pose['type'] == 'look_at':
                sensor['pose'] = sapien_utils.look_at(*pose['params'])
            all_camera_configs.append(CameraConfig(**sensor))
        return all_camera_configs

    @property
    def _default_human_render_camera_configs(self):
        camera_cfg = self.cfg.get('cameras', {})
        render_cfg = camera_cfg.get('human_render', [])
        all_camera_configs = []
        for render in render_cfg:
            pose = render['pose']
            if pose['type'] == 'pose':
                render['pose'] = sapien.Pose(*pose['params'])
            elif pose['type'] == 'look_at':
                render['pose'] = sapien_utils.look_at(*pose['params'])
            all_camera_configs.append(CameraConfig(**render))
        return all_camera_configs

    @property
    def _default_sim_config(self):
        return SimConfig(
            sim_freq=20,
            gpu_memory_config=GPUMemoryConfig(
                found_lost_pairs_capacity=2**25, max_rigid_patch_count=2**18
            )
        )
    
    def _load_agent(self, options: dict):
        init_poses = []
        for agent_cfg in self.cfg['agents']:
            init_poses.append(sapien.Pose(p=agent_cfg['pos']['ppos']['p']))
        super()._load_agent(options, init_poses)
        # Clean box任务：将Franka所有控制参数恢复为内置默认值
        franka_agent = self.agent.agents[2]
        for name, ctrl in franka_agent.controller.controllers.items():
            ctrl.config.stiffness = 1e3
            ctrl.config.damping = 1e2
            ctrl.config.force_limit = 100
            ctrl.set_drive_property()
        # Clean box任务：提高Piper的arm force_limit，防止拿起long_box后下垂
        for i in range(2):
            piper_agent = self.agent.agents[i]
            arm_ctrl = piper_agent.controller.controllers["arm"]
            arm_ctrl.config.force_limit = 5000
            arm_ctrl.set_drive_property()

    def _load_scene(self, options: dict):
        scene_name = self.cfg['scene']['name']
        scene_builder = getattr(utils.scenes, f'{scene_name}SceneBuilder')
        self.scene_builder = scene_builder(env=self, cfg=self.cfg)
        self.scene_builder.build()

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            self.scene_builder.initialize(env_idx)

    def evaluate(self):
        """
        评估任务完成情况：刷子是否在盒子里
        """
        # 获取盒子和刷子的位置
        box_pose = self.long_box.pose.p
        brush_pose = self.brush.pose.p
        
        # 计算刷子到盒子的水平距离
        distance = torch.linalg.norm(brush_pose[..., :2] - box_pose[..., :2], axis=1)
        
        # 检查刷子是否在盒子附近（简单判断）
        brush_in_box = (distance < self.goal_thresh)
        
        return {
            "brush_in_box": brush_in_box,
            "success": brush_in_box.bool(),
        }

    def _get_obs_extra(self, info: Dict):
        return {}

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict):
        return {}

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict):
        return {}
