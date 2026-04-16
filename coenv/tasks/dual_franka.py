"""
Dual Franka Robot Environment
双 Franka 机器人环境
"""
from typing import Any, Dict, Tuple

import numpy as np
import sapien
import torch
import yaml
from sapien.pysapien.physx import PhysxMaterial

from mani_skill.agents.multi_agent import MultiAgent
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.types import GPUMemoryConfig, SimConfig
import utils.scenes


@register_env("DualFranka-rf", max_episode_steps=500)
class DualFrankaEnv(BaseEnv):
    """
    双 Franka 机器人环境
    两个机器人在 x=±0.25m，朝向 y 正方向
    """
    SUPPORTED_ROBOTS = [
        ("panda", "panda"),
    ]
    agent: MultiAgent

    def __init__(
        self, *args, robot_uids=("panda", "panda"), robot_init_qpos_noise=0.02, **kwargs
    ):
        assert 'config' in kwargs, "Configuration file path must be provided"
        with open(kwargs['config'], 'r', encoding='utf-8') as f:
            self.cfg = yaml.load(f.read(), Loader=yaml.FullLoader)
        del kwargs['config']
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sensor_configs(self):
        """Configure camera sensors from config file"""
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
        """Configure human render cameras from config file"""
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
        """Simulation configuration"""
        task_name = self.cfg.get('task_name', '')
        freq = 100 if task_name == 'DualFrankaStackCubesWithReset' else 20
        return SimConfig(
            sim_freq=freq,
            gpu_memory_config=GPUMemoryConfig(
                found_lost_pairs_capacity=2**25,
                max_rigid_patch_count=2**18
            )
        )

    def _load_agent(self, options: dict):
        """Load robot agents with initial poses"""
        init_poses = []
        for agent_cfg in self.cfg['agents']:
            init_poses.append(sapien.Pose(p=agent_cfg['pos']['ppos']['p']))
        super()._load_agent(options, init_poses)
        # stack_cubes和pass_cylinder任务：将Franka控制参数恢复为内置默认值
        if self.cfg.get('task_name', '') in ('DualFrankaStackCubes', 'DualFrankaPassCylinder'):
            for i in range(len(self.agent.agents)):
                agent = self.agent.agents[i]
                for name, ctrl in agent.controller.controllers.items():
                    ctrl.config.stiffness = 1e3
                    ctrl.config.damping = 1e2
                    ctrl.config.force_limit = 100
                    ctrl.set_drive_property()

    def _load_scene(self, options: dict):
        """Load the scene using scene builder"""
        scene_name = self.cfg['scene']['name']
        scene_builder = getattr(utils.scenes, f'{scene_name}SceneBuilder')
        self.scene_builder = scene_builder(env=self, cfg=self.cfg)
        self.scene_builder.build()

        # Set high friction on cubes for the reset task to prevent slipping
        if self.cfg.get('task_name', '') == 'DualFrankaStackCubesWithReset':
            mat = PhysxMaterial(1.0, 0.8, 0.0)
            for name in ['cubeA', 'cubeB']:
                actor = getattr(self, name, None)
                if actor is not None:
                    for obj in actor._objs:
                        comp = obj.find_component_by_type(
                            sapien.physx.PhysxRigidDynamicComponent
                        )
                        if comp:
                            for shape in comp.get_collision_shapes():
                                shape.set_physical_material(mat)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        """Initialize episode"""
        with torch.device(self.device):
            b = len(env_idx)
            self.scene_builder.initialize(env_idx)

    def evaluate(self):
        """Evaluate task completion"""
        return {
            "success": torch.zeros(self.num_envs, dtype=bool, device=self.device),
        }

    def _get_obs_extra(self, info: Dict):
        """Extra task-specific observations"""
        return {}

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict):
        """Compute reward"""
        return {}

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict):
        """Compute normalized reward"""
        return {}
