"""
Piper Robot Agent for ManiSkill Framework
Adapted from Panda robot agent
"""
from typing import ClassVar

import numpy as np
import sapien
import torch

# import deepcopy
from copy import deepcopy
from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.controllers import *
from mani_skill.agents.registration import register_agent
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.articulation import Articulation


@register_agent()
class Piper(BaseAgent):
    """Piper Robot Agent for dual-arm manipulation tasks
    
    Piper is a 12-DOF dual-arm robot (6 DOF per arm + 2 gripper DOF).
    This implementation supports single-arm or dual-arm operation mode.
    """
    
    uid = "piper"
    urdf_path = f"assets/robots/piper/piper.urdf"
    
    # Robot specifications
    arm_joint_names: ClassVar[list[str]] = [
        "joint1",  # shoulder pan
        "joint2",  # shoulder lift
        "joint3",  # elbow
        "joint4",  # wrist1
        "joint5",  # wrist2
        "joint6",  # wrist3
    ]
    
    gripper_joint_names: ClassVar[list[str]] = [
        "joint7",  # left finger
        "joint8",  # right finger (mimic)
    ]
    
    arm_stiffness = 1e4      # 增大刚度（原1e3）
    arm_damping = 2e3        # 增大阻尼（原1e2→1e3→2e3），抑制6DOF臂近限位振荡
    arm_force_limit = 1000   # 增大力矩限制（原100）

    gripper_stiffness = 1e4  # 增大夹爪刚度（原1e3）
    gripper_damping = 2e3    # 增大夹爪阻尼（原1e2→1e3→2e3），与臂阻尼匹配
    gripper_force_limit = 1000  # 增大夹爪力限制（原100）
    
    ee_link_name = "link6"
    
    # TCP offset from link6 to actual gripper center (in link6's local frame)
    # From URDF: joint7 origin is at [0, 0, 0.13503] relative to link6
    tcp_offset_translation = [0.0, 0.0, 0.13503]  # in meters
    
    # Robot configuration
    sensor_configs: ClassVar[list[CameraConfig]] = []

    @property
    def _controller_configs(self):
        """
        Define the default controller configurations for Piper robot.
        Supports various control modes including position, velocity, and delta operations.
        """
        
        # PD Joint Position Control
        arm_pd_joint_pos = PDJointPosControllerConfig(
            self.arm_joint_names,
            None,
            None,
            self.arm_stiffness,
            self.arm_damping,
            self.arm_force_limit,
            normalize_action=False,
        )
        arm_pd_joint_delta_pos = PDJointPosControllerConfig(
            self.arm_joint_names,
            -0.1,
            0.1,
            self.arm_stiffness,
            self.arm_damping,
            self.arm_force_limit,
            use_delta=True,
        )

        # PD Joint Velocity Control
        arm_pd_joint_vel = PDJointVelControllerConfig(
            self.arm_joint_names,
            -1.0,
            1.0,
            self.arm_damping,
            self.arm_force_limit,
        )

        # Gripper Control
        gripper_pd_joint_pos = PDJointPosMimicControllerConfig(
            self.gripper_joint_names,
            -0.01,  # closed
            0.04,   # open
            self.gripper_stiffness,
            self.gripper_damping,
            self.gripper_force_limit,
        )

        # Cartesian Space Control (uses inverse kinematics)
        arm_pd_ee_delta_pose = PDEEPoseControllerConfig(
            self.arm_joint_names,
            -0.1,
            0.1,
            self.arm_stiffness,
            self.arm_damping,
            self.arm_force_limit,
            ee_link=self.ee_link_name,
            urdf_path=self.urdf_path,
        )
        arm_pd_ee_target_delta_pose = deepcopy(arm_pd_ee_delta_pose)
        arm_pd_ee_target_delta_pose.use_target = True

        # Combining arm and gripper controllers
        controller_configs = dict(
            # PD Joint Position control
            pd_joint_pos=dict(
                arm=arm_pd_joint_pos,
                gripper=gripper_pd_joint_pos
            ),
            
            # PD Joint Delta Position control
            pd_joint_delta_pos=dict(
                arm=arm_pd_joint_delta_pos,
                gripper=gripper_pd_joint_pos
            ),
            
            # PD Joint Velocity control  
            pd_joint_vel=dict(
                arm=arm_pd_joint_vel,
                gripper=gripper_pd_joint_pos
            ),
            
            # Cartesian space control
            pd_ee_delta_pose=dict(
                arm=arm_pd_ee_delta_pose,
                gripper=gripper_pd_joint_pos
            ),
            
            # Cartesian space target control
            pd_ee_target_delta_pose=dict(
                arm=arm_pd_ee_target_delta_pose,
                gripper=gripper_pd_joint_pos
            ),
        )

        # Add default idle control
        controller_configs["pd_joint_pos"]["arm"].joint_delta_pos = 0
        
        return deepcopy_dict(controller_configs)

    def __init__(
        self,
        *args,
        **kwargs,
    ):
        """Initialize Piper robot agent"""
        super().__init__(*args, **kwargs)

    @property
    def tcp(self):
        """
        Get the Tool Center Point (TCP) with offset applied.
        For Piper, the TCP is at the gripper center, which is offset from link6.
        
        Returns a sapien.Pose with the TCP position and orientation.
        """
        # Get link6 pose
        link6 = sapien_utils.get_obj_by_name(
            self.robot.get_links(), self.ee_link_name
        )
        link6_pose = link6.pose
        
        # Apply TCP offset in link6's local frame
        # tcp_offset is in link6's local coordinates
        tcp_offset = sapien.Pose(self.tcp_offset_translation, [1, 0, 0, 0])
        
        # Transform to global frame: global_tcp_pose = link6_pose * local_tcp_offset
        tcp_pose_global = link6_pose * tcp_offset
        
        # Create a wrapper object that mimics the link's interface
        class TCPPoseWrapper:
            def __init__(self, pose):
                self.pose = pose
        
        return TCPPoseWrapper(tcp_pose_global)

    @property
    def _sensor_configs(self):
        """
        Sensor configurations for cameras mounted on the robot.
        Can be overridden to add wrist cameras, etc.
        """
        return self.sensor_configs

    @staticmethod
    def build_grasp_pose(approaching, closing, center):
        """Build a grasp pose for the end effector"""
        assert np.abs(1 - np.linalg.norm(approaching)) < 1e-3
        assert np.abs(1 - np.linalg.norm(closing)) < 1e-3
        assert np.abs(approaching @ closing) <= 1e-3
        ortho = np.cross(approaching, closing)
        T = np.eye(4)
        T[:3, :3] = np.stack([approaching, closing, ortho], axis=1)
        T[:3, 3] = center
        return sapien.Pose.from_transformation_matrix(T)

    def get_proprioception(self):
        """
        Get proprioceptive observations including:
        - Joint positions (qpos)
        - Joint velocities (qvel) 
        - End effector pose
        """
        obs = super().get_proprioception()
        
        # Add end-effector pose
        ee_link = sapien_utils.get_obj_by_name(
            self.robot.get_links(), self.ee_link_name
        )
        ee_pose = ee_link.pose
        obs.update(
            {
                "ee_pos": ee_pose.p,
                "ee_quat": ee_pose.q,
            }
        )
        
        return obs

    @staticmethod
    def build_gripper_keyframes(
        moving_qpos: np.ndarray, open_qpos=0.04, close_qpos=-0.01
    ) -> list[Keyframe]:
        """
        Build keyframes for gripper motion.
        
        Args:
            moving_qpos: Array of joint positions for the arm
            open_qpos: Gripper open position (default: 0.04)
            close_qpos: Gripper close position (default: -0.01)
            
        Returns:
            List of keyframes for the motion
        """
        gripper_keyframes = []
        
        # Open gripper
        gripper_keyframes.append(
            Keyframe(
                qpos=np.concatenate([moving_qpos, [open_qpos] * 2]),
                duration=0.5,
            )
        )
        
        # Close gripper
        gripper_keyframes.append(
            Keyframe(
                qpos=np.concatenate([moving_qpos, [close_qpos] * 2]),
                duration=0.5,
            )
        )
        
        return gripper_keyframes


def deepcopy_dict(d):
    """Deep copy a nested dictionary"""
    from copy import deepcopy
    return {k: deepcopy(v) for k, v in d.items()}