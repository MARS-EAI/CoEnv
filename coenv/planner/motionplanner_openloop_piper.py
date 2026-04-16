"""
Motion Planning for Piper Robot with Open-Loop Primitives
Adapted from PandaArmMotionPlanningSolver_OpenLoop for Piper robot specifics
"""
import numpy as np
import sapien
import trimesh

from mani_skill.agents.base_agent import BaseAgent
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.utils.structs.pose import to_sapien_pose
from utils.mplib_utils import FlexiblePlanner
from .utils import get_actor_obb, compute_grasp_info_by_obb, build_panda_gripper_grasp_pose_visual

from transforms3d import quaternions
from transforms3d.euler import quat2euler, euler2quat
from copy import deepcopy
import transforms3d as t3d
from typing import Union, List, Any
import sapien.physx as physx

OPEN = 1
CLOSED = -1

# TCP offset from link6 to gripper center (same as defined in Piper agent)
# From URDF: joint7 origin is at [0, 0, 0.13503] relative to link6
PIPER_TCP_OFFSET = np.array([0.0, 0.0, 0.13503])

# Import Piper agent
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agents.piper import Piper


class PiperArmMotionPlanningSolver_OpenLoop:
    """
    Motion planning solver for Piper robot with open-loop primitives.
    
    Key differences from Panda:
    - Piper: 6 DOF arm + 2 DOF gripper = 8 DOF total
    - Panda: 7 DOF arm + 2 DOF gripper = 9 DOF total
    - move_group: "link6" for Piper TCP
    """
    
    def __init__(
        self,
        env: BaseEnv,
        debug: bool = False,
        vis: bool = True,
        base_pose: Union[sapien.Pose, List[sapien.Pose]] = None,
        visualize_target_grasp_pose: bool = True,
        print_env_info: bool = True,
        joint_vel_limits=0.9,
        joint_acc_limits=0.9,
        is_multi_agent: bool = False,
    ):
        self.env = env
        self.base_env: BaseEnv = env.unwrapped
        self.is_multi_agent = is_multi_agent
        
        if self.is_multi_agent:
            assert hasattr(self.base_env.agent, "agents"), "Multi-agent environment must have agents attribute"
            self.env_agent: List[BaseAgent] = self.base_env.agent.agents
        else:
            self.env_agent: List[BaseAgent] = [self.base_env.agent, ]

        self.agent_num = len(self.env_agent) if is_multi_agent else 1

        self.robot = [agent.robot for agent in self.env_agent]
        self.base_pose = [base_pose, ] if not isinstance(base_pose, list) else base_pose  
        
        # Assume all agents have the same control mode and joint limits
        self.control_mode = self.env_agent[0].control_mode
        self.joint_vel_limits = joint_vel_limits
        self.joint_acc_limits = joint_acc_limits
        print(f"PiperArm Control Mode: {self.control_mode}")
        self.planner = self.setup_planner()

        self.debug = debug
        self.vis = vis
        self.print_env_info = print_env_info
        self.visualize_target_grasp_pose = visualize_target_grasp_pose
        self.gripper_state = [OPEN, ] * self.agent_num
        self.grasp_pose_visual = None
        if self.vis and self.visualize_target_grasp_pose:
            self.grasp_pose_visual = []
            for id in range(self.agent_num):
                self.grasp_pose_visual.append(
                    build_panda_gripper_grasp_pose_visual(self.base_env.scene, f"grasp_pose_visual_piper_{id}")
                )
                self.grasp_pose_visual[id].set_pose(self.base_pose[id])
        
        self.elapsed_steps = 0
        self.use_point_cloud = False
        self.collision_pts_changed = False
        self.all_collision_pts = None

    def render_wait(self):
        if not self.vis or not self.debug:
            return
        print("Press [c] to continue")
        viewer = self.base_env.render_human()
        while True:
            if viewer.window.key_down("c"):
                break
            self.base_env.render_human()

    def tcp_to_link6_pose(self, tcp_pose: sapien.Pose) -> sapien.Pose:
        """
        Convert TCP (gripper center) target pose to link6 target pose.
        
        The motion planner moves link6, but we want the TCP (gripper center)
        to reach the target. So we need to offset the target position backwards.
        
        Args:
            tcp_pose: The desired pose for the TCP (gripper center)
            
        Returns:
            The corresponding pose for link6 to achieve the TCP target
        """
        # Get position and quaternion as numpy arrays
        p = np.array(tcp_pose.p) if hasattr(tcp_pose.p, '__len__') else tcp_pose.p
        q = np.array(tcp_pose.q) if hasattr(tcp_pose.q, '__len__') else tcp_pose.q
        
        # Ensure they are numpy arrays (handle torch tensors)
        if hasattr(p, 'cpu'):
            p = p.cpu().numpy()
        if hasattr(q, 'cpu'):
            q = q.cpu().numpy()
        
        # Get the rotation matrix from the target TCP pose
        # transforms3d uses (w, x, y, z) format, same as sapien
        rot_matrix = t3d.quaternions.quat2mat(q)
        
        # The TCP offset is in link6's local frame, so we need to transform it to global
        # and subtract it from the TCP target position
        global_offset = rot_matrix @ PIPER_TCP_OFFSET
        
        # link6 position = tcp position - offset (in global frame)
        link6_pos = p - global_offset
        
        # Orientation remains the same
        return sapien.Pose(link6_pos, q)

    def setup_planner(self):
        """Setup motion planner for Piper robots"""
        planner_group = []
        for id in range(self.agent_num):
            link_names = [link.get_name() for link in self.robot[id].get_links()]
            joint_names = [joint.get_name() for joint in self.robot[id].get_active_joints()]
            
            # Piper specific: 6 DOF arm joints
            planner = FlexiblePlanner(
                urdf=self.env_agent[id].urdf_path,
                srdf=self.env_agent[id].urdf_path.replace(".urdf", ".srdf"),
                user_link_names=link_names,
                user_joint_names=joint_names,
                move_group="link6",  # Piper TCP link
                joint_vel_limits=np.ones(6) * self.joint_vel_limits,  # 6 joints for Piper
                joint_acc_limits=np.ones(6) * self.joint_acc_limits,  # 6 joints for Piper
            )
            self.base_pose[id] = to_sapien_pose(self.base_pose[id])
            planner.set_base_pose(np.hstack([self.base_pose[id].p, self.base_pose[id].q]))
            planner_group.append(planner)

        # Cache joint limits from the planner for clamping in follow_path
        self._joint_limits = planner_group[0].joint_limits if planner_group else None
        self._move_group_joint_indices = (
            planner_group[0].move_group_joint_indices if planner_group else None
        )
        return planner_group
                    
    def _clamp_qpos_to_limits(self, qpos):
        """Clamp joint positions to their limits to prevent oscillation.

        Parameters
        ----------
        qpos : np.ndarray
            Joint positions (move-group joints only, length 6 for Piper).

        Returns
        -------
        np.ndarray
            Clamped joint positions.
        """
        if self._joint_limits is None or self._move_group_joint_indices is None:
            return qpos
        clamped = qpos.copy()
        for local_i, global_i in enumerate(self._move_group_joint_indices):
            lo = self._joint_limits[global_i][0]
            hi = self._joint_limits[global_i][1]
            if clamped[local_i] < lo:
                clamped[local_i] = lo
            elif clamped[local_i] > hi:
                clamped[local_i] = hi
        return clamped

    def follow_path(self, result_group, move_id, refine_steps: int = 0):
        """Execute planned trajectory with joint limit clamping."""
        n_step = 0
        for i in range(len(result_group)):
            n_step = max(n_step, result_group[i]["position"].shape[0])
        
        for i in range(n_step + refine_steps):
            if not self.is_multi_agent:
                qpos = self._clamp_qpos_to_limits(
                    result_group[0]["position"][min(i, n_step - 1)]
                )
                if self.control_mode == "pd_joint_pos_vel":
                    qvel = result_group[0]["velocity"][min(i, n_step - 1)]
                    action = np.hstack([qpos, qvel, self.gripper_state])
                else:
                    action = np.hstack([qpos, self.gripper_state])
                obs, reward, terminated, truncated, info = self.env.step(action)
            else:
                action_dict = dict()
                for id in range(self.agent_num):
                    if id not in move_id:
                        # Keep current position for non-moving agents
                        qpos = self.robot[id].get_qpos()[0, :-2].cpu().numpy()  # Exclude gripper joints
                        qpos = self._clamp_qpos_to_limits(qpos)
                        if self.control_mode == "pd_joint_pos":
                            action = np.hstack([qpos, self.gripper_state[id]])
                        else:
                            action = np.hstack([qpos, qpos * 0, self.gripper_state[id]])
                        action_dict[f"piper-{id}"] = action
                    else:
                        # Execute planned motion
                        move_idx = move_id.index(id)
                        self_step = result_group[move_idx]["position"].shape[0]
                        if self_step == 0:
                            return True, None, None, None, None, None
                        qpos = self._clamp_qpos_to_limits(
                            result_group[move_idx]["position"][min(i, self_step - 1)]
                        )
                        if self.control_mode == "pd_joint_pos_vel":
                            qvel = result_group[move_idx]["velocity"][min(i, self_step - 1)]
                            action = np.hstack([qpos, qvel, self.gripper_state[id]])
                        else:
                            action = np.hstack([qpos, self.gripper_state[id]])
                        action_dict[f"piper-{id}"] = action
                
                obs, reward, terminated, truncated, info = self.env.step(action_dict)
            
            self.elapsed_steps += 1
            if self.print_env_info:
                print(f"[{self.elapsed_steps:3}] Env Output: reward={reward} info={info}")
            if self.vis:
                self.base_env.render_human()
        return True, obs, reward, terminated, truncated, info

    def move_to_pose_with_screw(
        self, pose: Union[Any, List[Any]], dry_run: bool = False, refine_steps: int = 0, 
        move_id: Union[int, List[int]] = 0, jump: int = 1
    ):
        """Move to target pose using screw motion planning
        
        NOTE: Input pose is the desired TCP (gripper center) pose.
        This function converts it to link6 pose for the motion planner.
        """
        pose = [pose, ] if not isinstance(pose, list) else pose
        pose = [to_sapien_pose(p) for p in pose]
        move_id = [move_id, ] if not isinstance(move_id, list) else move_id
        
        # Convert TCP target poses to link6 target poses for planning
        link6_poses = [self.tcp_to_link6_pose(p) for p in pose]
        
        if self.grasp_pose_visual is not None:
            for id in range(len(pose)):
                # Visual marker shows the TCP target (gripper center)
                self.grasp_pose_visual[move_id[id]].set_pose(pose[id])
            if self.vis:
                self.base_env.render_human()
        
        result_group = []
        for id in range(len(pose)):
            planner_id = move_id[id]
            # Use link6 pose for planning (not TCP pose)
            target_pose = link6_poses[id]
            result = self.planner[planner_id].plan_screw(
                np.concatenate([target_pose.p, target_pose.q]),
                self.robot[planner_id].get_qpos().cpu().numpy()[0],
                time_step=self.base_env.control_timestep,
                use_point_cloud=self.use_point_cloud,
            )
            
            if result["status"] != "Success":
                # Try again
                result = self.planner[planner_id].plan_screw(
                    np.concatenate([target_pose.p, target_pose.q]),
                    self.robot[planner_id].get_qpos().cpu().numpy()[0],
                    time_step=self.base_env.control_timestep,
                    use_point_cloud=self.use_point_cloud,
                )
                if result["status"] != "Success":
                    print(f"Failed to plan screw motion for agent {id}")
                    self.render_wait()
                    return -1
            
            self.render_wait()
            if dry_run:
                return result
            result_group.append(result)
        
        return self.follow_path(result_group, move_id, refine_steps=refine_steps)
    
    def open_gripper(self, open_id: Union[int, List[int]] = 0):
        """Open gripper(s)"""
        open_id = [open_id, ] if not isinstance(open_id, list) else open_id
        for i in range(20):
            if not self.is_multi_agent:
                self.gripper_state[0] = min(self.gripper_state[0] + 0.1, OPEN)
                qpos = self.robot[0].get_qpos()[0, :-2].cpu().numpy()
                if self.control_mode == "pd_joint_pos":
                    action = np.hstack([qpos, self.gripper_state[0]])
                else:
                    action = np.hstack([qpos, qpos * 0, self.gripper_state[0]])
                obs, reward, terminated, truncated, info = self.env.step(action)
            else:
                action_dict = dict()
                for id in range(self.agent_num):
                    qpos = self.robot[id].get_qpos()[0, :-2].cpu().numpy()
                    if self.control_mode == "pd_joint_pos":
                        action = np.hstack([qpos, self.gripper_state[id]])
                    else:
                        action = np.hstack([qpos, qpos * 0, self.gripper_state[id]])
                    if id in open_id:
                        self.gripper_state[id] = min(self.gripper_state[id] + 0.1, OPEN)
                        action[-1] = self.gripper_state[id]
                    action_dict[f"piper-{id}"] = action
                obs, reward, terminated, truncated, info = self.env.step(action_dict)
            
            self.elapsed_steps += 1
            if self.print_env_info:
                print(f"[{self.elapsed_steps:3}] Env Output: reward={reward} info={info}")
            if self.vis:
                self.base_env.render_human()
        return obs, reward, terminated, truncated, info

    def close_gripper(self, close_id: Union[int, List[int]] = 0):
        """Close gripper(s)"""
        close_id = [close_id, ] if not isinstance(close_id, list) else close_id
        for i in range(20):
            if not self.is_multi_agent:
                self.gripper_state[0] = max(self.gripper_state[0] - 0.1, CLOSED)
                qpos = self.robot[0].get_qpos()[0, :-2].cpu().numpy()
                if self.control_mode == "pd_joint_pos":
                    action = np.hstack([qpos, self.gripper_state[0]])
                else:
                    action = np.hstack([qpos, qpos * 0, self.gripper_state[0]])
                obs, reward, terminated, truncated, info = self.env.step(action)
            else:
                action_dict = dict()
                for id in range(self.agent_num):
                    qpos = self.robot[id].get_qpos()[0, :-2].cpu().numpy()
                    if self.control_mode == "pd_joint_pos":
                        action = np.hstack([qpos, self.gripper_state[id]])
                    else:
                        action = np.hstack([qpos, qpos * 0, self.gripper_state[id]])
                    if id in close_id:
                        self.gripper_state[id] = max(self.gripper_state[id] - 0.1, CLOSED)
                        action[-1] = self.gripper_state[id]
                    action_dict[f"piper-{id}"] = action
                obs, reward, terminated, truncated, info = self.env.step(action_dict)
            
            self.elapsed_steps += 1
            if self.print_env_info:
                print(f"[{self.elapsed_steps:3}] Env Output: reward={reward} info={info}")
            if self.vis:
                self.base_env.render_human()
        return obs, reward, terminated, truncated, info

    # ================== Open-Loop Motion Primitives ==================
    
    def PUSH(self, delta_x: Union[float, List[float]], delta_y: Union[float, List[float]], 
             agent_id: Union[int, List[int]] = 0):
        """
        Move the end-effector horizontally by (δx, δy) while maintaining current height.
        水平移动末端执行器，保持当前高度不变
        """
        agent_id = [agent_id, ] if not isinstance(agent_id, list) else agent_id
        delta_x = [delta_x, ] if not isinstance(delta_x, list) else delta_x
        delta_y = [delta_y, ] if not isinstance(delta_y, list) else delta_y
        
        if len(delta_x) == 1 and len(agent_id) > 1:
            delta_x = delta_x * len(agent_id)
        if len(delta_y) == 1 and len(agent_id) > 1:
            delta_y = delta_y * len(agent_id)
        
        assert len(agent_id) == len(delta_x) == len(delta_y), \
            f"agent_id, delta_x, delta_y must have same length"
        
        pose_list = []
        for id, dx, dy in zip(agent_id, delta_x, delta_y):
            current_pose = self.env_agent[id].tcp.pose
            current_pos = current_pose.p[0].cpu().numpy()
            new_pos = current_pos + np.array([dx, dy, 0])
            new_pose = sapien.Pose(new_pos, current_pose.q[0])
            pose_list.append(new_pose)
        
        return self.move_to_pose_with_screw(
            pose=pose_list,
            move_id=agent_id,
            refine_steps=self.PIPER_REFINE_STEPS,
        )
    
    def LIFT(self, delta_z: Union[float, List[float]], agent_id: Union[int, List[int]] = 0):
        """
        Move the end-effector upwards along the z-axis by δz.
        沿z轴向上移动末端执行器
        """
        agent_id = [agent_id, ] if not isinstance(agent_id, list) else agent_id
        delta_z = [delta_z, ] if not isinstance(delta_z, list) else delta_z
        
        if len(delta_z) == 1 and len(agent_id) > 1:
            delta_z = delta_z * len(agent_id)
        
        assert len(agent_id) == len(delta_z), \
            f"agent_id and delta_z must have same length"
        
        pose_list = []
        for id, dz in zip(agent_id, delta_z):
            current_pose = self.env_agent[id].tcp.pose
            current_pos = current_pose.p[0].cpu().numpy()
            new_pos = current_pos + np.array([0, 0, dz])
            new_pose = sapien.Pose(new_pos, current_pose.q[0])
            pose_list.append(new_pose)
        
        return self.move_to_pose_with_screw(
            pose=pose_list,
            move_id=agent_id,
            refine_steps=self.PIPER_REFINE_STEPS,
        )
    
    def DESCEND(self, delta_z: Union[float, List[float]], agent_id: Union[int, List[int]] = 0):
        """
        Move the end-effector downwards along the z-axis by δz.
        沿z轴向下移动末端执行器
        """
        if isinstance(delta_z, list):
            delta_z = [-dz for dz in delta_z]
        else:
            delta_z = -delta_z
        return self.LIFT(delta_z, agent_id=agent_id)
    
    def GRASP(self, target_width: Union[float, List[float]], agent_id: Union[int, List[int]] = 0, steps: int = 20):
        """
        Adjust gripper to target width d (in meters), -1 is fully closed, 1 is fully open.
        将夹爪调整到目标宽度d（米），-1为完全关闭，1为完全打开
        """
        agent_id = [agent_id, ] if not isinstance(agent_id, list) else agent_id
        target_width = [target_width, ] if not isinstance(target_width, list) else target_width
        
        if len(target_width) == 1 and len(agent_id) > 1:
            target_width = target_width * len(agent_id)
        
        assert len(agent_id) == len(target_width), \
            f"agent_id and target_width must have same length"
        
        target_width = [np.clip(tw, CLOSED, OPEN) for tw in target_width]
        
        all_at_target = True
        step_sizes = []
        current_widths = []
        for id, tw in zip(agent_id, target_width):
            cw = self.gripper_state[id]
            current_widths.append(cw)
            if abs(cw - tw) >= 0.01:
                all_at_target = False
                step_sizes.append((tw - cw) / steps)
            else:
                step_sizes.append(0)
        
        if all_at_target:
            return None, None, None, None, None
        
        for i in range(steps):
            new_widths = {}
            for idx, (id, tw, cw, step_size) in enumerate(zip(agent_id, target_width, current_widths, step_sizes)):
                if step_size != 0:
                    new_width = cw + step_size * (i + 1)
                    new_width = np.clip(new_width, CLOSED, OPEN)
                    new_widths[id] = new_width
                else:
                    new_widths[id] = self.gripper_state[id]
            
            if not self.is_multi_agent:
                self.gripper_state[0] = new_widths[agent_id[0]]
                qpos = self.robot[0].get_qpos()[0, :-2].cpu().numpy()
                if self.control_mode == "pd_joint_pos":
                    action = np.hstack([qpos, self.gripper_state[0]])
                else:
                    action = np.hstack([qpos, qpos * 0, self.gripper_state[0]])
                obs, reward, terminated, truncated, info = self.env.step(action)
            else:
                action_dict = dict()
                for id in range(self.agent_num):
                    qpos = self.robot[id].get_qpos()[0, :-2].cpu().numpy()
                    if self.control_mode == "pd_joint_pos":
                        action = np.hstack([qpos, self.gripper_state[id]])
                    else:
                        action = np.hstack([qpos, qpos * 0, self.gripper_state[id]])
                    
                    if id in agent_id:
                        self.gripper_state[id] = new_widths[id]
                        action[-1] = self.gripper_state[id]
                    
                    action_dict[f"piper-{id}"] = action
                obs, reward, terminated, truncated, info = self.env.step(action_dict)
            
            self.elapsed_steps += 1
            if self.print_env_info:
                width_str = ", ".join([f"agent{id}:{new_widths[id]:.3f}" for id in agent_id])
                print(f"[{self.elapsed_steps:3}] GRASP: {width_str}")
            if self.vis:
                self.base_env.render_human()
        
        return obs, reward, terminated, truncated, info
    
    def RELEASE(self, agent_id: Union[int, List[int]] = 0):
        """
        Fully open the gripper.
        完全打开夹爪
        """
        return self.open_gripper(open_id=agent_id)
    
    def ROTATE(self, delta_yaw: Union[float, List[float]] = 0, 
                delta_pitch: Union[float, List[float]] = 0,
                delta_roll: Union[float, List[float]] = 0,
                agent_id: Union[int, List[int]] = 0):
        """
        Adjust end-effector orientation relative to current by (δyaw, δpitch, δroll) in radians.
        相对于当前姿态调整末端执行器的欧拉角 (弧度)
        欧拉角顺序: [roll, pitch, yaw] 对应 [X, Y, Z] 轴
        """
        agent_id = [agent_id, ] if not isinstance(agent_id, list) else agent_id
        delta_yaw = [delta_yaw, ] if not isinstance(delta_yaw, list) else delta_yaw
        delta_pitch = [delta_pitch, ] if not isinstance(delta_pitch, list) else delta_pitch
        delta_roll = [delta_roll, ] if not isinstance(delta_roll, list) else delta_roll
        
        # 如果只有一个delta值但有多个agent，则应用到所有agent
        if len(delta_yaw) == 1 and len(agent_id) > 1:
            delta_yaw = delta_yaw * len(agent_id)
        if len(delta_pitch) == 1 and len(agent_id) > 1:
            delta_pitch = delta_pitch * len(agent_id)
        if len(delta_roll) == 1 and len(agent_id) > 1:
            delta_roll = delta_roll * len(agent_id)
        
        assert len(agent_id) == len(delta_yaw) == len(delta_pitch) == len(delta_roll), \
            f"agent_id ({len(agent_id)}), delta_yaw ({len(delta_yaw)}), delta_pitch ({len(delta_pitch)}), delta_roll ({len(delta_roll)}) must have same length"
        
        pose_list = []
        for id, dy, dp, dr in zip(agent_id, delta_yaw, delta_pitch, delta_roll):
            current_pose = self.env_agent[id].tcp.pose
            current_q = current_pose.q[0].cpu().numpy()
            
            # 获取当前的欧拉角 [roll, pitch, yaw]
            current_euler = quat2euler(current_q)
            
            # 计算新的欧拉角
            new_roll = current_euler[0] + dr
            new_pitch = current_euler[1] + dp
            new_yaw = current_euler[2] + dy
            
            # 转换回四元数
            new_q = euler2quat(new_roll, new_pitch, new_yaw)
            new_pose = sapien.Pose(current_pose.p[0], new_q)
            pose_list.append(new_pose)
        
        return self.move_to_pose_with_screw(
            pose=pose_list,
            move_id=agent_id,
            refine_steps=self.PIPER_REFINE_STEPS,
        )
    
    # Default stabilization steps for Piper to let PD controller converge
    # after reaching the target. Piper (6-DOF) is more sensitive to residual
    # oscillation near joint limits than the 7-DOF Franka.
    PIPER_REFINE_STEPS = 30

    def MOVE(self, delta_x: Union[float, List[float]], delta_y: Union[float, List[float]], 
             delta_z: Union[float, List[float]], agent_id: Union[int, List[int]] = 0):
        """
        Move the end-effector from current position by (δx, δy, δz).
        从当前位置移动末端执行器 (δx, δy, δz)

        If the target exceeds joint limits, the robot moves as close as
        possible without oscillation, and a warning is printed.
        """
        agent_id = [agent_id, ] if not isinstance(agent_id, list) else agent_id
        delta_x = [delta_x, ] if not isinstance(delta_x, list) else delta_x
        delta_y = [delta_y, ] if not isinstance(delta_y, list) else delta_y
        delta_z = [delta_z, ] if not isinstance(delta_z, list) else delta_z
        
        if len(delta_x) == 1 and len(agent_id) > 1:
            delta_x = delta_x * len(agent_id)
        if len(delta_y) == 1 and len(agent_id) > 1:
            delta_y = delta_y * len(agent_id)
        if len(delta_z) == 1 and len(agent_id) > 1:
            delta_z = delta_z * len(agent_id)
        
        assert len(agent_id) == len(delta_x) == len(delta_y) == len(delta_z), \
            f"agent_id, delta_x, delta_y, delta_z must have same length"
        
        # Record positions before movement for post-check
        before_positions = {}
        target_positions = {}
        pose_list = []
        for id, dx, dy, dz in zip(agent_id, delta_x, delta_y, delta_z):
            current_pose = self.env_agent[id].tcp.pose
            current_pos = current_pose.p[0].cpu().numpy()
            before_positions[id] = current_pos.copy()
            new_pos = current_pos + np.array([dx, dy, dz])
            target_positions[id] = new_pos.copy()
            new_pose = sapien.Pose(new_pos, current_pose.q[0])
            pose_list.append(new_pose)
        
        result = self.move_to_pose_with_screw(
            pose=pose_list,
            move_id=agent_id,
            refine_steps=self.PIPER_REFINE_STEPS,
        )

        # Post-move check: report if actual position differs significantly from target
        if result != -1:
            for id in agent_id:
                actual_pos = self.env_agent[id].tcp.pose.p[0].cpu().numpy()
                target_pos = target_positions[id]
                error = np.linalg.norm(actual_pos - target_pos)
                if error > 0.02:  # > 2cm deviation
                    print(f"  [MOVE] ⚠️ Piper agent {id}: target deviation {error:.3f}m "
                          f"(target=[{target_pos[0]:.3f},{target_pos[1]:.3f},{target_pos[2]:.3f}], "
                          f"actual=[{actual_pos[0]:.3f},{actual_pos[1]:.3f},{actual_pos[2]:.3f}]) "
                          f"— likely near joint limits")

        return result

    def close(self):
        pass
