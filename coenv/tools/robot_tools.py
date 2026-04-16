"""
Robot Tools for Franka Manipulation

Provides RobotController for executing robot actions and querying robot/object states.
Decoupled from VLM workflow so it can be reused in different scripts.

Also provides MultiArmRobotController for multi-arm tasks (dual Franka or 2 Piper + 1 Franka).
"""

import numpy as np
import sapien
from typing import Dict, Any, Optional, List, Union
from transforms3d.euler import quat2euler

from planner.motionplanner_openloop import PandaArmMotionPlanningSolver_OpenLoop


def _normalize_yaw(yaw: float) -> float:
    """Normalize yaw to (-π, π].

    NOTE: Previously this mapped yaw into (-π/2, π/2] assuming π symmetry
    of symmetric grippers. However, that symmetry only holds when pitch=0
    (top-down grasp). When pitch≠0 (e.g. side grasp), yaw and yaw+π
    produce DIFFERENT orientations, so we must preserve the full range.
    """
    while yaw > np.pi:
        yaw -= 2 * np.pi
    while yaw <= -np.pi:
        yaw += 2 * np.pi
    return yaw
from planner.motionplanner_openloop_piper import PiperArmMotionPlanningSolver_OpenLoop


# ------------------------------------------------------------------
# Action type constants (for OpenAI function-calling if needed)
# ------------------------------------------------------------------

ROBOT_TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "MOVE",
            "description": "Move end-effector by delta position (keeps current orientation)",
            "parameters": {
                "type": "object",
                "properties": {
                    "delta_x": {"type": "number", "description": "X displacement (m)"},
                    "delta_y": {"type": "number", "description": "Y displacement (m)"},
                    "delta_z": {"type": "number", "description": "Z displacement (m)"},
                },
                "required": ["delta_x", "delta_y", "delta_z"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ROTATE",
            "description": "Rotate end-effector yaw angle",
            "parameters": {
                "type": "object",
                "properties": {
                    "delta_yaw": {"type": "number", "description": "Yaw rotation (rad)"},
                },
                "required": ["delta_yaw"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ALIGN_GRASP",
            "description": "Automatically move to ideal grasp pose (position + orientation)",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "GRASP",
            "description": "Close gripper to grasp object",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_width": {
                        "type": "number",
                        "description": "Target gripper width (use -1 to close)",
                    },
                },
                "required": ["target_width"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "RELEASE",
            "description": "Open gripper to release object",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
]

ROBOT_TOOL_NAMES = {"MOVE", "ROTATE", "ALIGN_GRASP", "GRASP", "RELEASE"}


# ------------------------------------------------------------------
# RobotController
# ------------------------------------------------------------------

class RobotController:
    """Franka robot controller for execution and state querying.
    
    Handles robot action execution, state queries, and task checking.
    Designed to work with multi-agent environments where Franka is one of several agents.
    
    Parameters
    ----------
    env : gymnasium.Env
        The ManiSkill environment.
    franka_agent : Agent
        The Franka agent object.
    all_agents : List[Agent]
        List of all agents in the environment.
    franka_index : int
        Index of Franka in the agent list (default: 2).
    cube_object : Optional[Any]
        The cube object to manipulate (if any).
    cube_initial_pos : Optional[List[float]]
        Initial position of the cube [x, y, z].
    """
    
    def __init__(
        self,
        env,
        franka_agent,
        all_agents: List[Any],
        franka_index: int = 2,
        cube_object: Optional[Any] = None,
        cube_initial_pos: Optional[List[float]] = None,
    ):
        self.env = env
        self.franka = franka_agent
        self.all_agents = all_agents
        self.franka_index = franka_index
        self.cube = cube_object
        self.cube_initial_pos = cube_initial_pos or [0.0, 0.0, 0.0]
        
        # 夹爪状态字典 (假设有2个piper + 1个franka)
        self.gripper_states = {
            "piper-0": 1.0,
            "piper-1": 1.0,
            f"panda-{franka_index}": 1.0,
        }
        
        # 创建Motion Planner
        franka_base_pose = self.franka.robot.pose
        self.solver = self._create_franka_solver(franka_base_pose)
        print("✓ RobotController 初始化完成")
    
    # ---- Solver creation ----
    
    def _create_franka_solver(self, franka_base_pose):
        """创建Franka的motion planner"""
        
        class FrankaEnvWrapper:
            """环境包装器，让单独的solver能在多机器人环境中工作"""
            def __init__(wrapper_self, real_env, franka_agent, all_agents, gripper_states):
                wrapper_self.real_env = real_env
                wrapper_self.franka_agent = franka_agent
                wrapper_self.all_agents = all_agents
                wrapper_self.gripper_states = gripper_states
                wrapper_self._unwrapped = type('obj', (object,), {
                    'agent': franka_agent,
                    'scene': real_env.unwrapped.scene,
                    'control_timestep': real_env.unwrapped.control_timestep,
                    'render_human': real_env.unwrapped.render_human
                })()
            
            @property
            def unwrapped(wrapper_self):
                return wrapper_self._unwrapped
            
            def step(wrapper_self, action):
                """执行动作，同时保持其他机器人不动"""
                action_dict = {}
                
                # Franka动作
                action_dict[f"panda-{wrapper_self.real_env.unwrapped.controller.franka_index}"] = action
                
                # 保持Piper机器人不动
                for i in range(len(wrapper_self.all_agents)):
                    if i == wrapper_self.real_env.unwrapped.controller.franka_index:
                        continue
                    piper = wrapper_self.all_agents[i]
                    qpos = piper.robot.get_qpos()[0, :-2].cpu().numpy()
                    piper_action = np.hstack([qpos, wrapper_self.gripper_states[f"piper-{i}"]])
                    action_dict[f"piper-{i}"] = piper_action
                
                return wrapper_self.real_env.step(action_dict)
        
        # 临时注入controller引用以便wrapper能访问franka_index
        class TempController:
            def __init__(self, franka_index):
                self.franka_index = franka_index
        self.env.unwrapped.controller = TempController(self.franka_index)
        
        wrapper = FrankaEnvWrapper(self.env, self.franka, self.all_agents, self.gripper_states)
        
        solver = PandaArmMotionPlanningSolver_OpenLoop(
            env=wrapper,
            debug=False,
            vis=False,
            base_pose=franka_base_pose,
            visualize_target_grasp_pose=False,
            print_env_info=False,
            is_multi_agent=False,
        )
        solver.gripper_state = [self.gripper_states[f"panda-{self.franka_index}"]]
        
        return solver
    
    # ---- State queries ----
    
    def get_franka_state(self) -> Dict[str, Any]:
        """获取Franka当前状态"""
        tcp_pose = self.franka.tcp.pose
        pos = tcp_pose.p[0].cpu().numpy()
        quat = tcp_pose.q[0].cpu().numpy()
        gripper = self.gripper_states[f"panda-{self.franka_index}"]
        
        euler = quat2euler(quat)  # roll, pitch, yaw
        # Normalize yaw to (-π/2, π/2] so the VLM sees the canonical value
        euler = (euler[0], euler[1], _normalize_yaw(euler[2]))
        
        return {
            "position": pos.tolist(),
            "orientation": quat.tolist(),
            "euler_rpy": list(euler),
            "gripper": gripper,
        }
    
    def get_cube_state(self) -> Dict[str, Any]:
        """获取方块状态"""
        if self.cube is None:
            return {
                "position": [0.0, 0.0, 0.0],
                "z": 0.0,
                "is_lifted": False,
            }
        
        cube_pos = self.cube.pose.p[0].cpu().numpy()
        return {
            "position": cube_pos.tolist(),
            "z": float(cube_pos[2]),
            "is_lifted": float(cube_pos[2]) > 0.08,
        }
    
    def is_cube_grasped(self) -> bool:
        """检查方块是否被夹住"""
        if self.cube is None:
            return False
        
        try:
            is_grasped = self.franka.is_grasping(self.cube)
            if hasattr(is_grasped, 'item'):
                return bool(is_grasped.item())
            elif hasattr(is_grasped, '__getitem__'):
                return bool(is_grasped[0])
            return bool(is_grasped)
        except Exception as e:
            print(f"[警告] is_grasping检查失败: {e}，使用备用方法")
            # 备用方法
            cube_state = self.get_cube_state()
            franka_state = self.get_franka_state()
            gripper_closed = franka_state['gripper'] < 0
            cube_z = cube_state['z']
            return gripper_closed and cube_z > 0.03
    
    def check_task_success(self) -> bool:
        """检查任务是否成功完成：方块被放到旁边"""
        if self.cube is None:
            return False
        
        cube_state = self.get_cube_state()
        franka_state = self.get_franka_state()
        cube_pos = np.array(cube_state['position'])
        
        # 成功条件：方块在桌面上（z < 0.05）且离初始位置水平距离 > 0.08m
        # 且夹爪已打开（已放下）
        dx = cube_pos[0] - self.cube_initial_pos[0]
        dy = cube_pos[1] - self.cube_initial_pos[1]
        horizontal_dist = np.sqrt(dx**2 + dy**2)
        cube_on_table = cube_state["z"] < 0.05
        gripper_open = franka_state['gripper'] > 0.5
        
        if horizontal_dist > 0.08 and cube_on_table and gripper_open:
            print(f"\n[环境检测] 方块已放到旁边！水平距离={horizontal_dist:.3f}m, z={cube_state['z']:.3f} → 任务成功！")
            return True
        return False
    
    def compute_ideal_grasp_pose(self) -> Optional[np.ndarray]:
        """使用OBB方法计算方块的理想抓取姿态"""
        if self.cube is None:
            return None
        
        try:
            grasp_pose = self.solver.get_grasp_pose_from_obb(
                self.cube, agent_id=0
            )
            return grasp_pose  # [x, y, z, qw, qx, qy, qz]
        except Exception as e:
            print(f"[警告] 自动计算抓取姿态失败: {e}")
            return None
    
    # ---- Action execution ----
    
    def execute_action(self, action: Dict[str, Any]) -> bool:
        """执行单个动作
        
        Parameters
        ----------
        action : dict
            动作字典，格式: {"type": "ACTION_NAME", "params": {...}}
        
        Returns
        -------
        bool
            是否执行成功
        """
        action_type = action['type'].upper()
        params = action.get('params', {})
        
        print(f"\n  执行动作: {action_type}")
        print(f"  参数: {params}")
        
        try:
            if action_type == 'ALIGN_GRASP':
                # 自动计算并移动到理想抓取姿态
                ideal_grasp = self.compute_ideal_grasp_pose()
                if ideal_grasp is None:
                    print(f"  [失败] 无法计算理想抓取姿态")
                    return False
                target_pose = sapien.Pose(ideal_grasp[:3], ideal_grasp[3:])
                result = self.solver.move_to_pose_with_screw(
                    pose=target_pose,
                    move_id=0,
                    refine_steps=0
                )
            
            elif action_type == 'MOVE':
                dx = params.get('delta_x', 0.0)
                dy = params.get('delta_y', 0.0)
                dz = params.get('delta_z', 0.0)
                result = self.solver.MOVE(
                    delta_x=dx,
                    delta_y=dy,
                    delta_z=dz,
                    agent_id=0
                )
            
            elif action_type == 'ROTATE':
                delta_yaw = params.get('delta_yaw', 0.0)
                result = self.solver.ROTATE(
                    delta_yaw=delta_yaw,
                    agent_id=0
                )
            
            elif action_type == 'GRASP':
                target_width = params.get('target_width', -1)
                result = self.solver.GRASP(
                    target_width=target_width,
                    agent_id=0
                )
                # 同步夹爪状态
                self.gripper_states[f"panda-{self.franka_index}"] = self.solver.gripper_state[0]
                
                # GRASP后等待物理引擎稳定
                import time
                time.sleep(0.1)
                
                # 执行几步环境step让物理稳定
                for _ in range(5):
                    action_dict = {}
                    for i in range(len(self.all_agents)):
                        agent = self.all_agents[i]
                        qpos = agent.robot.get_qpos()[0, :-2].cpu().numpy()
                        if i == self.franka_index:
                            key = f"panda-{i}"
                        else:
                            key = f"piper-{i}"
                        action_dict[key] = np.hstack([qpos, self.gripper_states[key]])
                    self.env.step(action_dict)
            
            elif action_type == 'RELEASE':
                result = self.solver.RELEASE(agent_id=0)
                self.gripper_states[f"panda-{self.franka_index}"] = 1.0
            
            else:
                print(f"  [错误] 未知动作类型: {action_type}")
                return False
            
            # 检查执行结果
            if result == -1:
                print(f"  [失败] Motion planning失败")
                return False
            
            print(f"  [成功] 动作执行完成")
            return True
        
        except Exception as e:
            print(f"  [错误] 执行动作时出错: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    # ---- Context building helpers (optional) ----
    
    def get_state_description(self) -> str:
        """获取当前状态的文本描述（用于prompt）"""
        franka_state = self.get_franka_state()
        cube_state = self.get_cube_state()
        is_grasped = self.is_cube_grasped()
        
        gripper_pos = franka_state['position']
        euler_rpy = franka_state['euler_rpy']
        cube_pos = cube_state['position']
        
        desc = f"""【末端执行器】
  位置: x={gripper_pos[0]:.4f}, y={gripper_pos[1]:.4f}, z={gripper_pos[2]:.4f}
  朝向(欧拉角): roll={euler_rpy[0]:.3f}, pitch={euler_rpy[1]:.3f}, yaw={euler_rpy[2]:.3f} (弧度)
  夹爪: {franka_state['gripper']:.2f} (1=打开, -1=闭合)

【紫色方块】
  位置: x={cube_pos[0]:.4f}, y={cube_pos[1]:.4f}, z={cube_pos[2]:.4f}
  初始位置: x={self.cube_initial_pos[0]:.4f}, y={self.cube_initial_pos[1]:.4f}, z={self.cube_initial_pos[2]:.4f}
  夹住状态: {'✓ 已夹住' if is_grasped else '✗ 未夹住'}"""

        return desc


# ------------------------------------------------------------------
# MultiArmRobotController
# ------------------------------------------------------------------

class MultiArmRobotController:
    """Multi-arm robot controller supporting both dual-Franka and 3-arm configurations.

    This controller handles:
    - Dual Franka: Two Panda robots (is_multi_agent=True with PandaSolver)
    - 3-arm: 2 Piper + 1 Franka (separate PiperSolver and PandaSolver)

    Parameters
    ----------
    env : gymnasium.Env
        The ManiSkill environment.
    task_config : TaskConfig
        Task configuration from task_configs.py.
    """

    def __init__(self, env, task_config, visualize=False):
        from .task_configs import TaskConfig, RobotConfig

        self.env = env
        self.task_config = task_config
        self.agents = env.unwrapped.agent.agents
        self.visualize = visualize

        # Robot groups: map robot_type -> list of robot_ids
        # e.g., {"franka": [0,1]} or {"piper": [0,1], "franka": [2]}
        self.robot_groups: Dict[str, List[int]] = {}

        # Solvers: map robot_type -> solver
        self.solvers: Dict[str, Any] = {}

        # Gripper states for all robots: {"panda-0": 1.0, "piper-1": 1.0, ...}
        self.gripper_states: Dict[str, float] = {}

        # Setup from config
        self._setup_from_config()

        print(f"✓ MultiArmRobotController initialized for task: {task_config.task_name}")
        print(f"  Robot groups: {self.robot_groups}")
        print(f"  Gripper states: {self.gripper_states}")

    def _setup_from_config(self):
        """Setup robot groups and create appropriate solvers based on task config."""
        # Group robots by type
        for robot in self.task_config.robots:
            if robot.robot_type not in self.robot_groups:
                self.robot_groups[robot.robot_type] = []
            self.robot_groups[robot.robot_type].append(robot.robot_id)

        # Initialize gripper states
        for robot in self.task_config.robots:
            if robot.robot_type == "franka":
                key = f"panda-{robot.robot_id}"
            else:
                key = f"piper-{robot.robot_id}"
            self.gripper_states[key] = 1.0  # All grippers start open

        # Create solvers based on configuration
        if "franka" in self.robot_groups and "piper" not in self.robot_groups:
            # Dual Franka configuration
            self._setup_dual_franka_solver()
        else:
            # Mixed configuration (Piper + Franka)
            self._setup_mixed_solvers()

    def _setup_dual_franka_solver(self):
        """Setup solver for dual Franka (is_multi_agent=True)."""
        franka_ids = self.robot_groups["franka"]
        base_poses = [self.agents[i].robot.pose for i in franka_ids]

        # Create single multi-agent Panda solver
        self.solvers["franka"] = PandaArmMotionPlanningSolver_OpenLoop(
            env=self.env,
            debug=False,
            vis=self.visualize,
            base_pose=base_poses,
            visualize_target_grasp_pose=self.visualize,
            print_env_info=False,
            is_multi_agent=True,
        )
        # Initialize gripper states in solver
        self.solvers["franka"].gripper_state = [1.0] * len(franka_ids)
        print(f"  ✓ Dual Franka solver initialized (multi-agent mode)")

    def _setup_mixed_solvers(self):
        """Setup separate solvers for Piper and Franka robots."""
        # Build robot info dict for wrapper
        all_robots_info = self._build_robots_info()

        # Setup Piper solver if we have Piper robots
        if "piper" in self.robot_groups:
            piper_ids = self.robot_groups["piper"]
            piper_base_poses = [self.agents[i].robot.pose for i in piper_ids]
            piper_agents = [self.agents[i] for i in piper_ids]

            # Create wrapper for Piper
            piper_wrapper = self._create_piper_wrapper(piper_ids, all_robots_info)

            self.solvers["piper"] = PiperArmMotionPlanningSolver_OpenLoop(
                env=piper_wrapper,
                debug=False,
                vis=self.visualize,
                base_pose=piper_base_poses,
                visualize_target_grasp_pose=self.visualize,
                print_env_info=False,
                is_multi_agent=True,
            )
            self.solvers["piper"].gripper_state = [1.0] * len(piper_ids)
            print(f"  ✓ Piper solver initialized for robots: {piper_ids}")

        # Setup Franka solver if we have Franka robots
        if "franka" in self.robot_groups:
            franka_ids = self.robot_groups["franka"]
            # For 3-arm config, Franka is typically at index 2
            franka_id = franka_ids[0]
            franka_base_pose = self.agents[franka_id].robot.pose

            # Create wrapper for Franka
            franka_wrapper = self._create_franka_wrapper(franka_id, all_robots_info)

            self.solvers["franka"] = PandaArmMotionPlanningSolver_OpenLoop(
                env=franka_wrapper,
                debug=False,
                vis=self.visualize,
                base_pose=franka_base_pose,
                visualize_target_grasp_pose=self.visualize,
                print_env_info=False,
                is_multi_agent=False,
            )
            self.solvers["franka"].gripper_state = [1.0]
            print(f"  ✓ Franka solver initialized for robot: {franka_id}")

    def _build_robots_info(self) -> Dict[str, tuple]:
        """Build robots info dict for environment wrappers."""
        all_robots_info = {}

        # Add Piper robots
        if "piper" in self.robot_groups:
            piper_gripper_states = [self.gripper_states.get(f"piper-{i}", 1.0)
                                     for i in self.robot_groups["piper"]]
            for idx, robot_id in enumerate(self.robot_groups["piper"]):
                all_robots_info[f"piper-{robot_id}"] = (
                    self.agents[robot_id].robot,
                    idx,
                    piper_gripper_states
                )

        # Add Franka robots
        if "franka" in self.robot_groups:
            franka_gripper_states = [self.gripper_states.get(f"panda-{i}", 1.0)
                                      for i in self.robot_groups["franka"]]
            for idx, robot_id in enumerate(self.robot_groups["franka"]):
                all_robots_info[f"panda-{robot_id}"] = (
                    self.agents[robot_id].robot,
                    idx,
                    franka_gripper_states
                )

        return all_robots_info

    def _create_piper_wrapper(self, piper_ids: List[int], all_robots_info: Dict):
        """Create environment wrapper for Piper solver."""
        piper_agents = [self.agents[i] for i in piper_ids]
        controller = self

        class PiperEnvWrapper:
            def __init__(wrapper_self, real_env, piper_ids, piper_agents, all_robots_info):
                wrapper_self.real_env = real_env
                wrapper_self.piper_ids = piper_ids
                wrapper_self.piper_agents = piper_agents
                wrapper_self.all_robots_info = all_robots_info
                wrapper_self._unwrapped = type('obj', (object,), {
                    'agent': type('obj', (object,), {
                        'agents': piper_agents
                    })(),
                    'scene': real_env.unwrapped.scene,
                    'control_timestep': real_env.unwrapped.control_timestep,
                    'render_human': real_env.unwrapped.render_human
                })()

            @property
            def unwrapped(wrapper_self):
                return wrapper_self._unwrapped

            def step(wrapper_self, action):
                full_action_dict = {}

                # Parse action from solver (may be dict or array)
                if isinstance(action, dict):
                    for key, val in action.items():
                        full_action_dict[key] = val
                else:
                    # Single action for first piper
                    key = f"piper-{wrapper_self.piper_ids[0]}"
                    full_action_dict[key] = action

                # Fill in other robots with current qpos
                for name in wrapper_self.all_robots_info.keys():
                    if name not in full_action_dict:
                        robot, gripper_idx, gripper_states = wrapper_self.all_robots_info[name]
                        qpos = robot.get_qpos()[0, :-2].cpu().numpy()
                        gripper_val = controller.gripper_states.get(name, 1.0)
                        full_action_dict[name] = np.hstack([qpos, gripper_val])

                return wrapper_self.real_env.step(full_action_dict)

            def render_human(wrapper_self):
                return wrapper_self.real_env.render_human()

        return PiperEnvWrapper(self.env, piper_ids, piper_agents, all_robots_info)

    def _create_franka_wrapper(self, franka_id: int, all_robots_info: Dict):
        """Create environment wrapper for Franka solver in mixed config."""
        franka_agent = self.agents[franka_id]
        controller = self

        class FrankaEnvWrapper:
            def __init__(wrapper_self, real_env, franka_id, franka_agent, all_robots_info):
                wrapper_self.real_env = real_env
                wrapper_self.franka_id = franka_id
                wrapper_self.franka_agent = franka_agent
                wrapper_self.all_robots_info = all_robots_info
                wrapper_self._unwrapped = type('obj', (object,), {
                    'agent': franka_agent,
                    'scene': real_env.unwrapped.scene,
                    'control_timestep': real_env.unwrapped.control_timestep,
                    'render_human': real_env.unwrapped.render_human
                })()

            @property
            def unwrapped(wrapper_self):
                return wrapper_self._unwrapped

            def step(wrapper_self, action):
                full_action_dict = {}

                # Add Franka action
                full_action_dict[f"panda-{wrapper_self.franka_id}"] = action

                # Fill in other robots with current qpos
                for name in wrapper_self.all_robots_info.keys():
                    if name not in full_action_dict:
                        robot, gripper_idx, gripper_states = wrapper_self.all_robots_info[name]
                        qpos = robot.get_qpos()[0, :-2].cpu().numpy()
                        gripper_val = controller.gripper_states.get(name, 1.0)
                        full_action_dict[name] = np.hstack([qpos, gripper_val])

                return wrapper_self.real_env.step(full_action_dict)

            def render_human(wrapper_self):
                return wrapper_self.real_env.render_human()

        return FrankaEnvWrapper(self.env, franka_id, franka_agent, all_robots_info)

    # ---- State queries ----

    def get_robot_state(self, robot_id: int) -> Dict[str, Any]:
        """Get state for a specific robot by ID."""
        agent = self.agents[robot_id]
        tcp_pose = agent.tcp.pose
        pos = tcp_pose.p[0].cpu().numpy()
        quat = tcp_pose.q[0].cpu().numpy()

        # Determine gripper key
        robot_config = next((r for r in self.task_config.robots if r.robot_id == robot_id), None)
        if robot_config:
            if robot_config.robot_type == "franka":
                gripper_key = f"panda-{robot_id}"
            else:
                gripper_key = f"piper-{robot_id}"
            gripper = self.gripper_states.get(gripper_key, 1.0)
        else:
            gripper = 1.0

        euler = quat2euler(quat)  # roll, pitch, yaw
        # Normalize yaw to (-π/2, π/2] so the VLM sees the canonical value
        euler = (euler[0], euler[1], _normalize_yaw(euler[2]))

        return {
            "robot_id": robot_id,
            "position": pos.tolist(),
            "orientation": quat.tolist(),
            "euler_rpy": list(euler),
            "gripper": gripper,
        }

    def get_all_robot_states(self) -> Dict[int, Dict[str, Any]]:
        """Get states for all robots in the task."""
        states = {}
        for robot in self.task_config.robots:
            states[robot.robot_id] = self.get_robot_state(robot.robot_id)
        return states

    def get_object_state(self, attr_name: str) -> Optional[Dict[str, Any]]:
        """Get object position from env.unwrapped.{attr_name}."""
        try:
            obj = getattr(self.env.unwrapped, attr_name, None)
            if obj is None:
                return None

            obj_pose = obj.pose
            pos = obj_pose.p[0].cpu().numpy()
            quat = obj_pose.q[0].cpu().numpy()

            return {
                "name": attr_name,
                "position": pos.tolist(),
                "orientation": quat.tolist(),
            }
        except Exception as e:
            print(f"[警告] 无法获取对象 {attr_name} 状态: {e}")
            return None

    def get_all_object_states(self) -> Dict[str, Dict[str, Any]]:
        """Get states for all objects in the task."""
        states = {}
        for obj in self.task_config.objects:
            state = self.get_object_state(obj.attr_name)
            if state:
                states[obj.attr_name] = state
        return states

    def check_grasp_success(self, robot_id: int, object_attr_name: str) -> bool:
        """Check if a robot successfully grasped an object.

        Parameters
        ----------
        robot_id : int
            The robot ID to check
        object_attr_name : str
            The object attribute name (e.g., "ball", "cube", "cylinder")

        Returns
        -------
        bool
            True if the robot is grasping the object, False otherwise
        """
        try:
            agent = self.agents[robot_id]
            obj = getattr(self.env.unwrapped, object_attr_name, None)

            if obj is None:
                print(f"[警告] 对象 {object_attr_name} 不存在")
                return False

            is_grasped = agent.is_grasping(obj)
            if hasattr(is_grasped, 'item'):
                return bool(is_grasped.item())
            elif hasattr(is_grasped, '__getitem__'):
                return bool(is_grasped[0])
            return bool(is_grasped)
        except Exception as e:
            print(f"[警告] 检查抓取状态失败: {e}")
            # 备用方法：检查夹爪是否闭合且物体离机器人很近
            robot_state = self.get_robot_state(robot_id)
            obj_state = self.get_object_state(object_attr_name)
            if robot_state and obj_state:
                gripper_closed = robot_state['gripper'] < 0.3
                robot_pos = np.array(robot_state['position'])
                obj_pos = np.array(obj_state['position'])
                dist = np.linalg.norm(robot_pos - obj_pos)
                return gripper_closed and dist < 0.05
            return False

    # ---- Action execution ----

    def _get_robot_type(self, robot_id: int) -> str:
        """Get robot type for a given robot ID."""
        for robot in self.task_config.robots:
            if robot.robot_id == robot_id:
                return robot.robot_type
        raise ValueError(f"Unknown robot_id: {robot_id}")

    def _normalize_agent_id(self, agent_id: Union[int, List[int], None]) -> List[int]:
        """Normalize agent_id to a list of integers."""
        if agent_id is None:
            # Default to first robot
            return [self.task_config.robots[0].robot_id]
        elif isinstance(agent_id, int):
            return [agent_id]
        else:
            return list(agent_id)

    def execute_action(self, action: Dict[str, Any]) -> bool:
        """Execute action for specified robot(s).

        Parameters
        ----------
        action : dict
            Action dict with format:
            {
                "type": "MOVE",
                "params": {
                    "delta_x": 0.05,
                    "delta_y": 0.0,
                    "delta_z": 0.0,
                    "agent_id": 0  # int or list [0, 1]
                }
            }

        Returns
        -------
        bool
            Whether execution succeeded
        """
        action_type = action['type'].upper()
        params = action.get('params', {})
        agent_ids = self._normalize_agent_id(params.get('agent_id'))

        print(f"\n  执行动作: {action_type}")
        print(f"  参数: {params}")
        print(f"  目标机器人: {agent_ids}")

        try:
            # Capture before positions for MOVE actions
            if action_type == 'MOVE':
                # Store position before movement for primary agent
                primary_agent_id = agent_ids[0]
                before_state = self.get_robot_state(primary_agent_id)
                params['position_before'] = before_state['position']

                # Compute intended target position
                dx = params.get('delta_x', params.get('dx', 0.0))
                dy = params.get('delta_y', params.get('dy', 0.0))
                dz = params.get('delta_z', params.get('dz', 0.0))
                if not isinstance(dx, list) and not isinstance(dy, list) and not isinstance(dz, list):
                    params['target_position'] = [
                        before_state['position'][0] + dx,
                        before_state['position'][1] + dy,
                        before_state['position'][2] + dz,
                    ]

            # Determine if this is dual-franka or mixed
            is_dual_franka = ("piper" not in self.robot_groups)

            if is_dual_franka:
                success = self._execute_dual_franka_action(action_type, params, agent_ids)
            else:
                success = self._execute_mixed_action(action_type, params, agent_ids)

            # Capture after positions for MOVE actions
            if success and action_type == 'MOVE':
                primary_agent_id = agent_ids[0]
                after_state = self.get_robot_state(primary_agent_id)
                params['position_after'] = after_state['position']

                # Compute deviation from intended target
                target_pos = params.get('target_position')
                if target_pos:
                    deviation = np.linalg.norm(
                        np.array(after_state['position']) - np.array(target_pos)
                    )
                    params['target_deviation'] = round(float(deviation), 4)
                    if deviation > 0.02:
                        params['near_joint_limit'] = True

            return success

        except Exception as e:
            print(f"  [错误] 执行动作时出错: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _execute_dual_franka_action(self, action_type: str, params: Dict, agent_ids: List[int]) -> bool:
        """Execute action in dual-Franka configuration."""
        solver = self.solvers["franka"]

        # For dual franka, convert single values to lists if multiple agents
        def to_list(val, n):
            if isinstance(val, list):
                return val
            return [val] * n

        n_agents = len(agent_ids)
        result = None

        if action_type == 'MOVE':
            # Support both 'delta_x'/'dx', 'delta_y'/'dy', 'delta_z'/'dz'
            dx = to_list(params.get('delta_x', params.get('dx', 0.0)), n_agents)
            dy = to_list(params.get('delta_y', params.get('dy', 0.0)), n_agents)
            dz = to_list(params.get('delta_z', params.get('dz', 0.0)), n_agents)

            # Check if this is a zero-displacement move (should not happen, but handle gracefully)
            is_zero_move = all(abs(d) < 1e-6 for d in dx + dy + dz)
            if is_zero_move:
                print(f"  [警告] 检测到零位移MOVE命令，跳过执行")
                return True  # Treat as success to allow step progression

            result = solver.MOVE(delta_x=dx, delta_y=dy, delta_z=dz, agent_id=agent_ids)

        elif action_type == 'ROTATE':
            delta_yaw = to_list(params.get('delta_yaw', 0.0), n_agents)
            delta_pitch = to_list(params.get('delta_pitch', 0.0), n_agents)
            delta_roll = to_list(params.get('delta_roll', 0.0), n_agents)
            result = solver.ROTATE(delta_yaw=delta_yaw, delta_pitch=delta_pitch,
                                   delta_roll=delta_roll, agent_id=agent_ids)

        elif action_type == 'GRASP':
            target_width = to_list(params.get('target_width', -0.5), n_agents)
            result = solver.GRASP(target_width=target_width, agent_id=agent_ids)
            # Sync gripper states
            for i, aid in enumerate(agent_ids):
                self.gripper_states[f"panda-{aid}"] = solver.gripper_state[aid]

            # Wait for physics to stabilize after grasp
            import time
            time.sleep(0.1)

            # Execute several env steps to let physics settle
            for _ in range(5):
                action_dict = {}
                for robot_id in range(len(self.agents)):
                    agent = self.agents[robot_id]
                    qpos = agent.robot.get_qpos()[0, :-2].cpu().numpy()
                    if robot_id in self.robot_groups.get("franka", []):
                        key = f"panda-{robot_id}"
                    else:
                        key = f"piper-{robot_id}"
                    action_dict[key] = np.hstack([qpos, self.gripper_states.get(key, 1.0)])
                self.env.step(action_dict)

        elif action_type == 'RELEASE':
            result = solver.RELEASE(agent_id=agent_ids)
            for aid in agent_ids:
                self.gripper_states[f"panda-{aid}"] = 1.0

        elif action_type == 'LIFT':
            # Support both 'delta_z' and 'dz'
            dz = to_list(params.get('delta_z', params.get('dz', 0.1)), n_agents)
            result = solver.LIFT(delta_z=dz, agent_id=agent_ids)

        elif action_type == 'DESCEND':
            # Support both 'delta_z' and 'dz'
            dz = to_list(params.get('delta_z', params.get('dz', 0.1)), n_agents)
            result = solver.DESCEND(delta_z=dz, agent_id=agent_ids)

        elif action_type == 'PUSH':
            # Support both 'delta_x'/'dx', 'delta_y'/'dy'
            dx = to_list(params.get('delta_x', params.get('dx', 0.0)), n_agents)
            dy = to_list(params.get('delta_y', params.get('dy', 0.0)), n_agents)
            result = solver.PUSH(delta_x=dx, delta_y=dy, agent_id=agent_ids)

        else:
            print(f"  [错误] 未知动作类型: {action_type}")
            return False

        if result == -1:
            print(f"  [失败] Motion planning失败")
            return False

        print(f"  [成功] 动作执行完成")
        return True

    def _execute_mixed_action(self, action_type: str, params: Dict, agent_ids: List[int]) -> bool:
        """Execute action in mixed (Piper + Franka) configuration."""
        # Group agent_ids by robot type
        piper_ids = [aid for aid in agent_ids if self._get_robot_type(aid) == "piper"]
        franka_ids = [aid for aid in agent_ids if self._get_robot_type(aid) == "franka"]

        success = True

        # Helper to convert values to lists
        def to_list(val, n):
            if isinstance(val, list):
                return val
            return [val] * n

        # Execute for Piper robots
        if piper_ids and "piper" in self.solvers:
            solver = self.solvers["piper"]
            n = len(piper_ids)
            result = None

            # Map global agent_ids to solver-local indices
            piper_global_ids = self.robot_groups["piper"]
            local_ids = [piper_global_ids.index(aid) for aid in piper_ids]

            if action_type == 'MOVE':
                # Support both 'delta_x'/'dx', 'delta_y'/'dy', 'delta_z'/'dz'
                dx = to_list(params.get('delta_x', params.get('dx', 0.0)), n)
                dy = to_list(params.get('delta_y', params.get('dy', 0.0)), n)
                dz = to_list(params.get('delta_z', params.get('dz', 0.0)), n)
                result = solver.MOVE(delta_x=dx, delta_y=dy, delta_z=dz, agent_id=local_ids)

            elif action_type == 'ROTATE':
                delta_yaw = to_list(params.get('delta_yaw', 0.0), n)
                delta_pitch = to_list(params.get('delta_pitch', 0.0), n)
                delta_roll = to_list(params.get('delta_roll', 0.0), n)
                result = solver.ROTATE(delta_yaw=delta_yaw, delta_pitch=delta_pitch,
                                       delta_roll=delta_roll, agent_id=local_ids)

            elif action_type == 'GRASP':
                target_width = to_list(params.get('target_width', -0.8), n)
                result = solver.GRASP(target_width=target_width, agent_id=local_ids)
                for i, aid in enumerate(piper_ids):
                    idx = local_ids[i]
                    self.gripper_states[f"piper-{aid}"] = solver.gripper_state[idx]

                # Wait for physics to stabilize after grasp
                import time
                time.sleep(0.1)

                # Execute several env steps to let physics settle
                for _ in range(5):
                    action_dict = {}
                    for robot_id in range(len(self.agents)):
                        agent = self.agents[robot_id]
                        qpos = agent.robot.get_qpos()[0, :-2].cpu().numpy()
                        if robot_id in self.robot_groups.get("franka", []):
                            key = f"panda-{robot_id}"
                        else:
                            key = f"piper-{robot_id}"
                        action_dict[key] = np.hstack([qpos, self.gripper_states.get(key, 1.0)])
                    self.env.step(action_dict)

            elif action_type == 'RELEASE':
                result = solver.RELEASE(agent_id=local_ids)
                for aid in piper_ids:
                    self.gripper_states[f"piper-{aid}"] = 1.0

            elif action_type == 'LIFT':
                # Support both 'delta_z' and 'dz'
                dz = to_list(params.get('delta_z', params.get('dz', 0.1)), n)
                result = solver.LIFT(delta_z=dz, agent_id=local_ids)

            elif action_type == 'DESCEND':
                # Support both 'delta_z' and 'dz'
                dz = to_list(params.get('delta_z', params.get('dz', 0.1)), n)
                result = solver.DESCEND(delta_z=dz, agent_id=local_ids)

            elif action_type == 'PUSH':
                # Support both 'delta_x'/'dx', 'delta_y'/'dy'
                dx = to_list(params.get('delta_x', params.get('dx', 0.0)), n)
                dy = to_list(params.get('delta_y', params.get('dy', 0.0)), n)
                result = solver.PUSH(delta_x=dx, delta_y=dy, agent_id=local_ids)

            if result == -1:
                print(f"  [失败] Piper motion planning失败")
                success = False

        # Execute for Franka robots
        if franka_ids and "franka" in self.solvers:
            solver = self.solvers["franka"]
            # For mixed config, Franka solver is single-agent
            for aid in franka_ids:
                result = None

                if action_type == 'MOVE':
                    # Support both 'delta_x'/'dx', 'delta_y'/'dy', 'delta_z'/'dz'
                    dx = params.get('delta_x', params.get('dx', 0.0))
                    dy = params.get('delta_y', params.get('dy', 0.0))
                    dz = params.get('delta_z', params.get('dz', 0.0))
                    if isinstance(dx, list):
                        idx = franka_ids.index(aid)
                        dx, dy, dz = dx[idx], dy[idx], dz[idx]
                    result = solver.MOVE(delta_x=dx, delta_y=dy, delta_z=dz, agent_id=0)

                elif action_type == 'ROTATE':
                    delta_yaw = params.get('delta_yaw', 0.0)
                    delta_pitch = params.get('delta_pitch', 0.0)
                    delta_roll = params.get('delta_roll', 0.0)
                    if isinstance(delta_yaw, list):
                        idx = franka_ids.index(aid)
                        delta_yaw = delta_yaw[idx]
                        delta_pitch = delta_pitch[idx] if isinstance(delta_pitch, list) else delta_pitch
                        delta_roll = delta_roll[idx] if isinstance(delta_roll, list) else delta_roll
                    result = solver.ROTATE(delta_yaw=delta_yaw, delta_pitch=delta_pitch,
                                          delta_roll=delta_roll, agent_id=0)

                elif action_type == 'GRASP':
                    target_width = params.get('target_width', -0.5)
                    if isinstance(target_width, list):
                        target_width = target_width[franka_ids.index(aid)]
                    result = solver.GRASP(target_width=target_width, agent_id=0)
                    self.gripper_states[f"panda-{aid}"] = solver.gripper_state[0]

                    # Wait for physics to stabilize after grasp
                    import time
                    time.sleep(0.1)

                    # Execute several env steps to let physics settle
                    for _ in range(5):
                        action_dict = {}
                        for robot_id in range(len(self.agents)):
                            agent = self.agents[robot_id]
                            qpos = agent.robot.get_qpos()[0, :-2].cpu().numpy()
                            if robot_id in self.robot_groups.get("franka", []):
                                key = f"panda-{robot_id}"
                            else:
                                key = f"piper-{robot_id}"
                            action_dict[key] = np.hstack([qpos, self.gripper_states.get(key, 1.0)])
                        self.env.step(action_dict)

                elif action_type == 'RELEASE':
                    result = solver.RELEASE(agent_id=0)
                    self.gripper_states[f"panda-{aid}"] = 1.0

                elif action_type == 'LIFT':
                    # Support both 'delta_z' and 'dz'
                    dz = params.get('delta_z', params.get('dz', 0.1))
                    if isinstance(dz, list):
                        dz = dz[franka_ids.index(aid)]
                    result = solver.LIFT(delta_z=dz, agent_id=0)

                elif action_type == 'DESCEND':
                    # Support both 'delta_z' and 'dz'
                    dz = params.get('delta_z', params.get('dz', 0.1))
                    if isinstance(dz, list):
                        dz = dz[franka_ids.index(aid)]
                    result = solver.DESCEND(delta_z=dz, agent_id=0)

                elif action_type == 'PUSH':
                    # Support both 'delta_x'/'dx', 'delta_y'/'dy'
                    dx = params.get('delta_x', params.get('dx', 0.0))
                    dy = params.get('delta_y', params.get('dy', 0.0))
                    if isinstance(dx, list):
                        idx = franka_ids.index(aid)
                        dx, dy = dx[idx], dy[idx]
                    result = solver.PUSH(delta_x=dx, delta_y=dy, agent_id=0)

                if result == -1:
                    print(f"  [失败] Franka motion planning失败")
                    success = False

        if success:
            print(f"  [成功] 动作执行完成")
        return success

    # ---- State description for prompts ----

    def get_state_description(self) -> str:
        """Get a text description of all robot and object states."""
        lines = []

        # Robot states
        lines.append("## 机器人状态")
        for robot in self.task_config.robots:
            state = self.get_robot_state(robot.robot_id)
            pos = state['position']
            euler = state['euler_rpy']
            gripper = state['gripper']
            gripper_str = "打开" if gripper > 0.5 else "闭合"

            lines.append(f"\n【{robot.name}】 (agent_id={robot.robot_id})")
            lines.append(f"  角色: {robot.role}")
            lines.append(f"  位置: x={pos[0]:.4f}, y={pos[1]:.4f}, z={pos[2]:.4f}")
            lines.append(f"  夹爪: {gripper:.2f} ({gripper_str})")

        # Object states
        lines.append("\n## 物体状态")
        for obj in self.task_config.objects:
            state = self.get_object_state(obj.attr_name)
            if state:
                pos = state['position']
                lines.append(f"\n【{obj.name}】")
                lines.append(f"  {obj.description}")
                lines.append(f"  位置: x={pos[0]:.4f}, y={pos[1]:.4f}, z={pos[2]:.4f}")
            else:
                lines.append(f"\n【{obj.name}】 - 无法获取状态")

        return "\n".join(lines)

