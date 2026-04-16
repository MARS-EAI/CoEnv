# -*- coding: utf-8 -*-
"""
VLM Multi-Arm Workflow for Robot Manipulation Tasks

Supports 5 multi-arm tasks:
- dual_franka_grasp_ball
- dual_franka_pass_cylinder
- dual_franka_stack_cubes
- clean_box (2 Piper + 1 Franka)
- place_chicken_in_pot (2 Piper + 1 Franka)
"""

import os
import re
import time
import gymnasium as gym
import numpy as np
import json
import argparse
from dataclasses import dataclass, field
from openai import OpenAI
from typing import List, Dict, Any, Optional

# Import tasks module to trigger environment registration
import tasks

# Import tool modules
from tools import (
    CameraController,
    get_scene_image,
    encode_image_base64,
    save_debug_image,
)
from tools.task_configs import TaskConfig, TASK_CONFIGS, get_task_config, list_available_tasks
from tools.robot_tools import MultiArmRobotController


# =============================================================================
# JSON Encoder for Numpy Types
# =============================================================================

class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder to handle numpy types"""
    def default(self, obj):
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


# =============================================================================
# Context State Management (Simplified)
# =============================================================================

@dataclass
class ContextState:
    """精简的上下文状态 - 只追踪对决策有用的信息"""

    # 模型的执行计划 (from Planning Phase)
    execution_plan: List[Dict[str, Any]] = field(default_factory=list)
    current_step_index: int = 0  # 当前执行到第几步

    # Planning phase 的关键观察 (传递到 Execution)
    key_observations: str = ""  # 规划阶段的关键发现
    checkpoint_notes: Dict[str, str] = field(default_factory=dict)  # 关键节点的观察要点

    # 行为模式检测（用于发现卡住/重复）
    recent_action_types: List[str] = field(default_factory=list)  # 最近5个动作类型
    recent_move_deltas: List[float] = field(default_factory=list)  # 最近5次移动的总delta

    # Planning phase state
    planning_complete: bool = False

    def get_current_step(self) -> Optional[Dict]:
        """获取当前执行步骤"""
        if 0 <= self.current_step_index < len(self.execution_plan):
            return self.execution_plan[self.current_step_index]
        return None

    def advance_step(self):
        """推进到下一步"""
        if self.current_step_index < len(self.execution_plan):
            self.execution_plan[self.current_step_index]['status'] = 'done'
            self.current_step_index += 1
            if self.current_step_index < len(self.execution_plan):
                self.execution_plan[self.current_step_index]['status'] = 'current'

    def record_action(self, action: Dict):
        """记录动作，自动维护滑动窗口"""
        action_type = action.get('type', '').upper()
        self.recent_action_types.append(action_type)
        if len(self.recent_action_types) > 5:
            self.recent_action_types.pop(0)

        if action_type == 'MOVE':
            params = action.get('params', {})
            delta = sum(abs(params.get(f'delta_{ax}', 0)) for ax in ['x', 'y', 'z'])
            self.recent_move_deltas.append(delta)
            if len(self.recent_move_deltas) > 5:
                self.recent_move_deltas.pop(0)

    def detect_stuck_pattern(self) -> Optional[str]:
        """检测是否陷入重复模式，返回警告信息"""
        if len(self.recent_action_types) < 3:
            return None

        # 连续3+次相机动作（执行阶段不应该过多观察）
        camera_streak = sum(1 for t in self.recent_action_types[-3:] if t.startswith('CAMERA'))
        if camera_streak >= 3:
            return "⚠️ Multiple camera adjustments - current view should be sufficient, proceed with robot action"

        # 连续3+次小幅移动 (delta < 0.02)
        if len(self.recent_move_deltas) >= 3:
            small_moves = sum(1 for d in self.recent_move_deltas[-3:] if d < 0.02)
            if small_moves >= 3:
                return "⚠️ Multiple small adjustments - if close enough, execute GRASP"

        return None


# =============================================================================
# VLMMultiArmWorkflow - Multi-Arm Tasks
# =============================================================================

class VLMMultiArmWorkflow:
    """VLM-guided multi-arm robot control workflow.

    Supports:
    - Dual Franka tasks (2 robots)
    - Three-arm tasks (2 Piper + 1 Franka)
    """

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str = "gpt-5",
        task_config: TaskConfig = None,
        max_iterations: int = 30,
        max_cycles: int = 20,
        debug: bool = True,
        step_by_step: bool = True,
        visualize: bool = False,
        enable_drift_correction: bool = False,
        output_dir: str = "debug_images",
    ):
        """Initialize VLM multi-arm workflow.

        Parameters
        ----------
        api_key : str
            OpenAI API key
        base_url : str
            API endpoint URL
        model : str
            Model name
        task_config : TaskConfig
            Task configuration (required)
        max_iterations : int
            Maximum iteration count per cycle
        max_cycles : int
            Maximum number of cycles for cycling tasks
        debug : bool
            Enable debug mode
        step_by_step : bool
            Enable step-by-step debugging
        visualize : bool
            Enable real-time visualization window
        enable_drift_correction : bool
            Enable automatic position drift correction
        output_dir : str
            Output directory for debug images and logs
        """
        if task_config is None:
            raise ValueError("task_config is required")

        self.task_config = task_config
        self.model = model
        self.max_iterations = max_iterations
        self.max_cycles = max_cycles
        self.debug = debug
        self.step_by_step = step_by_step
        self.visualize = visualize
        self.enable_drift_correction = enable_drift_correction
        self.output_dir = output_dir

        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        # Initialize OpenAI client
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        print(f"[VLM] Initialized: {model} @ {base_url}")

        # Create environment
        print("\n" + "="*60)
        print(f"Initializing Multi-Arm Environment")
        print(f"Task: {task_config.task_name}")
        if visualize:
            print("Visualization: ENABLED (real-time window)")
        else:
            print("Visualization: DISABLED (image array only)")
        print("="*60)

        self.env = gym.make(
            task_config.env_id,
            num_envs=1,
            obs_mode="state",
            control_mode="pd_joint_pos",
            render_mode="human" if visualize else "rgb_array",
            config=task_config.config_path,
        )

        obs, info = self.env.reset(seed=0)
        print("Environment created successfully!")

        # Initialize visualization window if enabled
        if visualize:
            try:
                self.env.render_human()
                print("Visualization window opened!")
            except AttributeError:
                print("Warning: render_human() not available, trying render()")
                try:
                    self.env.render()
                except:
                    print("Warning: Could not initialize visualization")

        # Initialize Multi-Arm Robot Controller
        self.robot = MultiArmRobotController(self.env, task_config, visualize=visualize)

        # Realtime command history for reproduction
        self.realtime_commands = []

        # Initialize Camera Controller
        # Compute camera center from object positions
        camera_center = self._compute_camera_center()

        self.camera = CameraController(
            env=self.env,
            width=1920,
            height=1080,
            fov=1.0,
            initial_radius=1.6,
            debug=False,
        )
        print("CameraController initialized")

        # Camera state
        self.camera_view = {
            "yaw": 0.0,
            "pitch": 0.6,
            "center": camera_center,
        }

        # Pending image from camera action (for one-time zoom)
        self.pending_image = None

        # Action history
        self.action_history = []

        # Context state (simplified)
        self.context = ContextState()

        # Observed views record (for detecting repeated angles)
        self.observed_views = []

        # Conversation history - only keep last N turns to limit context size
        self.conversation_history = []
        self.max_history_turns = 3  # 只保留最近3轮对话

        # Statistics
        self.camera_action_count = 0
        self.robot_action_count = 0

        # Position monitoring - track expected positions for drift detection
        self.expected_positions = {}  # {robot_id: [x, y, z]}
        self.expected_orientations = {}  # {robot_id: [roll, pitch, yaw]}
        self.position_drift_threshold = 0.02  # 2cm threshold for drift correction
        self.orientation_drift_threshold = 0.1  # 0.1 rad (~5.7 degrees) threshold
        self.drift_correction_count = 0

        # Initialize expected positions and orientations with current states
        for robot in self.task_config.robots:
            state = self.robot.get_robot_state(robot.robot_id)
            self.expected_positions[robot.robot_id] = state['position'].copy()
            self.expected_orientations[robot.robot_id] = state['euler_rpy'].copy()

        if self.enable_drift_correction:
            print(f"Position monitoring: ENABLED (pos threshold: {self.position_drift_threshold}m, ori threshold: {self.orientation_drift_threshold} rad)")
        else:
            print(f"Position monitoring: DISABLED (drift correction turned off)")

        # Idle robot stabilization for clean_box task (multi-arm with idle robots drifting)
        self.enable_idle_stabilization = (task_config.task_name == "clean_box")
        self.last_robot_positions = {}  # {robot_id: [x, y, z]}
        self.last_robot_orientations = {}  # {robot_id: [roll, pitch, yaw]}
        self.stabilization_count = 0
        if self.enable_idle_stabilization:
            for robot in self.task_config.robots:
                state = self.robot.get_robot_state(robot.robot_id)
                self.last_robot_positions[robot.robot_id] = state['position'].copy()
                self.last_robot_orientations[robot.robot_id] = state['euler_rpy'].copy()
            print(f"Idle robot stabilization: ENABLED for clean_box ({len(self.last_robot_positions)} robots)")

        # Store initial qpos for reset_robots (cycling tasks)
        self._initial_qpos = {}
        for rc in self.task_config.robots:
            rid = rc.robot_id
            agent = self.env.unwrapped.agent.agents[rid]
            self._initial_qpos[rid] = agent.robot.get_qpos()[0].cpu().numpy().copy()

        # Cycle phase tracking: each cycle has "stack" then "reset" phases
        self._cycle_phase = "stack"

        print()

    def _compute_camera_center(self) -> List[float]:
        """Compute camera center from object positions."""
        center = [0.3, 0.3, 0.1]
        positions = []
        for obj_cfg in self.task_config.objects:
            state = self.robot.get_object_state(obj_cfg.attr_name)
            if state:
                positions.append(state['position'])
        if positions:
            center = np.mean(positions, axis=0).tolist()
            center[2] = 0.1
        return center

    def _reset_robots(self):
        """Reset all robot arms to their initial joint positions via PD control."""
        agents = self.env.unwrapped.agent.agents
        key_map = {}
        for rc in self.task_config.robots:
            prefix = "panda" if rc.robot_type == "franka" else "piper"
            key_map[rc.robot_id] = f"{prefix}-{rc.robot_id}"

        for _ in range(100):
            action_dict = {}
            for rc in self.task_config.robots:
                rid = rc.robot_id
                joint_qpos = self._initial_qpos[rid][:-2]  # 7 joints
                action_dict[key_map[rid]] = np.hstack([joint_qpos, 1.0])
            self.env.step(action_dict)

        # Sync gripper states
        for rc in self.task_config.robots:
            self.robot.gripper_states[key_map[rc.robot_id]] = 1.0
        for solver in self.robot.solvers.values():
            if hasattr(solver, 'gripper_state'):
                for rid in self._initial_qpos:
                    if rid < len(solver.gripper_state):
                        solver.gripper_state[rid] = 1.0

        # Update expected positions/orientations
        for rc in self.task_config.robots:
            state = self.robot.get_robot_state(rc.robot_id)
            self.expected_positions[rc.robot_id] = state['position'].copy()
            self.expected_orientations[rc.robot_id] = state['euler_rpy'].copy()

        print("[reset_robots] All robots reset to initial joint positions.")

    def _get_current_success_criteria(self) -> str:
        """Return success criteria relevant to the current cycle phase."""
        if not self.task_config.cycling:
            return self.task_config.success_criteria
        if self._cycle_phase == "stack":
            return "Both cubes are stacked at the table center, one on top of the other."
        else:
            return "Both cubes are separated (not touching) and placed on the table surface."

    def _get_display_task_name(self) -> str:
        """Return a display task name for the current phase.

        Hides 'reset' from the task name during the stack phase to avoid
        biasing the VLM toward planning reset-related steps.
        """
        if not self.task_config.cycling:
            return self.task_config.task_name
        if self._cycle_phase == "stack":
            return "dual_franka_stack_cubes"
        else:
            return "dual_franka_reset_cubes"

    def _get_current_task_description(self) -> str:
        """Return task description for the current cycle phase.

        For cycling tasks, returns a focused description for just the current phase
        (stack or reset) so the VLM plans a simpler, more focused execution.
        """
        if not self.task_config.cycling:
            return self.task_config.task_description

        if self._cycle_phase == "stack":
            return (
                "Two Franka robots need to move both cubes to the table center and "
                "stack one on top of the other. After stacking is complete, robot arms "
                "will be automatically returned to their initial positions — do NOT "
                "plan arm parking or return moves."
            )
        else:  # reset
            return (
                "Unstack the cubes and place each cube at a different position on the "
                "table. The two cubes should be separated (not touching) and stay within "
                "the reachable workspace. After the reset is complete, robot arms will be "
                "automatically returned to their initial positions — do NOT plan arm "
                "parking or return moves."
            )

    def _check_position_drift(self) -> Dict[int, Dict[str, Any]]:
        """Check if any robot has drifted from its expected position or orientation.

        Returns
        -------
        Dict[int, Dict[str, Any]]
            Dictionary mapping robot_id to drift info:
            {robot_id: {'pos_drift': [dx, dy, dz], 'pos_magnitude': float,
                        'ori_drift': [dr, dp, dy], 'ori_magnitude': float,
                        'needs_correction': bool}}
        """
        drift_info = {}

        for robot_id, expected_pos in self.expected_positions.items():
            current_state = self.robot.get_robot_state(robot_id)
            current_pos = current_state['position']
            current_ori = current_state['euler_rpy']
            expected_ori = self.expected_orientations[robot_id]

            # Calculate position drift
            pos_drift = np.array(current_pos) - np.array(expected_pos)
            pos_magnitude = np.linalg.norm(pos_drift)

            # Calculate orientation drift
            ori_drift = np.array(current_ori) - np.array(expected_ori)
            ori_magnitude = np.linalg.norm(ori_drift)

            drift_info[robot_id] = {
                'expected_pos': expected_pos,
                'current_pos': current_pos,
                'pos_drift': pos_drift.tolist(),
                'pos_magnitude': pos_magnitude,
                'expected_ori': expected_ori,
                'current_ori': current_ori,
                'ori_drift': ori_drift.tolist(),
                'ori_magnitude': ori_magnitude,
                'needs_correction': (pos_magnitude > self.position_drift_threshold or
                                   ori_magnitude > self.orientation_drift_threshold)
            }

        return drift_info

    def _correct_position_drift(self, drift_info: Dict[int, Dict[str, Any]]) -> bool:
        """Automatically correct position and orientation drift for robots that have drifted.

        Parameters
        ----------
        drift_info : Dict[int, Dict[str, Any]]
            Drift information from _check_position_drift()

        Returns
        -------
        bool
            True if any corrections were made
        """
        corrections_made = False

        for robot_id, info in drift_info.items():
            if info['needs_correction']:
                robot_name = next((r.name for r in self.task_config.robots if r.robot_id == robot_id), f"Robot {robot_id}")
                pos_drift = info['pos_drift']
                pos_magnitude = info['pos_magnitude']
                ori_drift = info['ori_drift']
                ori_magnitude = info['ori_magnitude']

                needs_pos_correction = pos_magnitude > self.position_drift_threshold
                needs_ori_correction = ori_magnitude > self.orientation_drift_threshold

                if needs_pos_correction or needs_ori_correction:
                    print(f"\n⚠️  Drift detected for {robot_name}:")

                    if needs_pos_correction:
                        print(f"    Position:")
                        print(f"      Expected: ({info['expected_pos'][0]:.3f}, {info['expected_pos'][1]:.3f}, {info['expected_pos'][2]:.3f})")
                        print(f"      Current:  ({info['current_pos'][0]:.3f}, {info['current_pos'][1]:.3f}, {info['current_pos'][2]:.3f})")
                        print(f"      Drift: ({pos_drift[0]:.3f}, {pos_drift[1]:.3f}, {pos_drift[2]:.3f}), magnitude: {pos_magnitude:.3f}m")

                    if needs_ori_correction:
                        print(f"    Orientation:")
                        print(f"      Expected: roll={info['expected_ori'][0]:.3f}, pitch={info['expected_ori'][1]:.3f}, yaw={info['expected_ori'][2]:.3f}")
                        print(f"      Current:  roll={info['current_ori'][0]:.3f}, pitch={info['current_ori'][1]:.3f}, yaw={info['current_ori'][2]:.3f}")
                        print(f"      Drift: ({ori_drift[0]:.3f}, {ori_drift[1]:.3f}, {ori_drift[2]:.3f}), magnitude: {ori_magnitude:.3f} rad")

                    print(f"    → Auto-correcting...")

                    # Correct position if needed
                    if needs_pos_correction:
                        correction_action = {
                            'type': 'MOVE',
                            'params': {
                                'delta_x': -pos_drift[0],
                                'delta_y': -pos_drift[1],
                                'delta_z': -pos_drift[2],
                                'agent_id': robot_id
                            }
                        }
                        success = self.robot.execute_action(correction_action)
                        if success:
                            print(f"    ✓ Position corrected")
                            corrections_made = True
                        else:
                            print(f"    ✗ Failed to correct position")

                    # Correct orientation if needed
                    if needs_ori_correction:
                        correction_action = {
                            'type': 'ROTATE',
                            'params': {
                                'delta_roll': -ori_drift[0],
                                'delta_pitch': -ori_drift[1],
                                'delta_yaw': -ori_drift[2],
                                'agent_id': robot_id
                            }
                        }
                        success = self.robot.execute_action(correction_action)
                        if success:
                            print(f"    ✓ Orientation corrected")
                            corrections_made = True
                        else:
                            print(f"    ✗ Failed to correct orientation")

                    if corrections_made:
                        self.drift_correction_count += 1
                        # Update expected position and orientation to current (after correction)
                        corrected_state = self.robot.get_robot_state(robot_id)
                        self.expected_positions[robot_id] = corrected_state['position'].copy()
                        self.expected_orientations[robot_id] = corrected_state['euler_rpy'].copy()

        return corrections_made

    def _update_expected_position(self, robot_id: int, action: Dict[str, Any]):
        """Update expected position and orientation after a MOVE or ROTATE action.

        Parameters
        ----------
        robot_id : int
            Robot ID
        action : Dict[str, Any]
            The action that was executed
        """
        action_type = action.get('type', '').upper()
        if action_type in ['MOVE', 'ROTATE']:
            # Read actual position and orientation after action
            current_state = self.robot.get_robot_state(robot_id)
            self.expected_positions[robot_id] = current_state['position'].copy()
            self.expected_orientations[robot_id] = current_state['euler_rpy'].copy()

    def _stabilize_idle_robots(self, active_robot_ids):
        """Send corrective MOVE actions to idle robots to prevent them from drifting/falling.

        Only active for clean_box task. For robots not involved in the current action,
        compute the drift from their last known good position and send a corrective MOVE.

        Parameters
        ----------
        active_robot_ids : set or list
            Robot IDs that are about to execute an action (these will be skipped)
        """
        if not self.enable_idle_stabilization:
            return

        active_set = set(active_robot_ids)
        all_robot_ids = set(self.last_robot_positions.keys())
        idle_robot_ids = all_robot_ids - active_set

        if not idle_robot_ids:
            return

        for robot_id in idle_robot_ids:
            current_state = self.robot.get_robot_state(robot_id)
            current_pos = np.array(current_state['position'])
            stored_pos = np.array(self.last_robot_positions[robot_id])

            pos_drift = current_pos - stored_pos
            pos_magnitude = np.linalg.norm(pos_drift)

            # Always correct if there is any meaningful drift (> 1mm)
            if pos_magnitude > 0.001:
                robot_name = next(
                    (r.name for r in self.task_config.robots if r.robot_id == robot_id),
                    f"Robot {robot_id}"
                )
                print(f"    → Stabilizing idle {robot_name}: drift={pos_magnitude:.4f}m")

                correction_action = {
                    'type': 'MOVE',
                    'params': {
                        'delta_x': -float(pos_drift[0]),
                        'delta_y': -float(pos_drift[1]),
                        'delta_z': -float(pos_drift[2]),
                        'agent_id': robot_id,
                    }
                }
                success = self.robot.execute_action(correction_action)
                if success:
                    self.stabilization_count += 1
                    # Do NOT update stored target position after idle correction.
                    # Keep the original target so we always correct back to the lifted height.

            # Also check orientation drift
            current_ori = np.array(current_state['euler_rpy'])
            stored_ori = np.array(self.last_robot_orientations[robot_id])
            ori_drift = current_ori - stored_ori
            ori_magnitude = np.linalg.norm(ori_drift)

            if ori_magnitude > 0.01:  # ~0.57 degrees
                correction_action = {
                    'type': 'ROTATE',
                    'params': {
                        'delta_roll': -float(ori_drift[0]),
                        'delta_pitch': -float(ori_drift[1]),
                        'delta_yaw': -float(ori_drift[2]),
                        'agent_id': robot_id,
                    }
                }
                self.robot.execute_action(correction_action)
                corrected_state = self.robot.get_robot_state(robot_id)
                self.last_robot_orientations[robot_id] = corrected_state['euler_rpy'].copy()

    def _get_distances(self) -> Dict[str, float]:
        """计算所有机器人到物体的距离（实时计算，不缓存）"""
        distances = {}
        for robot in self.task_config.robots:
            state = self.robot.get_robot_state(robot.robot_id)
            robot_pos = np.array(state['position'])
            for obj in self.task_config.objects:
                obj_state = self.robot.get_object_state(obj.attr_name)
                if obj_state:
                    obj_pos = np.array(obj_state['position'])
                    dist = np.linalg.norm(robot_pos - obj_pos)
                    distances[f"robot{robot.robot_id}_to_{obj.attr_name}"] = dist
        return distances

    def _format_distances(self) -> str:
        """格式化距离信息"""
        distances = self._get_distances()
        if not distances:
            return "(No distance data)"

        lines = []
        for key, dist in sorted(distances.items()):
            parts = key.split("_to_")
            if len(parts) == 2:
                robot_part = parts[0].replace("robot", "Robot ")
                obj_part = parts[1].replace("_", " ").title()
                status = "🎯" if dist < 0.05 else ("📍" if dist < 0.10 else "")
                lines.append(f"  {robot_part} → {obj_part}: {dist:.3f}m {status}")
        return "\n".join(lines)

    def _format_execution_plan(self) -> str:
        """格式化执行计划（来自 Planning Phase）"""
        if not self.context.execution_plan:
            return "(No plan - this should not happen in execution phase)"

        lines = []
        for i, step in enumerate(self.context.execution_plan):
            status = step.get('status', 'pending')
            icon = {"done": "✓", "current": "→", "pending": "○"}.get(status, "?")
            lines.append(f"  {icon} {i+1}. {step.get('action', '?')}")
        return "\n".join(lines)

    def _build_state_section(self) -> str:
        """构建状态信息（公共方法，避免重复）"""
        robot_states = self.robot.get_all_robot_states()
        object_states = self.robot.get_all_object_states()

        # Robot section
        robot_section = ""
        for robot in self.task_config.robots:
            state = robot_states.get(robot.robot_id, {})
            pos = state.get('position', [0, 0, 0])
            euler_rpy = state.get('euler_rpy', [0, 0, 0])
            gripper = state.get('gripper', 1.0)
            gripper_str = "open" if gripper > 0.5 else "closed"
            robot_section += f"\n{robot.name} (id={robot.robot_id}, {robot.role}): pos=({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}), roll={euler_rpy[0]:.2f}, pitch={euler_rpy[1]:.2f}, yaw={euler_rpy[2]:.2f}, gripper={gripper_str}"

        # Object section
        object_section = ""
        for obj in self.task_config.objects:
            state = object_states.get(obj.attr_name)
            if state:
                pos = state['position']
                size_str = ""
                if obj.size_x > 0 or obj.size_y > 0 or obj.size_z > 0:
                    size_str = f", size: {obj.size_x:.3f}m(X) × {obj.size_y:.3f}m(Y) × {obj.size_z:.3f}m(Z)"
                object_section += f"\n{obj.name}: pos=({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}){size_str}\n    {obj.description}"

        return f"""Robots:{robot_section}

Objects:{object_section}

Camera: yaw={self.camera_view['yaw']:.2f}, pitch={self.camera_view['pitch']:.2f}"""

    def _get_context_hints(self) -> str:
        """获取上下文提示（合并了重复检测和grasp反馈）"""
        hints = []

        # 1. 检测重复模式
        stuck_warning = self.context.detect_stuck_pattern()
        if stuck_warning:
            hints.append(stuck_warning)

        # 2. 检查最近的 GRASP 结果
        for action in reversed(self.action_history[-3:]):
            if action.get('type', '').upper() == 'GRASP':
                grasp_results = action.get('grasp_results', {})
                for robot_id, result in grasp_results.items():
                    if not result.get('success', True):
                        robot_name = next((r.name for r in self.task_config.robots if r.robot_id == robot_id), f"Robot {robot_id}")
                        hints.append(f"⚠️ {robot_name} grasp failed (distance: {result['distance']:.3f}m) - adjust position/orientation and retry")
                break  # 只看最近一次

        return "\n".join(hints) if hints else ""

    def build_planning_prompt(self) -> str:
        """构建 Planning Phase 的 prompt - 高层策略规划，不给具体坐标"""
        state_section = self._build_state_section()

        # Operational hints section
        hints_section = ""
        if self.task_config.operational_hints:
            hints_list = "\n".join([f"- {hint}" for hint in self.task_config.operational_hints])
            hints_section = f"\n\n# Operational Considerations\n{hints_list}"

        return f"""You are a robotics expert planning a manipulation task. Analyze the scene and create a HIGH-LEVEL strategy.

# Task
{self._get_display_task_name()}: {self._get_current_task_description()}
Success criteria: {self._get_current_success_criteria()}{hints_section}

# Current State
{state_section}

# Visual Observation Strategy (IMPORTANT)
You MUST actively observe the scene from multiple angles before declaring planning complete:
- Request at least 2 different camera angles to understand object orientations and spatial layout
- Use top-down view (pitch=1.2+) to understand XY layout and object orientations
- Use side views (yaw=0, ±1.57, ±3.14) to understand object heights and gripper clearances
- Cross-reference visual observations with the provided numerical state data (positions, sizes)
- If any visual observation contradicts numerical data, note the discrepancy and trust the visual

# CRITICAL - Per-Object Scene Analysis (MUST do this first)
Before planning any grasp, analyze EACH object INDEPENDENTLY:

1. **For EACH object, determine its orientation and graspable dimensions:**
   - What is the object's shape? (box, cylinder, brush, etc.)
   - What is the object's ACTUAL visible orientation in the image?
   - Which direction is the long axis? (along X or Y?) Combine the SIZE DATA and visual observation to determine this!
     - If size X > size Y → long axis is along X
     - If size Y > size X → long axis is along Y
     - **DO NOT rely solely on visual appearance** — camera angles can be misleading! The numerical size data is the ground truth.
  
   - What are the exact dimensions?
   - Where are the robots positioned relative to this object?
   - At the planned grasp point, what is the effective graspable width?

2. **For EACH grasp, determine the closing direction INDEPENDENTLY:**
   ⚠️ Different objects almost always need DIFFERENT yaw values!
   - Analyze the object's local geometry at the grasp point
   - Which dimension at that point is small enough for the gripper? (~0.06-0.08m max)
   - Set yaw so fingers close along that graspable dimension
   - ⚠️ DO NOT copy yaw from one object to another without independent analysis!
   - ⚠️ DO NOT choose yaw that makes fingers close along the long axis!

# Gripper & Grasp Reference

**Orientation — ROTATE uses DELTA values, not absolute targets!**
ROTATE(delta_pitch, delta_yaw) changes orientation RELATIVE to the current state. Always check the current pitch/yaw from state data and calculate the required delta.

Reference pitch values (approximate):
- pitch ≈ 0 → Gripper pointing VERTICALLY DOWNWARD (top-down grasp)
- pitch ≈ ±1.57 → Gripper HORIZONTAL (horizontal-gripper grasp). Note: this describes the gripper ORIENTATION, not the approach direction.

⚠️ **Initial orientations & joint limits (CRITICAL):**
- Large delta_pitch values risk hitting joint limits. Keep delta_pitch within ±π/4 per step as a safe range. For larger changes, use multiple small steps.
- You do NOT always need to reach an exact "canonical" pitch (0 or ±1.57). Intermediate pitch values are valid and often preferable — plan the minimal rotation needed from the current orientation to achieve the desired approach angle.

**Yaw (finger closing direction) — reference for pitch≈0 only:**
- yaw = 0 → Fingers close along Y-axis
- yaw = ±1.57 → Fingers close along X-axis
- ⚠️ The above table is ONLY valid when pitch≈0 (top-down). When pitch≠0, yaw also controls which direction the gripper FACES, not just which axis fingers close along.

**Yaw → gripper FACING direction (when pitch≠0, i.e. side/angled approach):**
- yaw = 0 → Gripper faces toward +X (right)
- yaw = π (3.14) → Gripper faces toward -X (left)
- yaw = +π/2 (1.57) → Gripper faces toward +Y (forward / away from robot base)
- yaw = -π/2 (-1.57) → Gripper faces toward -Y (backward / toward robot base)
- Example: An arm at x=+0.41 (right side) needs to face LEFT toward the ball at x≈0 → target yaw=π → from initial yaw=1.57, delta_yaw=+π/2.
- Example: An arm at x=-0.41 (left side) needs to face RIGHT toward the ball at x≈0 → target yaw=0 → from initial yaw=1.57, delta_yaw=-π/2.

**Yaw for multi-arm tasks:**
- When two arms approach an object from OPPOSITE sides, they need OPPOSITE delta_yaw (e.g., +π/2 and -π/2) so they face each other. This applies regardless of pitch value.
- Specifically: the arm on the +X side (right) should use delta_yaw=+π/2 to face -X (toward the object), and the arm on the -X side (left) should use delta_yaw=-π/2 to face +X (toward the object).
- For single-arm or same-side grasps, choose the nearest yaw equivalent to minimize |delta_yaw|.

**Gripper specs:**
- Franka: max opening ~0.08m, finger length ~0.05m
- Piper: max opening ~0.06m, finger length ~0.04m
- The reported position is the FINGERTIP, NOT the palm. Fingers extend UPWARD from fingertip.
- For horizontal-gripper grasps, keep z > 0.05m to avoid table collision

⚠️ **IMPORTANT: Gripper orientation ≠ approach direction.**
Gripper orientation (pitch) determines HOW the fingers close around the object. Approach direction (MOVE trajectory) is a SEPARATE decision — choose the safest path to reach the grasp position (typically from above for objects on a table).

**Grasp strategy by object shape:**
- Upright cylinder/bottle (tall, standing vertically):
  - If diameter fits gripper opening → horizontal-gripper grasp (pitch≈±1.57) is PREFERRED — rotate gripper to horizontal orientation so fingers close around the cylinder body. This provides stable hold and easy inter-arm transfer. Two arms can grip at different heights on the cylinder.
  - If the cylinder is short/squat (height ≤ finger length) → TOP-DOWN (pitch≈0) may work
- Flat/lying object:
  - If object height ≤ finger length (Franka ≤0.05m, Piper ≤0.04m) → TOP-DOWN (pitch≈0) is PREFERRED — simpler approach, fewer collision risks, and fingers can fully surround the object
  - If object height > finger length → horizontal-gripper grasp (pitch≈±1.57), fingers close around the object body
  - ⚠️ Default to TOP-DOWN unless there is a specific reason horizontal-gripper grasp is needed (e.g., object too tall for fingers, or object shape prevents top-down approach)
- Cube/box → TOP-DOWN (pitch≈0) preferred, especially for large objects or multi-robot tasks
- Object too large for one gripper → cooperative multi-arm approach from opposite sides. Rotate yaw so arms face each other; only apply small delta_pitch adjustments from the current orientation. Do NOT force pitch to an extreme value.
- Multi-robot coordination: position grippers at opposite ends/edges, not center

**For successful grasp, object must be BETWEEN the two fingers:**
- **Top-down (pitch≈0)**: Fingertip xy ≈ object center xy. Fingertip z must descend to object CENTER height or slightly below — fingers extend upward and surround the object.
- **Horizontal gripper (pitch≈±1.57)**: Fingertip must go PAST object center by ~0.02-0.03m along the gripper facing direction so the object sits between the fingers, not at the tip.
- **Angled approach (pitch between 0 and ±1.57)**: Arms approach at a diagonal; adjust position so the object sits between fingers at the contact point.

**⚠️ Low-profile objects (height < finger length, e.g., < 0.04–0.05m):**
- For top-down grasps on very flat objects, target fingertip z ≈ 0.01m (NOT object center height!)
- Fingers extend upward ~0.04m (Piper) / ~0.05m (Franka) from the fingertip, so z=0.01 covers the full object height
- This maximizes the gripping surface area and makes the grasp much more stable
- Example: box height=0.036m, Piper finger=0.04m → fingertip at z=0.01 means fingers span z=0.01–0.05, fully surrounding the 0.036m box

**⚠️ Edge-grasp positioning (multi-robot holding):**
- When grasping near object edges/ends, do NOT grasp at the absolute extremes
- Leave a safety margin of ~10% of the object length inward from each end
- Example: box length=0.6m along Y → grasp at y ≈ ±0.25 (not ±0.30), leaving ~0.05m from each edge
- This prevents slipping off the edge and ensures a stable grip

# Common Mistakes
- ❌ Same yaw for all objects — analyze each object's geometry independently
- ❌ GRASP without verification — always verify position (<0.02m), orientation (<0.1 rad), and visual alignment BEFORE closing gripper. Verify BEFORE, not after. Orientation drifts during MOVE.
- ❌ Pick up tools AFTER lifting workpiece — pick up tools FIRST while workspace is clear
- ❌ Horizontal-gripper grasp for flat objects that fit in fingers — use top-down instead
- ❌ Large ROTATE deltas (|delta_pitch| > π/2) — risk joint limits; use multiple small steps

# Multi-Arm Collision Avoidance (CRITICAL for multi-robot tasks)

Before finalizing the plan, you MUST perform an explicit collision risk analysis:

1. **Vertical clearance**: For every step where multiple arms are active:
   - List the z-position of ALL arms at that moment
   - Ensure ≥ 0.05m vertical gap between any two arms' operating zones
   - If an arm needs to be at height Z_final during later steps, move it there BEFORE other arms start operations that could cross its path — NO intermediate heights!

2. **Lateral clearance**: For every step where one arm moves in XY while others are stationary:
   - Compute the XY swept path of the moving arm (including gripper width)
   - Compute the XY positions of all stationary arms (including their gripper/arm extent)
   - Ensure ≥ 0.08m center-to-center clearance, or ≥ 0.03m edge-to-edge clearance
   - If sweep range overlaps with a stationary arm's extent → REDUCE sweep range or REPOSITION grasp points

3. **Temporal sequencing for collision safety**:
   - Complete all upward movements (lifts) BEFORE starting any lateral sweeps
   - Move tool-holding arms to final operating height BEFORE lifting the workpiece
   - During lateral sweeps, stop well short of stationary arms (budget ≥ 0.08m from each)

# Your Job

1. **Analyze the Scene** (per-object, fill the orientation table!)
   - Object shapes, orientations, spatial relationships
   - Check each object's dimensions against gripper opening — can it fit?
   - What grasp strategy fits EACH object? (they may differ!)

2. **Create HIGH-LEVEL Plan**
   - Give strategic steps with approximate target coordinates
   - The execution phase will verify and adjust based on real-time visual observation
   - For each GRASP step, specify a recommended camera angle for pre-grasp verification

# Output Format

<thinking>
Your analysis:
- What you see in the image (object shapes, positions, orientations)

**Per-Object Orientation Analysis (MANDATORY — fill one row per object):**

| Object | Shape | Long Axis | Grasp Point Location | Graspable Dim at Grasp Point | Chosen Yaw | Reason |
|--------|-------|-----------|---------------------|------------------------------|------------|--------|
| (object 1) | ... | X or Y | ... | which dim & size | value | why |
| (object 2) | ... | X or Y | ... | which dim & size | value | why |

For each object, explain:
- Why this yaw was chosen for THIS specific object (must differ if orientations differ!)
- What dimension the fingers will close along at the grasp point
- If two objects get the same yaw, explicitly justify why (don't just copy)

- Grasp strategy for each object (top-down vs side, and why)
- Pre-grasp verification strategy (which camera angle to check from)
- Potential collision risks and mitigations
</thinking>

<next_action>
Either:

1. Request a different view (RECOMMENDED — use multiple views before finalizing):
   {{"type": "CAMERA_ORBIT", "params": {{"yaw": X.XX, "pitch": X.XX}}, "reason": "why this angle helps"}}
   ⚠️ You should request at least 2 views (e.g., top-down + side) before declaring planning complete.
   A single viewing angle is rarely sufficient — objects may look different from other perspectives.

2. Or declare planning complete (only after sufficient visual observation):
   PLANNING_COMPLETE

   <key_observations>
   Critical findings for execution:
   - Object position and orientation
   - Chosen grasp strategy (top-down vs side, gripper orientation)
   - Key constraints (table clearance, collision avoidance)
   </key_observations>

   <checkpoints>
   Steps requiring visual verification (EACH checkpoint MUST verify ALL three):
   - CP1: what to verify
     □ Position: xyz within 0.02m of target?
     □ Orientation: pitch/yaw within 0.1 rad of planned values? (MOVE can cause drift!)
     □ Visual: camera confirms object between fingers?
   - CP2: what to verify
     □ Position / □ Orientation / □ Visual
   (Repeat for every pre-grasp checkpoint. NEVER skip orientation check — it drifts!)
   </checkpoints>

   <execution_plan>
   Numbered steps with APPROXIMATE target coordinates as reference.
   The execution phase will use these as guidance but will verify and adjust based on visual feedback.

   Format (COMBINE actions when safe):
   1. [Robot X] MOVE to (x, y, z) + ROTATE pitch=X, yaw=X - reason (combine MOVE+ROTATE when possible)
   2. [Robot X] GRASP - CHECKPOINT: verify alignment visually before closing (only mark CHECKPOINT when truly needed)
      Recommended view: yaw=X.XX, pitch=X.XX (reason: e.g., "side view to see fingers closing along X-axis")
   3. [Robot X] MOVE to (x, y, z) + MOVE to (x2, y2, z2) - reason (combine multiple MOVEs when no verification needed)
   ... (as many steps as needed)

   **EFFICIENCY TIP:** Combine MOVE+ROTATE, multiple MOVEs, and GRASP→Lift→Move sequences when safe. Only separate at CHECKPOINTS where visual verification is truly necessary.

   CHECKPOINT verification angles:
   For each GRASP checkpoint, specify a camera angle to verify alignment BEFORE grasping.
   Principle: look DOWN the finger-closing axis to see if the object is centered between fingers.
   - Fingers close along Y (yaw=0) → side view (yaw=±1.57)
   - Fingers close along X (yaw=±1.57) → front view (yaw=0) or top-down (pitch=1.2+)
   - Horizontal-gripper grasp (pitch=±1.57) → top-down (pitch=1.2+)

   MULTI-ROBOT COORDINATION:
   MERGE into ONE step when robots do the same action simultaneously:
   - "[Piper-0, Piper-1] GRASP" / "[Piper-0, Piper-1] RELEASE" / coordinated LIFT
   SEPARATE when: different action types, different objects, or need to verify one before the other.
   ⚠️ DO NOT include "HOLD position" steps — robots stay stationary automatically.

   ⚠️ PRE-GRASP CHECK vs. GRASP EXECUTION — they are DIFFERENT steps:
   - Pre-grasp verification (CAMERA_ORBIT + position/orientation check) can be done SEPARATELY per robot
   - But the actual GRASP action should be MERGED when multiple robots grasp the same object or need synchronized timing
   - Example for two Pipers grasping a box:
     WRONG: step N: [Piper-0] GRASP → step N+1: [Piper-1] GRASP (sequential, causes asymmetric forces!)
     RIGHT: step N-2: verify Piper-0 alignment → step N-1: verify Piper-1 alignment → step N: [Piper-0, Piper-1] GRASP (synchronized!)
   - This prevents asymmetric forces on the object and ensures stable multi-point grasps

   STEP EFFICIENCY:
   - SEPARATE at CHECKPOINTS (visual verification before GRASP, handover)
   - COMBINE when no verification needed (GRASP→Lift→Move→RELEASE, ROTATE→MOVE)
   - Tip: ROTATE to target orientation BEFORE moving, to avoid extra adjustment steps
   - Coordinates are APPROXIMATE — execution will verify and adjust visually

   COLLISION-SAFE LIFT & SWEEP RULES:
   - When an arm picks up a tool and later operates above a lifted workpiece:
     → Lift the tool arm to its FINAL operating height IMMEDIATELY after grasping (NOT an intermediate height)
     → Only THEN let other arms lift the workpiece — this guarantees vertical clearance throughout
   - When an arm sweeps laterally while other arms are stationary:
     → Compute sweep endpoints: |y_sweep_end - y_stationary| must be ≥ 0.08m (center-to-center)
     → Edge-to-edge: subtract half-widths of both grippers; remainder must be ≥ 0.03m
     → If insufficient clearance, SHRINK sweep range rather than risk collision
   - For EACH step, annotate the z-heights and y-positions of ALL active arms to prove no overlap
   </execution_plan>
</next_action>
"""

    def run_planning_phase(self) -> bool:
        """运行 Planning Phase - 让模型自主决定何时完成"""
        print("\n" + "="*60)
        print("PLANNING PHASE - Analyze and Plan Before Execution")
        print("="*60)

        max_planning_rounds = 6  # 上限，但模型可以提前结束
        round_num = 0

        # Planning phase conversation history: list of (user_message, assistant_response)
        # This ensures the model can see its own previous responses and the images it requested
        planning_conversation_history = []

        while round_num < max_planning_rounds:
            round_num += 1
            print(f"\n--- Planning Round {round_num} (max {max_planning_rounds}) ---")

            # Get current view image
            image = self.get_current_view_image()
            phase_tag = f"_{getattr(self, '_cycle_phase', 'stack')}" if getattr(self, '_cycle_phase', None) else ""
            save_debug_image(image, f"{self.output_dir}/planning_c{getattr(self, '_cycle_count', 0) + 1}{phase_tag}_round{round_num}.png")
            print(f"Camera: yaw={self.camera_view['yaw']:.2f}, pitch={self.camera_view['pitch']:.2f}")

            # Build planning prompt (system prompt stays consistent across rounds)
            planning_prompt = self.build_planning_prompt()
            image_base64 = encode_image_base64(image, max_size=1024)

            # Debug: check prompt length
            print(f"  Planning prompt length: {len(planning_prompt)} chars (~{len(planning_prompt)//4} tokens)")
            print(f"  Image base64 length: {len(image_base64)} chars")

            # Save prompt for debugging
            if self.debug:
                with open(f"{self.output_dir}/planning_c{getattr(self, '_cycle_count', 0) + 1}{phase_tag}_prompt_round{round_num}.txt", "w") as f:
                    f.write(planning_prompt)

            # Build user message for this round (includes camera angle info for context)
            if round_num == 1:
                user_text = "Analyze the scene. Take your time to think through the task carefully."
            else:
                user_text = (
                    f"Here is the view you requested (yaw={self.camera_view['yaw']:.2f}, "
                    f"pitch={self.camera_view['pitch']:.2f}). "
                    f"Continue your analysis with this new perspective. "
                    f"This is planning round {round_num}/{max_planning_rounds}."
                )

            current_user_message = [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}}
            ]

            # Build messages with full conversation history
            messages = [{"role": "system", "content": planning_prompt}]

            # Add previous planning rounds as conversation history
            for prev_user_msg, prev_assistant_msg in planning_conversation_history:
                messages.append({"role": "user", "content": prev_user_msg})
                messages.append({"role": "assistant", "content": prev_assistant_msg})

            # Add current round's user message
            messages.append({"role": "user", "content": current_user_message})

            print(f"  Conversation history: {len(planning_conversation_history)} previous rounds")

            # Call VLM
            try:
                print(f"  Calling VLM API... (model={self.model}, image_size={len(image_base64)//1024}KB)")
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_completion_tokens=16384,
                    temperature=0.3,
                )

                # Debug response structure
                print(f"  Response received: {len(response.choices)} choices")
                if response.choices:
                    choice = response.choices[0]
                    print(f"  Finish reason: {choice.finish_reason}")
                    content = choice.message.content
                    print(f"  Content length: {len(content) if content else 0} chars")

                    # Debug: check if content is in a different field
                    if not content:
                        print(f"  [DEBUG] Message object: {choice.message}")
                        print(f"  [DEBUG] Full response: {response}")
                else:
                    content = ""
                    print(f"  [ERROR] No choices in response!")

                print(f"\n[Planning Response]\n{content}\n")

                # Save response
                if self.debug:
                    with open(f"{self.output_dir}/planning_c{getattr(self, '_cycle_count', 0) + 1}{phase_tag}_response_round{round_num}.txt", "w") as f:
                        f.write(content if content else "(empty response)")

                # Check for empty content
                if not content or content.strip() == "":
                    print(f"[ERROR] VLM returned empty content in planning round {round_num}")
                    print(f"  This might indicate an API issue or model problem")
                    print(f"  Retrying in 2 seconds...")
                    time.sleep(2)
                    continue

                # Save this round to conversation history for subsequent rounds
                planning_conversation_history.append((current_user_message, content))

                # Limit history to last 4 rounds to avoid token overflow
                if len(planning_conversation_history) > 4:
                    planning_conversation_history.pop(0)

                # Check if planning is complete
                if "PLANNING_COMPLETE" in content:
                    # Extract key observations
                    if "<key_observations>" in content:
                        key_obs = content.split("<key_observations>")[1].split("</key_observations>")[0].strip()
                        self.context.key_observations = key_obs
                        print(f"\n[Key Observations Saved]\n{key_obs[:500]}...")

                    # Extract checkpoints
                    if "<checkpoints>" in content:
                        checkpoints_text = content.split("<checkpoints>")[1].split("</checkpoints>")[0].strip()
                        self._parse_checkpoints(checkpoints_text)
                        print(f"\n[Checkpoints] {len(self.context.checkpoint_notes)} checkpoints identified")

                    # Extract execution plan
                    if "<execution_plan>" in content:
                        plan_text = content.split("<execution_plan>")[1].split("</execution_plan>")[0].strip()
                        self._parse_execution_plan(plan_text)

                    self.context.planning_complete = True
                    print("\n✓ Planning Phase Complete!")
                    print(f"  Total rounds: {round_num}")
                    print(f"  Plan steps: {len(self.context.execution_plan)}")
                    return True

                # Extract next camera view request
                if "<next_action>" in content:
                    action_text = content.split("<next_action>")[1].split("</next_action>")[0].strip()
                    if "CAMERA_ORBIT" in action_text:
                        try:
                            # Extract JSON - handle nested braces properly
                            # Find the outermost JSON object
                            start = action_text.find('{')
                            if start != -1:
                                # Count braces to find matching closing brace
                                brace_count = 0
                                end = start
                                for i in range(start, len(action_text)):
                                    if action_text[i] == '{':
                                        brace_count += 1
                                    elif action_text[i] == '}':
                                        brace_count -= 1
                                        if brace_count == 0:
                                            end = i + 1
                                            break

                                if end > start:
                                    json_str = action_text[start:end]
                                    camera_action = json.loads(json_str)
                                    if camera_action.get('type') == 'CAMERA_ORBIT':
                                        params = camera_action.get('params', {})
                                        self.camera_view['yaw'] = params.get('yaw', self.camera_view['yaw'])
                                        self.camera_view['pitch'] = params.get('pitch', self.camera_view['pitch'])
                                        reason = camera_action.get('reason', 'no reason given')
                                        print(f"  → Changing view: yaw={self.camera_view['yaw']:.2f}, pitch={self.camera_view['pitch']:.2f}")
                                        print(f"    Reason: {reason}")
                        except Exception as e:
                            print(f"  [Warning] Failed to parse camera action: {e}")
                            import traceback
                            traceback.print_exc()

                self._wait_for_user(f"[Planning Round {round_num}] Press Enter to continue...")

            except Exception as e:
                print(f"[Error] Planning round {round_num} failed: {e}")
                print(f"  API endpoint: {self.client.base_url}")
                print(f"  Model: {self.model}")
                import traceback
                traceback.print_exc()
                print(f"  Retrying in 2 seconds...")
                time.sleep(2)

        # If we reach max rounds without completing
        print(f"\n[Warning] Reached max planning rounds ({max_planning_rounds})")
        if not self.context.execution_plan:
            print("  No plan was generated. Creating basic plan from last response...")
        self.context.planning_complete = True
        return True

    def _parse_checkpoints(self, checkpoints_text: str):
        """解析 checkpoints 文本（支持多行格式）

        格式示例:
        - CP1: Franka pre-grasp on lid knob
          □ Position: fingertip xy within 0.02 m of pot center
          □ Orientation: pitch≈0.0, yaw≈3.14
          □ Visual: knob centered between fingers
        """
        self.context.checkpoint_notes = {}
        current_cp = None
        current_lines = []

        for line in checkpoints_text.strip().split('\n'):
            stripped = line.strip().lstrip('- ')
            if not stripped:
                continue
            # Detect CP header: starts with "CP" followed by a digit
            cp_match = re.match(r'^(CP\d+)\s*:', stripped)
            if cp_match:
                # Save previous checkpoint
                if current_cp is not None:
                    self.context.checkpoint_notes[current_cp] = '\n'.join(current_lines)
                current_cp = cp_match.group(1)
                current_lines = [stripped]
            elif current_cp is not None:
                # Sub-line belonging to current checkpoint
                current_lines.append(stripped)

        # Save last checkpoint
        if current_cp is not None:
            self.context.checkpoint_notes[current_cp] = '\n'.join(current_lines)

    def _parse_execution_plan(self, plan_text: str):
        """解析执行计划文本为结构化 plan

        支持多行步骤格式，例如：
        3. [Franka-0] MOVE to insert for grasp...
           [Franka-0] GRASP (close around diameter).
           - CHECKPOINT CP2...
           Recommended view: yaw=1.57, pitch=0.6
        """
        lines = plan_text.strip().split('\n')
        self.context.execution_plan = []

        i = 0
        while i < len(lines):
            line = lines[i].strip()

            # Skip empty lines or non-step lines
            if not line or not line[0].isdigit():
                i += 1
                continue

            # Extract step content after number
            parts = line.split('.', 1)
            if len(parts) == 2:
                step_content = parts[1].strip()

                # Accumulate continuation lines (non-numbered, non-empty)
                i += 1
                while i < len(lines):
                    cont_line = lines[i].strip()
                    # Stop at next numbered step or empty line separating steps
                    if not cont_line:
                        i += 1
                        break
                    if cont_line[0].isdigit() and '.' in cont_line.split(' ')[0]:
                        break  # Next step starts here, don't advance i
                    step_content += '\n' + cont_line
                    i += 1

                has_checkpoint = 'checkpoint' in step_content.lower()

                # Extract recommended view from accumulated step content
                recommended_view = None
                for content_line in step_content.split('\n'):
                    if 'recommended view:' in content_line.lower():
                        yaw_match = re.search(r'yaw\s*=\s*([-+]?\d*\.?\d+)', content_line, re.IGNORECASE)
                        pitch_match = re.search(r'pitch\s*=\s*([-+]?\d*\.?\d+)', content_line, re.IGNORECASE)
                        if yaw_match and pitch_match:
                            recommended_view = {
                                'yaw': float(yaw_match.group(1)),
                                'pitch': float(pitch_match.group(1))
                            }
                        break

                self.context.execution_plan.append({
                    'action': step_content,
                    'status': 'pending',
                    'has_checkpoint': has_checkpoint,
                    'recommended_view': recommended_view
                })
                continue  # i already advanced

            i += 1

        if self.context.execution_plan:
            self.context.execution_plan[0]['status'] = 'current'
            self.context.current_step_index = 0
            print(f"\n[Execution Plan] {len(self.context.execution_plan)} steps parsed")
            for i, step in enumerate(self.context.execution_plan, 1):
                checkpoint_marker = " 📍" if step.get('has_checkpoint') else ""
                view_marker = ""
                if step.get('recommended_view'):
                    view = step['recommended_view']
                    view_marker = f" 📷(yaw={view['yaw']:.2f}, pitch={view['pitch']:.2f})"
                print(f"  {i}. {step['action'][:80]}...{checkpoint_marker}{view_marker}")

    def build_system_prompt(self) -> str:
        """Build system prompt for Execution Phase - observation-driven execution."""
        state_section = self._build_state_section()

        # Get current step info
        current_step = self.context.get_current_step()
        current_step_str = current_step['action'] if current_step else "(All steps completed)"
        step_num = self.context.current_step_index + 1
        total_steps = len(self.context.execution_plan)

        # Check if current step has checkpoint and recommended view
        is_checkpoint = current_step.get('has_checkpoint', False) if current_step else False
        recommended_view = current_step.get('recommended_view') if current_step else None
        checkpoint_guidance = ""
        if is_checkpoint:
            checkpoint_guidance = "\n⚠️ CHECKPOINT - Verify alignment before GRASP:\n"
            # Extract checkpoint name (e.g., "CP1") from current step action text
            cp_match = re.search(r'CHECKPOINT\s+(CP\d+)', current_step_str, re.IGNORECASE) if current_step_str else None
            if cp_match and cp_match.group(1) in self.context.checkpoint_notes:
                cp_name = cp_match.group(1)
                checkpoint_guidance += f"📋 {self.context.checkpoint_notes[cp_name]}\n"
            if recommended_view:
                checkpoint_guidance += f"- IMPORTANT: Planning phase recommended view: yaw={recommended_view['yaw']:.2f}, pitch={recommended_view['pitch']:.2f}\n"
                checkpoint_guidance += f"- Current view: yaw={self.camera_view['yaw']:.2f}, pitch={self.camera_view['pitch']:.2f}\n"
                # Check if current view matches recommended view
                yaw_diff = abs(self.camera_view['yaw'] - recommended_view['yaw'])
                pitch_diff = abs(self.camera_view['pitch'] - recommended_view['pitch'])
                if yaw_diff > 0.3 or pitch_diff > 0.3:
                    checkpoint_guidance += "- ⚠️ Current view differs from recommended - consider using CAMERA_ORBIT to switch\n"
                else:
                    checkpoint_guidance += "- ✓ Current view matches recommended angle\n"
            else:
                checkpoint_guidance += "- Use CAMERA_ORBIT if you need a different view angle\n"
            checkpoint_guidance += "- Check gripper is properly aligned with object\n"

        # Get context hints (warnings, grasp feedback)
        context_hints = self._get_context_hints()

        # Key observations from planning phase
        planning_context = ""
        if self.context.key_observations:
            planning_context = f"""
# Strategy from Planning
{self.context.key_observations}
⚠️ NOTE: Any delta_yaw / delta_pitch values above were computed from the INITIAL state at planning time. They may be STALE — the robot may have already been rotated in earlier iterations. Always recompute deltas from the CURRENT state data above, not from these planning notes.
"""

        # Operational hints section
        hints_section = ""
        if self.task_config.operational_hints:
            hints_list = "\n".join([f"- {hint}" for hint in self.task_config.operational_hints])
            hints_section = f"\n\n# Operational Considerations\n{hints_list}"

        system_prompt = f"""You are executing a manipulation task. Your job is to OBSERVE the scene and CALCULATE the exact movements needed.

# Task
{self._get_display_task_name()}: {self._get_current_task_description()}{hints_section}

# Current State
{state_section}

Distances:
{self._format_distances()}
{planning_context}
# Execution Plan (Step {step_num}/{total_steps})
{self._format_execution_plan()}

📍 Current Goal: {current_step_str}
{checkpoint_guidance}
{f"{context_hints}" if context_hints else ""}

# Actions

Camera (use PROACTIVELY to verify alignment — visual checks are cheap, failed grasps are expensive):
- CAMERA_ORBIT(yaw, pitch): yaw: 0=front, ±1.57=sides. pitch: 0.3=low, 0.6=mid, 1.4=top
  Use this FREQUENTLY: before GRASP, after large MOVE, when approaching objects, and whenever uncertain

Robot (always include agent_id):
- MOVE(delta_x, delta_y, delta_z, agent_id): Move end-effector by delta
- ROTATE(delta_yaw, agent_id, delta_pitch=0, delta_roll=0): Rotate gripper
- GRASP(target_width, agent_id): Close gripper. target_width: -0.6 (Franka), -0.8 (Piper)
- RELEASE(agent_id): Open gripper

IMPORTANT: agent_id can be a single robot (e.g., 0) OR multiple robots (e.g., [0, 1]) for synchronized actions.
- Use single ID when only one robot needs to move: agent_id: 0
- Use list of IDs for coordinated multi-robot actions: agent_id: [0, 1]
- Example: Two Pipers lifting together → MOVE(delta_x=0, delta_y=0, delta_z=0.1, agent_id=[0, 1])

# Coordinate System
X: +right/-left | Y: +away/-toward camera | Z: +up/-down | Table surface: z≈0

# Gripper Geometry

The reported position is the FINGERTIP (tip of fingers), NOT the palm. Fingers extend UPWARD from fingertip.
- Franka: finger length ~0.05m, max opening ~0.08m
- Piper: finger length ~0.04m, max opening ~0.06m
- ROTATE uses **delta** values from current orientation, NOT absolute targets.
  ⚠️ **CRITICAL**: Before ANY ROTATE, you MUST read the current pitch/yaw from the **numerical state data** in "# Current State" above. Do NOT estimate orientation from the camera image — visual interpretation of yaw/pitch is unreliable and frequently wrong. Compute: delta = target - current (from state data).
  ⚠️ **Do NOT re-apply rotations**: If state data shows the robot is ALREADY at the target orientation (error < 0.1 rad), do NOT rotate again. This is a common mistake — the robot may LOOK wrong from certain camera angles but actually be correct per the numbers.
- Large delta_pitch (|delta| > π/2) risks hitting joint limits. Complete rotation in one step when delta < π/2. Intermediate pitch values are valid — you don't need to reach exactly 0 or ±1.57.
- ⚠️ **Yaw → gripper FACING direction (when pitch≠0):**
  - yaw = 0 → faces +X (right); yaw = π → faces -X (left); yaw = +π/2 → faces +Y (forward); yaw = -π/2 → faces -Y (backward)
  - Arm on +X side needs to face -X (toward object) → target yaw=π → delta_yaw=+π/2 from initial yaw=1.57
  - Arm on -X side needs to face +X (toward object) → target yaw=0 → delta_yaw=-π/2 from initial yaw=1.57
- ⚠️ **Yaw for multi-arm tasks:**
  - When two arms approach from OPPOSITE sides, use OPPOSITE delta_yaw: the +X arm uses delta_yaw=+π/2, the -X arm uses delta_yaw=-π/2.
  - For single-arm or same-side grasps, choose the nearest yaw equivalent to minimize |delta_yaw|.

# Robot Workspace Limits

- **Piper (6-DOF)** has a LIMITED workspace (~0.3m reach). It CANNOT reach all positions on the table.
  - If a MOVE target exceeds the reachable workspace, the robot will stop at the closest reachable point.
  - Action history will show a ⚠️ PARTIAL warning with the actual deviation from the target.
  - When you see such a warning: do NOT retry the same unreachable target. Instead, adjust your plan — use a closer intermediate position, or accept the reachable position.
- **Franka (7-DOF)** has a larger workspace and more flexibility.

**For successful grasp, object must be BETWEEN the two fingers:**
- **Top-down (pitch≈0)**: Fingertip xy ≈ object center xy; fingertip z must descend to object CENTER height or slightly below (fingers extend upward and surround the object).
- **Horizontal gripper (pitch≈±1.57)**: Fingertip must go PAST object center by ~0.02-0.03m along the gripper facing direction so the object sits between fingers, not at the tip. Keep z > 0.05m to avoid table collision. Note: gripper orientation ≠ approach direction — choose the safest approach trajectory separately.

# Pre-GRASP Verification

Before GRASP, verify numerically AND visually:
1. **Position**: Compare current vs target. If error > 0.02m in any axis → MOVE to correct first.
2. **Orientation**: Compare pitch/yaw vs target. Orientation can DRIFT during MOVE! If error > 0.1 rad → ROTATE first.
3. **Visual**: Use CAMERA_ORBIT to confirm object is between fingers (choose angle perpendicular to closing direction). Only proceed after BOTH numerical AND visual checks pass.

# Output Format

<observation>
Describe what you see:
- Where are the target object and gripper? What is their spatial relationship?
- Cross-check: does the image match numerical state data?
- Any collision risks? Can you clearly judge alignment from this angle?
</observation>

<reasoning>
1. Goal of current step
2. **Read orientation from state data**: Quote the EXACT current yaw and pitch numbers from "# Current State" above. Compare with target. If already within 0.1 rad → do NOT rotate.
3. Position: current vs target → required delta_x, delta_y, delta_z
4. Orientation: if drift > 0.1 rad (per state data, NOT visual), compute delta = target - current → ROTATE
5. If about to GRASP: position error < 0.02m? orientation error < 0.1 rad? visually verified? If any check fails → fix first
6. Decision and action
</reasoning>

<action>
Single action:
{{"type": "ACTION_TYPE", "params": {{...}}, "step_done": false}}

OR multiple sequential actions (to complete a sequence in one round):
[
  {{"type": "ACTION_TYPE_1", "params": {{...}}, "step_done": false}},
  {{"type": "ACTION_TYPE_2", "params": {{...}}, "step_done": false}},
  {{"type": "ACTION_TYPE_3", "params": {{...}}, "step_done": true}}
]

Examples:
- Single robot: {{"type": "MOVE", "params": {{"delta_x": 0.05, "delta_y": 0, "delta_z": 0, "agent_id": 0}}, "step_done": false}}
- Multiple robots (synchronized): {{"type": "MOVE", "params": {{"delta_x": 0, "delta_y": 0, "delta_z": 0.1, "agent_id": [0, 1]}}, "step_done": false}}
- Combined actions (efficient): [{{"type": "MOVE", "params": {{"delta_x": 0.05, "delta_y": 0, "delta_z": 0, "agent_id": 0}}, "step_done": false}}, {{"type": "MOVE", "params": {{"delta_x": 0, "delta_y": 0.03, "delta_z": 0.1, "agent_id": 0}}, "step_done": false}}, {{"type": "ROTATE", "params": {{"delta_yaw": 0, "delta_pitch": -0.5, "agent_id": 0}}, "step_done": false}}]
</action>

# Multiple Actions in One Output

You can output an array [...] of sequential actions to execute multiple steps efficiently.
- Set "step_done": true on the action(s) that complete plan step(s).

**Combine** when actions are sequential and don't need visual verification between them:
- ROTATE → MOVE, GRASP → MOVE (lift), GRASP → MOVE → RELEASE (pick-transport-place)

**Do NOT combine** when:
- You need to visually verify alignment before GRASP at a CHECKPOINT (marked in plan)
- CAMERA_ORBIT must be the LAST action (you need to see the new view in the next iteration)
  - OK: [MOVE, MOVE, CAMERA_ORBIT] | WRONG: [MOVE, CAMERA_ORBIT, GRASP]

# Visual Observation (use CAMERA_ORBIT proactively — checks are cheap, failed grasps are expensive)

**Recommended checks (use CAMERA_ORBIT when uncertain):**
- Before GRASP at CHECKPOINTS — verify object is between gripper fingers (only when plan marks this as a checkpoint)
- After very large MOVE (delta > 0.15m) — verify arrival position if uncertain
- Before RELEASE during handover — verify receiving gripper is secure
- When approaching table (z < 0.05m) — verify clearance if uncertain

**EFFICIENCY TIP:** For routine movements (delta < 0.15m), you can often combine multiple MOVE operations without intermediate camera checks. Trust the numerical state data unless you're genuinely uncertain.

**Choosing the right camera angle:**

| Situation | Recommended view |
|-----------|------------------|
| Before GRASP (yaw=0, fingers close along Y) | Side view (yaw=±1.57) to see object between fingers |
| Before GRASP (yaw=±1.57, fingers close along X) | Top-down (pitch=1.2+) to see object between fingers |
| After MOVE / Before handover | View showing gripper relative to target |
| Near table (z<0.08m) | Low-angle side view (pitch=0.3) |

General rule for GRASP verification: look DOWN the axis along which the fingers close — this lets you see if the object is centered between the fingers.

**Key principle:** Coordinates being "close" does NOT guarantee correct alignment. You must SEE the object between the fingers. When in doubt, check visually first.

# Other Guidelines

1. **OBSERVE first, then CALCULATE** - Cross-check visual observation with numerical state data.
   - For **position** (x, y, z): visual observation and state data should agree. Use CAMERA_ORBIT if uncertain.
   - For **orientation** (yaw, pitch): **ALWAYS trust the numerical state data**. Camera perspective makes yaw/pitch visually ambiguous and misleading. NEVER override state data numbers based on how the gripper "looks" in the image.

2. **Plan coordinates are approximate** - Use them to guide movement, but verify visually before critical actions.

3. **Position tolerance** - If within 0.02m of target, switch to visual verification mode instead of micro-adjusting.

4. **step_done flag** - Set "step_done": true when your action completes the current plan step.
   Example: {{"type": "GRASP", "params": {{"target_width": -0.6, "agent_id": 0}}, "step_done": true}}

5. **NO ZERO-DISPLACEMENT MOVES** - Don't generate MOVE with all deltas=0. Robots stay stationary automatically. Skip "HOLD" steps.
"""

        return system_prompt

    def _format_observed_views(self) -> str:
        """Format observed views list."""
        if not self.observed_views:
            return "(No views observed yet)"

        views_str = ""
        for v in self.observed_views[-5:]:  # 只显示最近5个
            views_str += f"\n  - yaw={v['yaw']:.2f}, pitch={v['pitch']:.2f} (iter {v['iteration']})"
        return views_str

    def _wait_for_user(self, message: str = "Press Enter to continue..."):
        """Wait for user input."""
        if self.step_by_step:
            print(f"\n{'─'*60}")
            print(f"  {message}")
            print(f"{'─'*60}")
            input()

    def _extract_json_from_text(self, text: str) -> str:
        """Extract complete JSON object or array from text."""
        text = text.strip()

        start_obj = text.find('{')
        start_arr = text.find('[')

        if start_obj == -1 and start_arr == -1:
            return None

        if start_arr != -1 and (start_obj == -1 or start_arr < start_obj):
            start = start_arr
            open_char = '['
            close_char = ']'
        else:
            start = start_obj
            open_char = '{'
            close_char = '}'

        count = 0
        in_string = False
        escape = False

        for i in range(start, len(text)):
            char = text[i]

            if char == '"' and not escape:
                in_string = not in_string
            elif char == '\\' and in_string:
                escape = not escape
                continue

            if not in_string:
                if char == open_char:
                    count += 1
                elif char == close_char:
                    count -= 1
                    if count == 0:
                        return text[start:i+1]

            escape = False

        return None

    def _build_user_prompt(self) -> str:
        """Build user prompt for execution phase - focused on observation."""
        # Recent actions summary (compact)
        history_str = ""
        if self.action_history:
            history_str = "\n【Action History】\n"
            for i, action in enumerate(self.action_history):  # 显示所有历史action
                action_type = action['type']
                params = action.get('params', {})
                agent_id = params.get('agent_id', '?')
                step_done = action.get('step_done', False)
                step_marker = " → step done" if step_done else ""

                if action_type == 'MOVE':
                    before_pos = params.get('position_before')
                    after_pos = params.get('position_after')
                    target_dev = params.get('target_deviation', 0)
                    near_limit = params.get('near_joint_limit', False)
                    if before_pos and after_pos:
                        line = f"  {i+1}. MOVE(robot {agent_id}): ({before_pos[0]:.2f},{before_pos[1]:.2f},{before_pos[2]:.2f}) → ({after_pos[0]:.2f},{after_pos[1]:.2f},{after_pos[2]:.2f}){step_marker}\n"
                        if near_limit:
                            target_pos = params.get('target_position')
                            if target_pos:
                                line += f"      ⚠️ PARTIAL: target was ({target_pos[0]:.2f},{target_pos[1]:.2f},{target_pos[2]:.2f}), deviation={target_dev:.3f}m — near joint limit, try smaller/different move\n"
                        history_str += line
                    else:
                        dx = params.get('delta_x', 0)
                        dy = params.get('delta_y', 0)
                        dz = params.get('delta_z', 0)
                        history_str += f"  {i+1}. MOVE(robot {agent_id}): delta=({dx:.3f},{dy:.3f},{dz:.3f}){step_marker}\n"
                elif action_type == 'GRASP':
                    history_str += f"  {i+1}. GRASP(robot {agent_id}){step_marker}\n"
                elif action_type == 'ROTATE':
                    dp = params.get('delta_pitch', 0)
                    dy = params.get('delta_yaw', 0)
                    dr = params.get('delta_roll', 0)
                    history_str += f"  {i+1}. ROTATE(robot {agent_id}): delta_pitch={dp:.3f}, delta_yaw={dy:.3f}, delta_roll={dr:.3f}{step_marker}\n"
                elif action_type == 'RELEASE':
                    history_str += f"  {i+1}. RELEASE(robot {agent_id}){step_marker}\n"
                else:
                    history_str += f"  {i+1}. {action_type}{step_marker}\n"

        # Current step with context
        current_step = self.context.get_current_step()
        step_info = ""
        if current_step:
            step_num = self.context.current_step_index + 1
            total = len(self.context.execution_plan)
            step_info = f"\n🎯 Step {step_num}/{total}: {current_step['action']}"
            if current_step.get('has_checkpoint'):
                step_info += "\n   ⚠️ CHECKPOINT - verify before grasp"

        cycle_info = f" (Cycle {self._cycle_count + 1}, {self._cycle_phase})" if self.task_config.cycling else ""
        return f"""Iteration {self._cycle_iteration}/{self.max_iterations}{cycle_info}
{history_str}{step_info}

Look at the image carefully. Calculate the movement needed to achieve the current step goal.
Remember: set "step_done": true if this action completes the step.
"""

    def _parse_plan(self, content: str) -> List[Dict[str, str]]:
        """Parse plan from VLM response - only used for REPLAN scenarios."""
        if "<plan>" not in content:
            return []

        try:
            plan_text = content.split("<plan>")[1].split("</plan>")[0].strip()
            plan_steps = []

            for line in plan_text.split("\n"):
                line = line.strip()
                if not line or not line[0].isdigit():
                    continue

                # Extract step content after number
                parts = line.split('.', 1)
                if len(parts) == 2:
                    step_content = parts[1].strip()
                    has_checkpoint = 'checkpoint' in step_content.lower()
                    plan_steps.append({
                        'action': step_content,
                        'status': 'pending',
                        'has_checkpoint': has_checkpoint
                    })

            return plan_steps
        except Exception as e:
            print(f"[Warning] Failed to parse plan: {e}")
            return []

    def _parse_decision_point(self, content: str) -> str:
        """Parse decision point from VLM response - deprecated, kept for compatibility."""
        return "none"

    def _action_to_realtime_command(self, action: Dict[str, Any]) -> str:
        """Convert VLM action (JSON) to realtime command format.
        Parameters
        ----------
        action : Dict[str, Any]
            VLM action in JSON format
        Returns
        -------
        str
            Realtime command string (e.g., "franka 0 move 0.1 0 0")
        """
        action_type = action.get('type', '').upper()
        params = action.get('params', {})
        # Get robot ID (convert from agent_id or robot_id)
        agent_id = params.get('agent_id', params.get('robot_id', 0))
        if isinstance(agent_id, str):
            # Extract number from "panda-0" or "piper-0"
            match = re.search(r'\d+', agent_id)
            agent_id = int(match.group()) if match else 0
        if action_type == 'MOVE':
            dx = params.get('delta_x', 0)
            dy = params.get('delta_y', 0)
            dz = params.get('delta_z', 0)
            return f"franka {agent_id} move {dx:.4f} {dy:.4f} {dz:.4f}"
        elif action_type == 'GRASP':
            width = params.get('target_width', params.get('width', -0.6))
            return f"franka {agent_id} grasp {width:.2f}"
        elif action_type == 'RELEASE':
            return f"franka {agent_id} release"
        elif action_type == 'ROTATE':
            yaw = params.get('delta_yaw', params.get('yaw', 0))
            pitch = params.get('delta_pitch', params.get('pitch', 0))
            roll = params.get('delta_roll', params.get('roll', 0))
            if roll != 0:
                return f"franka {agent_id} rotate {yaw:.2f} {pitch:.2f} {roll:.2f}"
            elif pitch != 0:
                return f"franka {agent_id} rotate {yaw:.2f} {pitch:.2f}"
            else:
                return f"franka {agent_id} rotate {yaw:.2f}"
        else:
            # Unknown action type, return as comment
            return f"# Unknown action: {action_type}"

    def get_current_view_image(self) -> np.ndarray:
        """Get image from current camera view."""
        return self.camera.orbit(
            yaw=self.camera_view['yaw'],
            pitch=self.camera_view['pitch'],
            center=self.camera_view['center'],
        )

    def execute_camera_action(self, action: Dict[str, Any]) -> bool:
        """Execute camera action."""
        action_type = action['type'].upper()
        params = action.get('params', {})

        print(f"\n  Executing camera action: {action_type}")
        print(f"  Params: {params}")

        try:
            if action_type == 'CAMERA_ORBIT':
                yaw = params.get('yaw', self.camera_view['yaw'])
                pitch = params.get('pitch', self.camera_view['pitch'])
                self.camera_view['yaw'] = yaw
                self.camera_view['pitch'] = pitch
                self.camera_action_count += 1

                # 记录观察视角（用于检测重复）
                self.observed_views.append({
                    'yaw': yaw,
                    'pitch': pitch,
                    'iteration': len(self.action_history) + 1,
                })
                # 只保留最近5个
                if len(self.observed_views) > 5:
                    self.observed_views.pop(0)

                print(f"  Camera view updated: yaw={yaw:.3f}, pitch={pitch:.3f}")
                return True

            elif action_type == 'CAMERA_ZOOM':
                factor = params.get('factor', 1.0)
                # Capture zoomed image and store it for next iteration
                zoomed_image = self.camera.zoom(
                    factor=factor,
                    center=self.camera_view['center'],
                    yaw=self.camera_view['yaw'],
                    pitch=self.camera_view['pitch'],
                )
                self.pending_image = zoomed_image
                self.camera_action_count += 1

                print(f"  Camera zoom: factor={factor:.2f}, image stored for next iteration")
                return True

            else:
                print(f"  [Error] Unknown camera action: {action_type}")
                return False

        except Exception as e:
            print(f"  [Error] Camera action failed: {e}")
            import traceback
            traceback.print_exc()
            return False

    def call_vlm(self, image: np.ndarray, iteration: int, retry_count: int = 0) -> List[Dict[str, Any]]:
        """Call VLM to get next action - execution phase focused."""
        image_base64 = encode_image_base64(image, max_size=1024)
        system_prompt = self.build_system_prompt()

        # Debug mode: save inputs
        if self.debug:
            debug_img_path = f"{self.output_dir}/multiarm_input_iter{iteration}.png"
            save_debug_image(image, debug_img_path)
            print(f"\n[DEBUG] VLM input image saved: {debug_img_path}")

            prompt_path = f"{self.output_dir}/multiarm_prompt_iter{iteration}.txt"
            with open(prompt_path, "w", encoding="utf-8") as f:
                f.write("="*60 + "\n")
                f.write(f"Iteration {iteration} - Execution Phase\n")
                f.write(f"Task: {self.task_config.task_name}\n")
                f.write(f"Current Step: {self.context.current_step_index + 1}/{len(self.context.execution_plan)}\n")
                f.write("="*60 + "\n\n")
                f.write("【System Prompt】\n")
                f.write(system_prompt)
                f.write("\n\n" + "="*60 + "\n")
                f.write("【User Prompt】\n")
                f.write(self._build_user_prompt())
            print(f"[DEBUG] VLM prompt saved: {prompt_path}")

        user_prompt = self._build_user_prompt()

        try:
            print(f"  Calling VLM API... (image size: {len(image_base64)//1024}KB)")

            # Build messages with conversation history
            messages = [{"role": "system", "content": system_prompt}]

            # Add recent conversation history (last max_history_turns turns for context)
            for hist in self.conversation_history[-self.max_history_turns:]:
                messages.append({"role": "user", "content": hist['user']})
                messages.append({"role": "assistant", "content": hist['assistant']})

            # Current turn with image
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_base64}"
                        }
                    }
                ]
            })

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_completion_tokens=10240,  # 给 reasoning + content 足够空间
                temperature=0.2,  # Lower temperature for more consistent execution
            )

            if response.choices:
                content = response.choices[0].message.content
                finish_reason = response.choices[0].finish_reason

                # Save to conversation history
                self.conversation_history.append({
                    'user': f"[Iteration {iteration}] Execute current step",
                    'assistant': content,
                })
                # Trim to max_history_turns
                if len(self.conversation_history) > self.max_history_turns:
                    self.conversation_history = self.conversation_history[-self.max_history_turns:]

                if self.debug:
                    print(f"\n{'='*60}")
                    print(f"[DEBUG] VLM Response:")
                    print(f"{'='*60}")
                    print(f"finish_reason: {finish_reason}")
                    print(f"\nContent:\n{content}")
                    print(f"{'='*60}\n")
                else:
                    print(f"  VLM response (finish: {finish_reason}): {content[:200]}...")
            else:
                print(f"  [Warning] No choices in response")
                content = None

            if not content or content.strip() == "":
                print("[Warning] VLM returned empty content")
                if retry_count < 2:
                    print(f"  Retrying ({retry_count + 1}/2)...")
                    return self.call_vlm(image, iteration, retry_count + 1)
                return []

            # Parse response
            actions = []

            # Parse observation
            if "<observation>" in content:
                obs_text = content.split("<observation>")[1].split("</observation>")[0].strip()
                print(f"\n[Observation] {obs_text[:300]}...")

            # Parse reasoning
            if "<reasoning>" in content:
                reason_text = content.split("<reasoning>")[1].split("</reasoning>")[0].strip()
                print(f"\n[Reasoning] {reason_text[:300]}...")

            # Check for legacy STEP_COMPLETE (still support it but discourage)
            if "STEP_COMPLETE" in content and "<action>" not in content:
                actions.append({"type": "STEP_COMPLETE", "params": {}})
                print(f"\n[Action] STEP_COMPLETE (legacy format)")
            elif "REPLAN" in content and "<action>" not in content:
                # Handle replan request
                print(f"\n[Action] REPLAN requested")
                if "<plan>" in content:
                    new_plan = self._parse_plan(content)
                    if new_plan:
                        self.context.execution_plan = new_plan
                        self.context.current_step_index = 0
                        if self.context.execution_plan:
                            self.context.execution_plan[0]['status'] = 'current'
                        print(f"  New plan with {len(new_plan)} steps")
                actions.append({"type": "REPLAN", "params": {}})
            elif "<action>" in content:
                # Parse regular action - can be single action or array of actions
                action_text = content.split("<action>")[1].split("</action>")[0].strip()
                # Remove markdown code blocks if present
                if "```json" in action_text:
                    action_text = action_text.split("```json")[1].split("```")[0].strip()
                elif "```" in action_text:
                    action_text = action_text.split("```")[1].split("```")[0].strip()

                action_json = json.loads(action_text)

                # Handle both single action (dict) and multiple actions (list)
                if isinstance(action_json, dict):
                    # Single action
                    if 'step_done' not in action_json:
                        action_json['step_done'] = False
                    actions.append(action_json)
                    step_done_str = " (step_done=true)" if action_json.get('step_done') else ""
                    print(f"\n[Action] {action_json.get('type', '?')}{step_done_str}")
                elif isinstance(action_json, list):
                    # Multiple actions
                    for item in action_json:
                        if isinstance(item, dict) and "type" in item:
                            if 'step_done' not in item:
                                item['step_done'] = False
                            actions.append(item)
                    print(f"\n[Actions] {len(actions)} sequential actions to execute")
                    for i, act in enumerate(actions, 1):
                        step_done_str = " (step_done=true)" if act.get('step_done') else ""
                        print(f"  {i}. {act.get('type', '?')}{step_done_str}")
            else:
                # Fallback: try to extract JSON directly
                json_str = self._extract_json_from_text(content)
                if json_str:
                    parsed_data = json.loads(json_str)
                    if isinstance(parsed_data, dict) and "type" in parsed_data:
                        if 'step_done' not in parsed_data:
                            parsed_data['step_done'] = False
                        actions.append(parsed_data)
                    elif isinstance(parsed_data, list):
                        for item in parsed_data:
                            if isinstance(item, dict) and "type" in item:
                                if 'step_done' not in item:
                                    item['step_done'] = False
                                actions.append(item)

            if not actions:
                print("[Warning] No action found in response")
                if retry_count < 2:
                    print(f"  Retrying ({retry_count + 1}/2)...")
                    return self.call_vlm(image, iteration, retry_count + 1)
                return []

            if len(actions) > 1:
                print(f"\n[Info] Will execute {len(actions)} actions sequentially")

            # Debug mode: save output
            if self.debug:
                output_path = f"{self.output_dir}/multiarm_output_iter{iteration}.json"
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump({
                        "iteration": iteration,
                        "task": self.task_config.task_name,
                        "current_step": self.context.current_step_index,
                        "cycle_count": getattr(self, '_cycle_count', 0),
                        "cycle_phase": getattr(self, '_cycle_phase', 'stack'),
                        "raw_content": content,
                        "parsed_actions": actions,
                    }, f, indent=2, ensure_ascii=False)
                print(f"[DEBUG] VLM output saved: {output_path}")

                # Convert actions to realtime commands and save
                realtime_cmds = []
                for action in actions:
                    cmd = self._action_to_realtime_command(action)
                    realtime_cmds.append(cmd)
                    self.realtime_commands.append(cmd)

                realtime_path = f"{self.output_dir}/multiarm_realtime_iter{iteration}.txt"
                with open(realtime_path, "w", encoding="utf-8") as f:
                    f.write(f"# Iteration {iteration} - Realtime Commands\n")
                    f.write(f"# Task: {self.task_config.task_name}\n")
                    f.write(f"# Step: {self.context.current_step_index + 1}/{len(self.context.execution_plan)}\n\n")
                    for cmd in realtime_cmds:
                        f.write(cmd + "\n")
                print(f"[DEBUG] Realtime commands saved: {realtime_path}")

            return actions

        except json.JSONDecodeError as e:
            print(f"[Error] JSON parse failed: {e}")
            if retry_count < 2:
                print(f"  Retrying ({retry_count + 1}/2)...")
                return self.call_vlm(image, iteration, retry_count + 1)
            return []
        except Exception as e:
            print(f"[Error] VLM call failed: {e}")
            import traceback
            traceback.print_exc()
            if retry_count < 2:
                print(f"  Retrying ({retry_count + 1}/2)...")
                time.sleep(1)
                return self.call_vlm(image, iteration, retry_count + 1)
            return []

    def run(self):
        """Run VLM multi-arm control loop with two-phase approach."""
        print("\n" + "="*60)
        print(f"Starting VLM Multi-Arm Control Loop")
        print(f"Task: {self.task_config.task_name}")
        print(f"Robots: {len(self.task_config.robots)}")
        print("="*60 + "\n")

        # ============================================
        # PHASE 1: Planning (multi-round deep thinking)
        # ============================================
        if not self.context.planning_complete:
            self.run_planning_phase()
            self._wait_for_user("[Planning Complete] Press Enter to start execution...")

        # ============================================
        # PHASE 2: Execution (follow the plan)
        # ============================================
        print("\n" + "="*60)
        print("EXECUTION PHASE - Following the Plan")
        print("="*60)

        empty_count = 0
        iteration = 0  # global iteration counter (for debug files)
        self._cycle_count = 0
        self._cycle_iteration = 0  # per-cycle iteration counter
        self._cycle_phase = "stack"  # reset phase at start

        while True:
            iteration += 1
            self._cycle_iteration += 1

            # Per-cycle budget check (per phase for cycling tasks)
            if self._cycle_iteration > self.max_iterations:
                if self.task_config.cycling:
                    print(f"\n[Warning] Phase '{self._cycle_phase}' iteration budget exhausted ({self.max_iterations}).")
                    self._reset_robots()
                    if self._cycle_phase == "stack":
                        # Budget exhausted during stack → skip to reset phase
                        self._cycle_phase = "reset"
                    else:
                        # Budget exhausted during reset → next cycle
                        cycle_num = self._cycle_count + 1
                        self._cycle_count = cycle_num
                        if cycle_num >= self.max_cycles:
                            print(f"\n[Complete] Reached max cycles ({self.max_cycles}). Stopping.")
                            break
                        self._cycle_phase = "stack"
                    print(f"  Re-planning for '{self._cycle_phase}' phase...")
                    self.context.execution_plan = []
                    self.context.current_step_index = 0
                    self.context.planning_complete = False
                    self.context.key_observations = ""
                    self.context.checkpoint_notes = {}
                    self.context.recent_action_types = []
                    self.context.recent_move_deltas = []
                    self.action_history = []
                    self.conversation_history = []
                    self._cycle_iteration = 0
                    empty_count = 0
                    self.pending_image = None
                    self.run_planning_phase()
                    self._wait_for_user(f"[Re-Planning Complete] Press Enter to start '{self._cycle_phase}' phase...")
                    continue
                else:
                    break

            cycle_display = f" | Cycle {self._cycle_count + 1} ({self._cycle_phase})" if self.task_config.cycling else ""
            print(f"\n{'='*60}")
            print(f"Iteration {self._cycle_iteration}/{self.max_iterations}{cycle_display}")
            print(f"Observations: {self.camera_action_count} | Robot actions: {self.robot_action_count}")
            print(f"{'='*60}")

            # 0. Check for position drift and auto-correct if needed
            if self.enable_drift_correction:
                print(f"\n[0/3] Checking position drift...")
                drift_info = self._check_position_drift()

                # Display drift status
                any_drift = False
                for robot_id, info in drift_info.items():
                    robot_name = next((r.name for r in self.task_config.robots if r.robot_id == robot_id), f"Robot {robot_id}")
                    if info['pos_magnitude'] > 0.005 or info['ori_magnitude'] > 0.01:  # Show if drift > 5mm or 0.01 rad
                        status = "⚠️ DRIFT" if info['needs_correction'] else "✓"
                        print(f"  {status} {robot_name}: pos={info['pos_magnitude']:.4f}m, ori={info['ori_magnitude']:.4f}rad")
                        any_drift = any_drift or info['needs_correction']

                if not any_drift:
                    print(f"  ✓ All robots within tolerance ({self.position_drift_threshold}m)")

                # Auto-correct if drift detected
                if any_drift:
                    corrections_made = self._correct_position_drift(drift_info)
                    if corrections_made:
                        print(f"  → Total drift corrections so far: {self.drift_correction_count}")
                        # Render visualization after correction
                        if self.visualize:
                            try:
                                self.env.render_human()
                            except AttributeError:
                                pass

            # 1. Get scene image
            # Check if there's a pending image from previous camera action (e.g., zoom)
            if self.pending_image is not None:
                image = self.pending_image
                self.pending_image = None  # Clear after use (one-time)
                print(f"\n[1/3] Using pending image from previous camera action: shape={image.shape}")
            else:
                image = self.get_current_view_image()
                print(f"\n[1/3] Scene image: shape={image.shape}")
            print(f"      Camera: yaw={self.camera_view['yaw']:.2f}, pitch={self.camera_view['pitch']:.2f}")

            save_debug_image(image, f"{self.output_dir}/multiarm_iter{iteration}.png")

            # Save default view for debugging (fixed angle: yaw=0, pitch=0.6)
            default_view_image = self.camera.orbit(
                yaw=0.0,
                pitch=0.6,
                center=self.camera_view['center'],
            )
            save_debug_image(default_view_image, f"{self.output_dir}/multiarm_iter{iteration}_default_view.png")

            # Save additional viewpoints for comprehensive debugging
            additional_views = [
                {"name": "left", "yaw": np.pi/2, "pitch": 0.6},
                {"name": "back", "yaw": np.pi, "pitch": 0.6},
                {"name": "right", "yaw": -np.pi/2, "pitch": 0.6},
                {"name": "top", "yaw": 0.0, "pitch": 1.2},
            ]
            for view in additional_views:
                view_image = self.camera.orbit(
                    yaw=view['yaw'],
                    pitch=view['pitch'],
                    center=self.camera_view['center'],
                )
                save_debug_image(view_image, f"{self.output_dir}/multiarm_iter{iteration}_{view['name']}_view.png")

            # Display robot states
            for robot in self.task_config.robots:
                state = self.robot.get_robot_state(robot.robot_id)
                pos = state['position']
                print(f"  {robot.name}: x={pos[0]:.3f}, y={pos[1]:.3f}, z={pos[2]:.3f}, gripper={state['gripper']:.2f}")

            self._wait_for_user(f"[Step 1] Scene image captured. Press Enter...")

            # 2. Call VLM
            print(f"\n[2/3] Calling VLM...")
            actions = self.call_vlm(image, iteration)

            if not actions:
                empty_count += 1
                if empty_count >= 2:
                    print("\n[Complete] VLM returned empty actions consecutively")
                    break
                print(f"\n[Warning] VLM returned empty action ({empty_count}/2)")
                self._wait_for_user("[Step 2] Empty action. Press Enter...")
                continue

            empty_count = 0

            self._wait_for_user(f"[Step 2] VLM returned {len(actions)} action(s). Press Enter to execute...")

            # 2.5. Check position drift again before execution (VLM inference may take time)
            if self.enable_drift_correction:
                print(f"\n[2.5/3] Pre-execution drift check...")
                pre_exec_drift_info = self._check_position_drift()

                pre_exec_drift_detected = False
                for robot_id, info in pre_exec_drift_info.items():
                    if info['needs_correction']:
                        robot_name = next((r.name for r in self.task_config.robots if r.robot_id == robot_id), f"Robot {robot_id}")
                        print(f"  ⚠️ {robot_name}: pos_drift={info['pos_magnitude']:.4f}m, ori_drift={info['ori_magnitude']:.4f}rad (occurred during VLM inference)")
                        pre_exec_drift_detected = True

                if pre_exec_drift_detected:
                    print(f"  → Correcting drift before executing VLM actions...")
                    self._correct_position_drift(pre_exec_drift_info)
                    if self.visualize:
                        try:
                            self.env.render_human()
                        except AttributeError:
                            pass
                else:
                    print(f"  ✓ No drift detected, proceeding with execution")

            # 3. Execute actions sequentially
            print(f"\n[3/3] Executing {len(actions)} action(s)")

            for action_idx, action in enumerate(actions, 1):
                if len(actions) > 1:
                    print(f"\n  --- Action {action_idx}/{len(actions)} ---")

                action_type = action.get('type', '').upper()
                step_done = action.get('step_done', False)
                print(f"  Action: {action_type}" + (f" (will complete step)" if step_done else ""))

                # Handle special actions
                if action_type == 'STEP_COMPLETE':
                    # Legacy support - 单独的 STEP_COMPLETE 动作
                    self.context.advance_step()
                    current_step = self.context.get_current_step()
                    if current_step:
                        print(f"  → Advanced to step {self.context.current_step_index + 1}: {current_step['action'][:60]}...")
                    else:
                        print(f"  → All steps completed!")
                    self.action_history.append(action)
                    continue

                elif action_type == 'REPLAN':
                    print(f"  → Plan updated, restarting from step 1")
                    self.action_history.append(action)
                    continue

                elif action_type in ['CAMERA_ORBIT', 'CAMERA_ZOOM']:
                    success = self.execute_camera_action(action)
                else:
                    # Determine active robots for this action
                    active_agent_id = action.get('params', {}).get('agent_id')
                    if active_agent_id is None:
                        active_agent_ids = [self.task_config.robots[0].robot_id]
                    elif isinstance(active_agent_id, int):
                        active_agent_ids = [active_agent_id]
                    else:
                        active_agent_ids = list(active_agent_id)

                    # Stabilize idle robots before executing the action (clean_box only)
                    self._stabilize_idle_robots(active_agent_ids)

                    success = self.robot.execute_action(action)
                    if success:
                        self.robot_action_count += 1

                        # Update last known positions for active robots (clean_box stabilization)
                        if self.enable_idle_stabilization:
                            for aid in active_agent_ids:
                                state = self.robot.get_robot_state(aid)
                                self.last_robot_positions[aid] = state['position'].copy()
                                self.last_robot_orientations[aid] = state['euler_rpy'].copy()

                        # Update expected positions and orientations after MOVE/ROTATE actions
                        if action_type in ['MOVE', 'ROTATE']:
                            agent_id = action.get('params', {}).get('agent_id')
                            if agent_id is not None:
                                # Normalize agent_id to list
                                agent_ids = [agent_id] if isinstance(agent_id, int) else agent_id
                                for aid in agent_ids:
                                    self._update_expected_position(aid, action)
                                    print(f"  → Updated expected position/orientation for robot {aid}")

                    # Render visualization if enabled
                    if self.visualize:
                        try:
                            self.env.render_human()
                        except AttributeError:
                            pass  # render_human() not available

                # Check grasp success if this was a GRASP action
                if success and action_type == 'GRASP':
                    agent_id = action.get('params', {}).get('agent_id')
                    if agent_id is not None:
                        # Normalize agent_id to list
                        agent_ids = [agent_id] if isinstance(agent_id, int) else agent_id

                        # Check each robot's grasp
                        grasp_results = {}
                        for aid in agent_ids:
                            # Find which object this robot is trying to grasp (closest one)
                            robot_state = self.robot.get_robot_state(aid)
                            robot_pos = np.array(robot_state['position'])

                            closest_obj = None
                            min_dist = float('inf')
                            for obj in self.task_config.objects:
                                obj_state = self.robot.get_object_state(obj.attr_name)
                                if obj_state:
                                    obj_pos = np.array(obj_state['position'])
                                    dist = np.linalg.norm(robot_pos - obj_pos)
                                    if dist < min_dist:
                                        min_dist = dist
                                        closest_obj = obj.attr_name

                            if closest_obj:
                                is_grasped = self.robot.check_grasp_success(aid, closest_obj)
                                grasp_results[aid] = {
                                    'object': closest_obj,
                                    'success': is_grasped,
                                    'distance': min_dist
                                }

                                robot_name = next((r.name for r in self.task_config.robots if r.robot_id == aid), f"Robot {aid}")
                                if is_grasped:
                                    print(f"  ✓ {robot_name} successfully grasped {closest_obj}")
                                else:
                                    print(f"  ✗ {robot_name} failed to grasp {closest_obj} (distance: {min_dist:.3f}m)")
                                    print(f"     → Consider using ROTATE to adjust gripper orientation")

                        # Store grasp results in action
                        action['grasp_results'] = grasp_results

                if success:
                    self.action_history.append(action)
                    # 保留所有历史动作，让VLM能看到完整执行记录
                    # 更新上下文状态
                    self.context.record_action(action)

                    # 新增：如果 step_done=true，自动推进到下一步
                    if step_done:
                        self.context.advance_step()
                        next_step = self.context.get_current_step()
                        if next_step:
                            print(f"  → Step completed! Next: {next_step['action'][:60]}...")
                        else:
                            print(f"  → All steps completed!")
                else:
                    print(f"  [Warning] Action {action_idx} failed")
                    # If an action in the sequence fails, stop executing remaining actions
                    break

            self._wait_for_user(f"[Step 3] Action(s) executed. Press Enter...")

            # Display states after execution
            print(f"\n  After execution:")
            for robot in self.task_config.robots:
                state = self.robot.get_robot_state(robot.robot_id)
                pos = state['position']
                print(f"    {robot.name}: x={pos[0]:.3f}, y={pos[1]:.3f}, z={pos[2]:.3f}")

            # Check if all steps are completed
            if self.context.execution_plan:
                all_done = all(step['status'] == 'done' for step in self.context.execution_plan)
                if all_done:
                    if self.task_config.cycling:
                        # Reset robot arms after each phase
                        print(f"\n✓ Phase '{self._cycle_phase}' completed! Auto-resetting robot arms...")
                        self._reset_robots()

                        if self._cycle_phase == "stack":
                            # Stack phase done → switch to reset phase (same cycle)
                            self._cycle_phase = "reset"
                            print(f"  Switching to reset phase...")
                        else:
                            # Reset phase done → cycle complete, switch to stack phase
                            cycle_num = self._cycle_count + 1
                            self._cycle_count = cycle_num
                            print(f"\n🔄 Cycle {cycle_num} completed!")
                            if cycle_num >= self.max_cycles:
                                print(f"\n✓ Reached max cycles ({self.max_cycles}). Task finished.")
                                self._wait_for_user(f"[All {self.max_cycles} Cycles Complete] Press Enter to finish...")
                                break
                            self._cycle_phase = "stack"

                        self._wait_for_user(f"[Phase transition] Press Enter to re-plan for '{self._cycle_phase}' phase...")
                        # Reset planning state for new phase
                        self.context.execution_plan = []
                        self.context.current_step_index = 0
                        self.context.planning_complete = False
                        self.context.key_observations = ""
                        self.context.checkpoint_notes = {}
                        self.context.recent_action_types = []
                        self.context.recent_move_deltas = []
                        self.action_history = []
                        self.conversation_history = []
                        self._cycle_iteration = 0
                        empty_count = 0
                        self.pending_image = None
                        self.run_planning_phase()
                        self._wait_for_user(f"[Re-Planning Complete] Press Enter to start '{self._cycle_phase}' phase...")
                        continue  # Skip redundant end-of-iteration wait
                    else:
                        print(f"\n✓ All {len(self.context.execution_plan)} steps completed! Task finished.")
                        self._wait_for_user(f"[Task Complete] Press Enter to finish...")
                        break

            self._wait_for_user(f"[Iteration {self._cycle_iteration} complete] Press Enter...")

            time.sleep(0.5)

        # Final summary
        print(f"\n{'='*60}")
        print("Multi-Arm Control Loop Finished")
        print(f"{'='*60}")
        total_cycles = getattr(self, '_cycle_count', 0)
        if self.task_config.cycling:
            print(f"Total cycles completed: {total_cycles}")
        print(f"Total iterations: {iteration}")
        print(f"Observations: {self.camera_action_count}")
        print(f"Robot actions: {self.robot_action_count}")
        print(f"Drift corrections: {self.drift_correction_count}")

        # Display final drift status
        print(f"\nFinal Drift Status:")
        final_drift_info = self._check_position_drift()
        for robot_id, info in final_drift_info.items():
            robot_name = next((r.name for r in self.task_config.robots if r.robot_id == robot_id), f"Robot {robot_id}")
            status = "⚠️" if info['needs_correction'] else "✓"
            print(f"  {status} {robot_name}:")
            print(f"      Position drift: {info['pos_magnitude']:.4f}m")
            print(f"      Orientation drift: {info['ori_magnitude']:.4f} rad")

        # Display final plan status
        if self.context.execution_plan:
            completed = sum(1 for s in self.context.execution_plan if s['status'] == 'done')
            print(f"\nPlan Progress: {completed}/{len(self.context.execution_plan)} steps completed")
            for i, step in enumerate(self.context.execution_plan, 1):
                status_icon = {"done": "✓", "current": "→", "pending": "○"}.get(step['status'], "?")
                print(f"  {status_icon} {i}. {step['action'][:70]}...")

        # Save action history
        history_file = f"{self.output_dir}/action_history_{self.task_config.task_name}.json"
        with open(history_file, "w", encoding="utf-8") as f:
            json.dump({
                "task": self.task_config.task_name,
                "total_iterations": iteration,
                "total_cycles": total_cycles,
                "camera_actions": self.camera_action_count,
                "robot_actions": self.robot_action_count,
                "final_plan": self.context.execution_plan,
                "key_observations": self.context.key_observations,
                "actions": self.action_history,
            }, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
        print(f"Action history saved to: {history_file}")

        # Save complete realtime command script for reproduction
        if self.realtime_commands:
            realtime_script = f"realtime_commands_{self.task_config.task_name}.txt"
            with open(realtime_script, "w", encoding="utf-8") as f:
                f.write(f"# Realtime Command Script for Task: {self.task_config.task_name}\n")
                f.write(f"# Total iterations: {iteration}\n")
                f.write(f"# Robot actions: {self.robot_action_count}\n")
                f.write(f"# Generated by VLM workflow\n")
                f.write("#" + "="*60 + "\n\n")
                for i, cmd in enumerate(self.realtime_commands, 1):
                    f.write(f"{cmd}\n")
            print(f"Realtime command script saved to: {realtime_script}")

        return self.action_history

    def close(self):
        """Close environment."""
        self.env.close()
        print("\nEnvironment closed")


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    # API configuration
    API_KEY = os.environ.get("VLM_API_KEY", "")
    BASE_URL = os.environ.get("VLM_BASE_URL", "")
    MODEL = "gpt-5"

    parser = argparse.ArgumentParser(description="VLM Multi-Arm Workflow")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=list_available_tasks(),
        help="Task to run"
    )
    parser.add_argument("--debug", action="store_true", default=True, help="Enable debug mode")
    parser.add_argument("--step-by-step", action="store_true", default=True, help="Enable step-by-step mode")
    parser.add_argument("--max-iterations", type=int, default=30, help="Maximum iterations per cycle")
    parser.add_argument("--max-cycles", type=int, default=20, help="Maximum number of cycles for cycling tasks")
    parser.add_argument("--visualize", action="store_true", help="Enable real-time visualization window")
    parser.add_argument("--enable-drift-correction", action="store_true", help="Enable automatic position drift correction")
    parser.add_argument("--output-dir", type=str, default="debug_images", help="Output directory for debug images and logs")
    parser.add_argument("--list-tasks", action="store_true", help="List available tasks and exit")

    args = parser.parse_args()

    if args.list_tasks:
        print("Available tasks:")
        for task_name in list_available_tasks():
            config = TASK_CONFIGS[task_name]
            print(f"  - {task_name}: {len(config.robots)} robots, {config.env_id}")
        return

    print("="*60)
    print("VLM Multi-Arm Robot Control Workflow")
    print("="*60)
    print(f"API: {BASE_URL}")
    print(f"Model: {MODEL}")

    # Multi-arm mode
    task_config = get_task_config(args.task)
    print(f"\nTask: {args.task}")
    print(f"Environment: {task_config.env_id}")
    print(f"Robots: {len(task_config.robots)}")
    for robot in task_config.robots:
        print(f"  - {robot.name} ({robot.robot_type})")
    print("="*60)

    # Mode selection
    print("\nDebug options:")
    print("1. Full Debug + Step-by-step (recommended)")
    print("2. Full Debug + Auto run")
    print("3. Minimal mode + Auto run")

    choice = input("\nSelect mode (1/2/3, default 1): ").strip() or "1"

    if choice == "1":
        debug, step_by_step = True, True
    elif choice == "2":
        debug, step_by_step = True, False
    else:
        debug, step_by_step = False, False

    workflow = VLMMultiArmWorkflow(
        api_key=API_KEY,
        base_url=BASE_URL,
        model=MODEL,
        task_config=task_config,
        max_iterations=args.max_iterations,
        max_cycles=args.max_cycles,
        debug=debug,
        step_by_step=step_by_step,
        visualize=args.visualize,
        enable_drift_correction=args.enable_drift_correction,
        output_dir=args.output_dir,
    )

    try:
        workflow.run()
    finally:
        workflow.close()


if __name__ == "__main__":
    main()