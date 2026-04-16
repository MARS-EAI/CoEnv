# -*- coding: utf-8 -*-
"""
Safe Code Executor for Code Agent Workflow.

Executes LLM-generated Python code in a controlled namespace,
captures checkpoint images and state data for VLM review.
"""

import signal
import time
import traceback
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional


@dataclass
class CheckpointData:
    """Data captured at a checkpoint during code execution."""
    name: str                                    # e.g., "pre_grasp", "post_lift"
    checkpoint_type: str = "generic"             # "grasp", "lift", "handover", "place", "generic"
    images: Dict[str, np.ndarray] = field(default_factory=dict)  # view_label -> RGB image
    robot_states: Dict[int, Dict] = field(default_factory=dict)
    object_states: Dict[str, Dict] = field(default_factory=dict)
    timestamp: float = 0.0
    notes: str = ""


# Default camera views by checkpoint type
DEFAULT_VIEWS = {
    "grasp": [
        {"yaw": 0.0, "pitch": 0.5, "label": "front"},
        {"yaw": 1.2, "pitch": 0.5, "label": "side"},
    ],
    "lift": [
        {"yaw": 0.0, "pitch": 0.6, "label": "front"},
        {"yaw": 0.0, "pitch": 1.2, "label": "top"},
    ],
    "handover": [
        {"yaw": 0.0, "pitch": 0.5, "label": "front"},
        {"yaw": 1.57, "pitch": 0.5, "label": "left_side"},
        {"yaw": -1.57, "pitch": 0.5, "label": "right_side"},
    ],
    "place": [
        {"yaw": 0.0, "pitch": 0.6, "label": "front"},
        {"yaw": 0.0, "pitch": 1.2, "label": "top"},
    ],
    "generic": [
        {"yaw": 0.0, "pitch": 0.6, "label": "front"},
        {"yaw": 0.0, "pitch": 1.2, "label": "top"},
    ],
}


class _TimeoutError(Exception):
    """Raised when code execution exceeds time limit."""
    pass


def _timeout_handler(signum, frame):
    raise _TimeoutError("Code execution timed out")


class CodeExecutor:
    """Executes LLM-generated code in a safe, controlled namespace."""

    def __init__(self, env, robot, camera, task_config):
        """
        Parameters
        ----------
        env : gymnasium.Env
        robot : MultiArmRobotController
        camera : CameraController
        task_config : TaskConfig
        """
        self.env = env
        self.robot = robot
        self.camera = camera
        self.task_config = task_config
        self.checkpoints: List[CheckpointData] = []

        # Store initial joint positions for reset_robots()
        self._initial_qpos = {}
        for rc in task_config.robots:
            rid = rc.robot_id
            agent = env.unwrapped.agent.agents[rid]
            self._initial_qpos[rid] = agent.robot.get_qpos()[0].cpu().numpy().copy()

    def execute(self, code: str, timeout_seconds: int = 180) -> List[CheckpointData]:
        """Execute generated code and return captured checkpoints.

        Parameters
        ----------
        code : str
            Python code to execute (no imports, runs in controlled namespace)
        timeout_seconds : int
            Max execution time before timeout

        Returns
        -------
        List[CheckpointData]
            All checkpoints captured during execution
        """
        self.checkpoints = []
        namespace = self._build_namespace()

        # Set timeout
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(timeout_seconds)

        try:
            exec(code, namespace)
        except _TimeoutError:
            print(f"[CodeExecutor] Execution timed out after {timeout_seconds}s")
            self._capture_checkpoint(
                "TIMEOUT_ERROR",
                checkpoint_type="generic",
                notes=f"Code execution exceeded {timeout_seconds}s timeout",
            )
        except Exception as e:
            error_tb = traceback.format_exc()
            print(f"[CodeExecutor] Execution error: {e}")
            print(error_tb)
            self._capture_checkpoint(
                "EXECUTION_ERROR",
                checkpoint_type="generic",
                notes=f"Exception: {str(e)}\n{error_tb}",
            )
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

        # Always capture a final state checkpoint
        has_error = any(
            cp.name in ("EXECUTION_ERROR", "TIMEOUT_ERROR")
            for cp in self.checkpoints
        )
        if not has_error:
            self._capture_checkpoint(
                "final_state",
                checkpoint_type="generic",
                notes="Automatic checkpoint at end of execution",
            )

        return self.checkpoints

    def _build_namespace(self) -> dict:
        """Build the restricted namespace for exec()."""
        safe_builtins = {
            "print": print,
            "range": range,
            "len": len,
            "abs": abs,
            "max": max,
            "min": min,
            "sum": sum,
            "round": round,
            "enumerate": enumerate,
            "zip": zip,
            "float": float,
            "int": int,
            "str": str,
            "list": list,
            "dict": dict,
            "tuple": tuple,
            "bool": bool,
            "True": True,
            "False": False,
            "None": None,
            "isinstance": isinstance,
            "type": type,
            "sorted": sorted,
            "reversed": reversed,
            "map": map,
            "filter": filter,
            "any": any,
            "all": all,
        }

        return {
            "__builtins__": safe_builtins,
            "robot": self.robot,
            "task_config": self.task_config,
            "checkpoint": self._checkpoint_fn,
            "reset_robots": self._reset_robots_fn,
            "np": np,
            "time": time,
        }

    def _reset_robots_fn(self):
        """Reset all robot arms to their initial joint positions.

        Uses PD control to smoothly drive joints back to the qpos
        recorded at environment initialization. Grippers are opened.
        """
        agents = self.env.unwrapped.agent.agents
        n_steps = 100  # enough steps for PD controller to converge

        # Determine gripper key prefix per robot
        key_map = {}
        for rc in self.task_config.robots:
            prefix = "panda" if rc.robot_type == "franka" else "piper"
            key_map[rc.robot_id] = f"{prefix}-{rc.robot_id}"

        for _ in range(n_steps):
            action_dict = {}
            for rc in self.task_config.robots:
                rid = rc.robot_id
                init_q = self._initial_qpos[rid]
                joint_qpos = init_q[:-2]       # 7 joint values
                gripper_open = 1.0
                action_dict[key_map[rid]] = np.hstack([joint_qpos, gripper_open])
            self.env.step(action_dict)

        # Sync gripper states in robot controller
        for rc in self.task_config.robots:
            self.robot.gripper_states[key_map[rc.robot_id]] = 1.0

        # Update planner's internal gripper state
        for solver in self.robot.solvers.values():
            if hasattr(solver, 'gripper_state'):
                for rid in self._initial_qpos:
                    if rid < len(solver.gripper_state):
                        solver.gripper_state[rid] = 1.0

        print("[reset_robots] All robots reset to initial joint positions.")

    def _checkpoint_fn(
        self,
        name: str,
        checkpoint_type: str = "generic",
        notes: str = "",
        suggested_views: Optional[List[Dict]] = None,
    ):
        """Checkpoint function exposed to generated code."""
        self._capture_checkpoint(name, checkpoint_type, notes, suggested_views)

    def _capture_checkpoint(
        self,
        name: str,
        checkpoint_type: str = "generic",
        notes: str = "",
        suggested_views: Optional[List[Dict]] = None,
    ):
        """Capture images and state at a checkpoint."""
        print(f"\n  [Checkpoint] {name} (type={checkpoint_type})")

        # Determine camera views
        if suggested_views:
            views = suggested_views
        else:
            views = DEFAULT_VIEWS.get(checkpoint_type, DEFAULT_VIEWS["generic"])

        # Compute camera center from object positions
        center = self._compute_camera_center()

        # Capture images from each view angle
        images = {}
        for view in views:
            yaw = view.get("yaw", 0.0)
            pitch = view.get("pitch", 0.6)
            label = view.get("label", f"yaw{yaw:.1f}_pitch{pitch:.1f}")
            try:
                img = self.camera.orbit(yaw=yaw, pitch=pitch, center=center)
                images[label] = img
                print(f"    Captured view: {label} (yaw={yaw:.2f}, pitch={pitch:.2f})")
            except Exception as e:
                print(f"    [Warning] Failed to capture view {label}: {e}")

        # Capture state
        try:
            robot_states = self.robot.get_all_robot_states()
        except Exception:
            robot_states = {}
        try:
            object_states = self.robot.get_all_object_states()
        except Exception:
            object_states = {}

        cp = CheckpointData(
            name=name,
            checkpoint_type=checkpoint_type,
            images=images,
            robot_states=robot_states,
            object_states=object_states,
            timestamp=time.time(),
            notes=notes,
        )
        self.checkpoints.append(cp)
        print(f"    State captured: {len(robot_states)} robots, {len(object_states)} objects")

    def _compute_camera_center(self) -> list:
        """Compute camera look-at center from object positions."""
        positions = []
        for obj_config in self.task_config.objects:
            state = self.robot.get_object_state(obj_config.attr_name)
            if state:
                positions.append(state["position"])

        if not positions:
            # Fallback: average of robot positions
            for robot_config in self.task_config.robots:
                state = self.robot.get_robot_state(robot_config.robot_id)
                if state:
                    positions.append(state["position"])

        if positions:
            center = np.mean(positions, axis=0).tolist()
            return center

        return [0.3, 0.3, 0.1]  # Default fallback
