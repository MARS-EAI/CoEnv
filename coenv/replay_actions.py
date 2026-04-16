# -*- coding: utf-8 -*-
"""
Replay Actions from Debug JSON Files

Automatically reads multiarm_output_iter*.json files from debug_images/
and executes the actions in the simulator sequentially.
"""

import gymnasium as gym
import numpy as np
import json
import argparse
import time
import glob
import re
from pathlib import Path

# Import tasks module to trigger environment registration
import tasks

# Import tool modules
from tools import CameraController, save_debug_image
from tools.task_configs import get_task_config, list_available_tasks
from tools.robot_tools import MultiArmRobotController


class ActionReplay:
    """Replay actions from debug JSON files."""

    def __init__(
        self,
        task_name: str,
        debug_dir: str = "debug_images",
        visualize: bool = True,
        delay: float = 0.5,
        enable_drift_correction: bool = False,
    ):
        """Initialize action replay.

        Parameters
        ----------
        task_name : str
            Task name (e.g., "clean_box")
        debug_dir : str
            Directory containing debug JSON files
        visualize : bool
            Enable real-time visualization
        delay : float
            Delay between actions (seconds)
        enable_drift_correction : bool
            Enable automatic drift correction (default: False)
        """
        self.task_name = task_name
        self.debug_dir = debug_dir
        self.visualize = visualize
        self.delay = delay
        self.enable_drift_correction = enable_drift_correction

        # Get task configuration
        self.task_config = get_task_config(task_name)

        # Create environment
        print(f"\n{'='*60}")
        print(f"Initializing Replay Environment")
        print(f"Task: {task_name}")
        print(f"Visualization: {'ENABLED' if visualize else 'DISABLED'}")
        print(f"Drift Correction: {'ENABLED' if enable_drift_correction else 'DISABLED'}")
        print(f"{'='*60}\n")

        self.env = gym.make(
            self.task_config.env_id,
            num_envs=1,
            obs_mode="state",
            control_mode="pd_joint_pos",
            render_mode="human" if visualize else "rgb_array",
            config=self.task_config.config_path,
        )

        obs, info = self.env.reset(seed=0)
        print("Environment created successfully!")

        # Initialize visualization window if enabled
        if visualize:
            try:
                self.env.render_human()
                print("Visualization window opened!")
            except AttributeError:
                print("Warning: render_human() not available")

        # Initialize Robot Controller
        self.robot = MultiArmRobotController(
            self.env, self.task_config, visualize=visualize
        )

        # Initialize Camera Controller
        camera_center = self._compute_camera_center()
        self.camera = CameraController(
            env=self.env,
            width=1920,
            height=1080,
            fov=1.0,
            initial_radius=1.6,
            debug=False,
        )

        self.camera_view = {
            "yaw": 0.0,
            "pitch": 0.6,
            "center": camera_center,
        }

        # Position monitoring - track expected positions for drift detection
        self.expected_positions = {}  # {robot_id: [x, y, z]}
        self.expected_orientations = {}  # {robot_id: [roll, pitch, yaw]}
        self.position_drift_threshold = 0.02  # 2cm threshold for drift correction
        self.orientation_drift_threshold = 0.1  # 0.1 rad (~5.7 degrees) threshold
        self.drift_correction_count = 0

        # Initialize expected positions and orientations with current states (only if drift correction is enabled)
        if self.enable_drift_correction:
            for robot in self.task_config.robots:
                state = self.robot.get_robot_state(robot.robot_id)
                self.expected_positions[robot.robot_id] = state['position'].copy()
                self.expected_orientations[robot.robot_id] = state['euler_rpy'].copy()
            print(f"Position monitoring initialized (pos threshold: {self.position_drift_threshold}m, ori threshold: {self.orientation_drift_threshold} rad)")

        # Idle robot stabilization - store last known good positions for all robots
        # This prevents idle robots from drifting/falling during multi-robot replay
        self.last_robot_positions = {}  # {robot_id: [x, y, z]}
        self.last_robot_orientations = {}  # {robot_id: [roll, pitch, yaw]}
        self.stabilization_count = 0
        for robot in self.task_config.robots:
            state = self.robot.get_robot_state(robot.robot_id)
            self.last_robot_positions[robot.robot_id] = state['position'].copy()
            self.last_robot_orientations[robot.robot_id] = state['euler_rpy'].copy()
        print(f"Idle robot stabilization initialized for {len(self.last_robot_positions)} robots")

        print("Controllers initialized\n")

    def _compute_camera_center(self):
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

    def _check_position_drift(self):
        """Check if any robot has drifted from its expected position or orientation.

        Returns
        -------
        dict
            Dictionary mapping robot_id to drift info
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

    def _correct_position_drift(self, drift_info):
        """Automatically correct position and orientation drift for robots that have drifted.

        Parameters
        ----------
        drift_info : dict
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

    def _update_expected_position(self, robot_id, action):
        """Update expected position and orientation after a MOVE or ROTATE action.

        Parameters
        ----------
        robot_id : int
            Robot ID
        action : dict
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

        For robots not involved in the current action, compute the drift from their
        last known good position and send a corrective MOVE to hold them in place.

        Parameters
        ----------
        active_robot_ids : set or list
            Robot IDs that are about to execute an action (these will be skipped)
        """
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
                    # Update stored position to actual position after correction
                    corrected_state = self.robot.get_robot_state(robot_id)
                    self.last_robot_positions[robot_id] = corrected_state['position'].copy()
                    self.last_robot_orientations[robot_id] = corrected_state['euler_rpy'].copy()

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

    def load_action_files(self):
        """Load all multiarm_output_iter*.json files and sort by iteration."""
        pattern = f"{self.debug_dir}/multiarm_output_iter*.json"
        files = glob.glob(pattern)

        if not files:
            print(f"No JSON files found matching: {pattern}")
            return []

        # Sort by iteration number
        def extract_iter_num(filepath):
            match = re.search(r'iter(\d+)\.json', filepath)
            return int(match.group(1)) if match else 0

        files.sort(key=extract_iter_num)

        print(f"Found {len(files)} action files:")
        for f in files:
            print(f"  - {Path(f).name}")
        print()

        return files

    def execute_camera_action(self, action):
        """Execute camera action."""
        action_type = action['type'].upper()
        params = action.get('params', {})

        if action_type == 'CAMERA_ORBIT':
            yaw = params.get('yaw', self.camera_view['yaw'])
            pitch = params.get('pitch', self.camera_view['pitch'])
            self.camera_view['yaw'] = yaw
            self.camera_view['pitch'] = pitch
            print(f"    Camera: yaw={yaw:.2f}, pitch={pitch:.2f}")
            return True

        return False

    def replay(self):
        """Replay all actions from JSON files."""
        files = self.load_action_files()

        if not files:
            print("No files to replay!")
            return

        print(f"{'='*60}")
        print(f"Starting Action Replay")
        print(f"Total files: {len(files)}")
        print(f"Delay between actions: {self.delay}s")
        print(f"{'='*60}\n")

        total_actions = 0
        robot_actions = 0
        camera_actions = 0

        for file_idx, filepath in enumerate(files, 1):
            print(f"\n{'─'*60}")
            print(f"File {file_idx}/{len(files)}: {Path(filepath).name}")
            print(f"{'─'*60}")

            # Load JSON file
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)

            iteration = data.get('iteration', file_idx)
            current_step = data.get('current_step', 0)
            actions = data.get('parsed_actions', [])

            print(f"Iteration: {iteration}")
            print(f"Current step: {current_step}")
            print(f"Actions: {len(actions)}")

            # Display robot states before execution
            print("\nRobot states:")
            for robot in self.task_config.robots:
                state = self.robot.get_robot_state(robot.robot_id)
                pos = state['position']
                print(f"  {robot.name}: pos=({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}), gripper={state['gripper']:.2f}")

            # Execute each action
            for action_idx, action in enumerate(actions, 1):
                action_type = action.get('type', '').upper()
                step_done = action.get('step_done', False)

                print(f"\n  [{action_idx}/{len(actions)}] {action_type}" + (" (step_done)" if step_done else ""))

                # Check for position drift before each action (only if drift correction is enabled)
                if self.enable_drift_correction:
                    drift_info = self._check_position_drift()
                    any_drift = False
                    for robot_id, info in drift_info.items():
                        if info['needs_correction']:
                            robot_name = next((r.name for r in self.task_config.robots if r.robot_id == robot_id), f"Robot {robot_id}")
                            print(f"    ⚠️ Drift detected for {robot_name}: {info['pos_magnitude']:.4f}m")
                            any_drift = True

                    if any_drift:
                        print(f"    → Correcting drift before executing action...")
                        self._correct_position_drift(drift_info)
                        if self.visualize:
                            try:
                                self.env.render_human()
                            except AttributeError:
                                pass

                # Execute action
                if action_type in ['CAMERA_ORBIT', 'CAMERA_ZOOM']:
                    success = self.execute_camera_action(action)
                    if success:
                        camera_actions += 1
                else:
                    # Determine which robots are active in this action
                    active_agent_id = action.get('params', {}).get('agent_id')
                    if active_agent_id is None:
                        active_agent_ids = [self.task_config.robots[0].robot_id]
                    elif isinstance(active_agent_id, int):
                        active_agent_ids = [active_agent_id]
                    else:
                        active_agent_ids = list(active_agent_id)

                    # Stabilize idle robots before executing the action
                    self._stabilize_idle_robots(active_agent_ids)

                    success = self.robot.execute_action(action)
                    if success:
                        robot_actions += 1

                        # Update last known positions for active robots
                        for aid in active_agent_ids:
                            state = self.robot.get_robot_state(aid)
                            self.last_robot_positions[aid] = state['position'].copy()
                            self.last_robot_orientations[aid] = state['euler_rpy'].copy()

                        # Update expected positions and orientations after MOVE/ROTATE actions (only if drift correction is enabled)
                        if self.enable_drift_correction and action_type in ['MOVE', 'ROTATE']:
                            agent_id = action.get('params', {}).get('agent_id')
                            if agent_id is not None:
                                # Normalize agent_id to list
                                agent_ids = [agent_id] if isinstance(agent_id, int) else agent_id
                                for aid in agent_ids:
                                    self._update_expected_position(aid, action)

                    # Render visualization if enabled
                    if self.visualize:
                        try:
                            self.env.render_human()
                        except AttributeError:
                            pass

                if success:
                    total_actions += 1
                    print(f"    ✓ Executed successfully")
                else:
                    print(f"    ✗ Execution failed")

                # Delay between actions
                if self.delay > 0:
                    time.sleep(self.delay)

            # Display robot states after execution
            print("\nRobot states after:")
            for robot in self.task_config.robots:
                state = self.robot.get_robot_state(robot.robot_id)
                pos = state['position']
                print(f"  {robot.name}: pos=({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})")

            # Pause between files
            if file_idx < len(files):
                print(f"\nPress Enter to continue to next file...")
                input()

        # Final summary
        print(f"\n{'='*60}")
        print(f"Replay Complete")
        print(f"{'='*60}")
        print(f"Total files: {len(files)}")
        print(f"Total actions: {total_actions}")
        print(f"  Robot actions: {robot_actions}")
        print(f"  Camera actions: {camera_actions}")
        print(f"Idle robot stabilizations: {self.stabilization_count}")
        if self.enable_drift_correction:
            print(f"Drift corrections: {self.drift_correction_count}")

        # Display final drift status (only if drift correction is enabled)
        if self.enable_drift_correction:
            print(f"\nFinal Drift Status:")
            final_drift_info = self._check_position_drift()
            for robot_id, info in final_drift_info.items():
                robot_name = next((r.name for r in self.task_config.robots if r.robot_id == robot_id), f"Robot {robot_id}")
                status = "⚠️" if info['needs_correction'] else "✓"
                print(f"  {status} {robot_name}:")
                print(f"      Position drift: {info['pos_magnitude']:.4f}m")
                print(f"      Orientation drift: {info['ori_magnitude']:.4f} rad")
        print(f"{'='*60}\n")

    def close(self):
        """Close environment."""
        self.env.close()
        print("Environment closed")


def main():
    parser = argparse.ArgumentParser(description="Replay actions from debug JSON files")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=list_available_tasks(),
        help="Task name"
    )
    parser.add_argument(
        "--debug-dir",
        type=str,
        default="debug_images",
        help="Directory containing debug JSON files"
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        default=True,
        help="Enable real-time visualization"
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Delay between actions (seconds)"
    )
    parser.add_argument(
        "--no-visualize",
        action="store_true",
        help="Disable visualization"
    )
    parser.add_argument(
        "--enable-drift-correction",
        action="store_true",
        default=False,
        help="Enable automatic drift correction (default: disabled)"
    )

    args = parser.parse_args()

    visualize = args.visualize and not args.no_visualize

    replay = ActionReplay(
        task_name=args.task,
        debug_dir=args.debug_dir,
        visualize=visualize,
        delay=args.delay,
        enable_drift_correction=args.enable_drift_correction,
    )

    try:
        replay.replay()
    finally:
        replay.close()


if __name__ == "__main__":
    main()

