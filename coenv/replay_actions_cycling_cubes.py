# -*- coding: utf-8 -*-
"""
Replay Actions for Stack Cubes with Reset (Cycling) Task

Reads multiarm_output_iter*.json files from debug directory and replays
the actions. Handles phase transitions (stack → reset → stack → ...)
by auto-resetting robot arms between phases, matching the behavior of
vlm_workflow_cycling_cubes.py.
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


class CyclingCubesReplay:
    """Replay actions for the cycling stack cubes task with phase transitions."""

    def __init__(
        self,
        task_name: str,
        debug_dir: str = "debug_images",
        visualize: bool = True,
        delay: float = 0.5,
    ):
        self.task_name = task_name
        self.debug_dir = debug_dir
        self.visualize = visualize
        self.delay = delay

        # Get task configuration
        self.task_config = get_task_config(task_name)

        # Create environment
        print(f"\n{'='*60}")
        print(f"Cycling Cubes Replay")
        print(f"Task: {task_name}")
        print(f"Debug dir: {debug_dir}")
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

        if visualize:
            try:
                self.env.render_human()
            except AttributeError:
                pass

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
        self.camera_view = {"yaw": 0.0, "pitch": 0.6, "center": camera_center}

        # Store initial qpos for reset_robots
        self._initial_qpos = {}
        self._key_map = {}
        for rc in self.task_config.robots:
            rid = rc.robot_id
            agent = self.env.unwrapped.agent.agents[rid]
            self._initial_qpos[rid] = agent.robot.get_qpos()[0].cpu().numpy().copy()
            prefix = "panda" if rc.robot_type == "franka" else "piper"
            self._key_map[rid] = f"{prefix}-{rid}"

        # Idle robot stabilization
        self.last_robot_positions = {}
        self.last_robot_orientations = {}
        self.stabilization_count = 0
        for robot in self.task_config.robots:
            state = self.robot.get_robot_state(robot.robot_id)
            self.last_robot_positions[robot.robot_id] = state['position'].copy()
            self.last_robot_orientations[robot.robot_id] = state['euler_rpy'].copy()

        # Stats
        self.robot_actions = 0
        self.camera_actions = 0
        self.reset_count = 0

        print("Initialization complete\n")

    def _compute_camera_center(self):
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
        """Reset all robot arms to initial joint positions via PD control."""
        print(f"\n  >>> Auto-resetting robots to initial positions...")

        for _ in range(100):
            action_dict = {}
            for rc in self.task_config.robots:
                rid = rc.robot_id
                joint_qpos = self._initial_qpos[rid][:-2]  # 7 joints
                action_dict[self._key_map[rid]] = np.hstack([joint_qpos, 1.0])
            self.env.step(action_dict)

        # Sync gripper states
        for rc in self.task_config.robots:
            self.robot.gripper_states[self._key_map[rc.robot_id]] = 1.0
        for solver in self.robot.solvers.values():
            if hasattr(solver, 'gripper_state'):
                for rid in self._initial_qpos:
                    if rid < len(solver.gripper_state):
                        solver.gripper_state[rid] = 1.0

        # Update stored positions
        for rc in self.task_config.robots:
            state = self.robot.get_robot_state(rc.robot_id)
            self.last_robot_positions[rc.robot_id] = state['position'].copy()
            self.last_robot_orientations[rc.robot_id] = state['euler_rpy'].copy()

        self.reset_count += 1

        if self.visualize:
            try:
                self.env.render_human()
            except AttributeError:
                pass

        # Print post-reset states
        for rc in self.task_config.robots:
            state = self.robot.get_robot_state(rc.robot_id)
            pos = state['position']
            print(f"    {rc.name}: ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})")
        print(f"  >>> Reset complete\n")

    def _stabilize_idle_robots(self, active_robot_ids):
        """Stabilize idle robots to prevent drift."""
        active_set = set(active_robot_ids)
        idle_ids = set(self.last_robot_positions.keys()) - active_set

        for robot_id in idle_ids:
            current_state = self.robot.get_robot_state(robot_id)
            current_pos = np.array(current_state['position'])
            stored_pos = np.array(self.last_robot_positions[robot_id])

            pos_drift = current_pos - stored_pos
            if np.linalg.norm(pos_drift) > 0.001:
                self.robot.execute_action({
                    'type': 'MOVE',
                    'params': {
                        'delta_x': -float(pos_drift[0]),
                        'delta_y': -float(pos_drift[1]),
                        'delta_z': -float(pos_drift[2]),
                        'agent_id': robot_id,
                    }
                })
                self.stabilization_count += 1

            current_ori = np.array(current_state['euler_rpy'])
            stored_ori = np.array(self.last_robot_orientations[robot_id])
            ori_drift = current_ori - stored_ori
            if np.linalg.norm(ori_drift) > 0.01:
                self.robot.execute_action({
                    'type': 'ROTATE',
                    'params': {
                        'delta_roll': -float(ori_drift[0]),
                        'delta_pitch': -float(ori_drift[1]),
                        'delta_yaw': -float(ori_drift[2]),
                        'agent_id': robot_id,
                    }
                })

    def load_action_files(self):
        """Load all multiarm_output_iter*.json files sorted by iteration."""
        pattern = f"{self.debug_dir}/multiarm_output_iter*.json"
        files = glob.glob(pattern)

        if not files:
            print(f"No JSON files found matching: {pattern}")
            return []

        def extract_iter_num(filepath):
            match = re.search(r'iter(\d+)\.json', filepath)
            return int(match.group(1)) if match else 0

        files.sort(key=extract_iter_num)

        print(f"Found {len(files)} action files")
        return files

    def _detect_phase_transitions(self, all_data):
        """Detect phase transitions from JSON data.

        Detection methods (in priority order):
        1. Explicit: cycle_phase or cycle_count changes between consecutive files
        2. Fallback: current_step resets to 0 while previous file had step > 0
           AND the previous file's last action had step_done=true

        Returns a set of indices where a reset should be performed BEFORE
        executing that file's actions.
        """
        reset_before = set()
        has_phase_field = any('cycle_phase' in d for d in all_data)

        for i in range(1, len(all_data)):
            prev = all_data[i - 1]
            curr = all_data[i]

            if has_phase_field:
                # Method 1: explicit phase/cycle fields
                prev_phase = prev.get('cycle_phase', 'stack')
                curr_phase = curr.get('cycle_phase', 'stack')
                prev_cycle = prev.get('cycle_count', 0)
                curr_cycle = curr.get('cycle_count', 0)

                if prev_phase != curr_phase or prev_cycle != curr_cycle:
                    reset_before.add(i)
            else:
                # Method 2: fallback — detect step reset to 0
                prev_step = prev.get('current_step', 0)
                curr_step = curr.get('current_step', 0)

                if curr_step == 0 and prev_step > 0:
                    # Check if previous file's last action had step_done=true
                    prev_actions = prev.get('parsed_actions', [])
                    if prev_actions and prev_actions[-1].get('step_done', False):
                        reset_before.add(i)

        return reset_before

    def replay(self):
        """Replay all actions with phase transition support."""
        files = self.load_action_files()
        if not files:
            print("No files to replay!")
            return

        # Load all data first to detect phase transitions
        all_data = []
        for filepath in files:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            data['_filepath'] = filepath
            all_data.append(data)

        # Detect where phase transitions (resets) should happen
        reset_before = self._detect_phase_transitions(all_data)

        if reset_before:
            print(f"Phase transitions detected at file indices: {sorted(reset_before)}")
        else:
            print("No phase transitions detected (single phase run)")

        print(f"\n{'='*60}")
        print(f"Starting Cycling Cubes Replay")
        print(f"Total files: {len(files)}")
        print(f"{'='*60}\n")

        total_actions = 0

        for file_idx, data in enumerate(all_data):
            filepath = data['_filepath']
            iteration = data.get('iteration', file_idx + 1)
            current_step = data.get('current_step', 0)
            cycle_phase = data.get('cycle_phase', 'stack')
            cycle_count = data.get('cycle_count', 0)
            actions = data.get('parsed_actions', [])

            # Check if we need a phase transition reset before this file
            if file_idx in reset_before:
                prev_phase = all_data[file_idx - 1].get('cycle_phase', 'stack')
                print(f"\n{'='*60}")
                print(f"PHASE TRANSITION: {prev_phase} -> {cycle_phase} (cycle {cycle_count + 1})")
                print(f"{'='*60}")
                self._reset_robots()

            print(f"\n{'─'*60}")
            print(f"File {file_idx + 1}/{len(all_data)}: {Path(filepath).name}")
            print(f"  Iter: {iteration} | Step: {current_step} | Phase: {cycle_phase} | Cycle: {cycle_count + 1}")
            print(f"  Actions: {len(actions)}")

            # Display robot states
            for robot in self.task_config.robots:
                state = self.robot.get_robot_state(robot.robot_id)
                pos = state['position']
                print(f"  {robot.name}: ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}), gripper={state['gripper']:.2f}")

            # Execute actions
            for action_idx, action in enumerate(actions, 1):
                action_type = action.get('type', '').upper()
                step_done = action.get('step_done', False)

                print(f"    [{action_idx}/{len(actions)}] {action_type}" +
                      (" (step_done)" if step_done else ""))

                if action_type in ['CAMERA_ORBIT', 'CAMERA_ZOOM']:
                    params = action.get('params', {})
                    if action_type == 'CAMERA_ORBIT':
                        self.camera_view['yaw'] = params.get('yaw', self.camera_view['yaw'])
                        self.camera_view['pitch'] = params.get('pitch', self.camera_view['pitch'])
                    self.camera_actions += 1
                    total_actions += 1
                    continue

                # Determine active robots
                active_agent_id = action.get('params', {}).get('agent_id')
                if active_agent_id is None:
                    active_agent_ids = [self.task_config.robots[0].robot_id]
                elif isinstance(active_agent_id, int):
                    active_agent_ids = [active_agent_id]
                else:
                    active_agent_ids = list(active_agent_id)

                # Stabilize idle robots
                self._stabilize_idle_robots(active_agent_ids)

                # Execute
                success = self.robot.execute_action(action)
                if success:
                    self.robot_actions += 1
                    total_actions += 1

                    # Update stored positions for active robots
                    for aid in active_agent_ids:
                        state = self.robot.get_robot_state(aid)
                        self.last_robot_positions[aid] = state['position'].copy()
                        self.last_robot_orientations[aid] = state['euler_rpy'].copy()

                    print(f"      ✓ OK")
                else:
                    print(f"      ✗ Failed")

                # Render
                if self.visualize:
                    try:
                        self.env.render_human()
                    except AttributeError:
                        pass

                if self.delay > 0:
                    time.sleep(self.delay)

            # Pause between files
            if file_idx < len(all_data) - 1:
                input(f"\n  Press Enter to continue...")

        # Final summary
        print(f"\n{'='*60}")
        print(f"Replay Complete")
        print(f"{'='*60}")
        print(f"Files: {len(all_data)}")
        print(f"Actions: {total_actions} (robot: {self.robot_actions}, camera: {self.camera_actions})")
        print(f"Phase resets: {self.reset_count}")
        print(f"Idle stabilizations: {self.stabilization_count}")

        # Final states
        print(f"\nFinal robot states:")
        for robot in self.task_config.robots:
            state = self.robot.get_robot_state(robot.robot_id)
            pos = state['position']
            print(f"  {robot.name}: ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})")

        print(f"\nFinal object states:")
        for obj in self.task_config.objects:
            state = self.robot.get_object_state(obj.attr_name)
            if state:
                pos = state['position']
                print(f"  {obj.name}: ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})")

    def close(self):
        self.env.close()
        print("Environment closed")


def main():
    parser = argparse.ArgumentParser(description="Replay cycling cubes actions with phase transitions")
    parser.add_argument("--task", type=str, default="dual_franka_stack_cubes_with_reset_vlm",
                        help="Task name (default: dual_franka_stack_cubes_with_reset_vlm)")
    parser.add_argument("--debug-dir", type=str, default="debug_images",
                        help="Debug directory with JSON files")
    parser.add_argument("--no-visualize", action="store_true",
                        help="Disable visualization")
    parser.add_argument("--delay", type=float, default=0.5,
                        help="Delay between actions (seconds)")

    args = parser.parse_args()

    replay = CyclingCubesReplay(
        task_name=args.task,
        debug_dir=args.debug_dir,
        visualize=not args.no_visualize,
        delay=args.delay,
    )

    try:
        replay.replay()
    finally:
        replay.close()


if __name__ == "__main__":
    main()
