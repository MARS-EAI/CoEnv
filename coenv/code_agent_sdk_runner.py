# -*- coding: utf-8 -*-
"""
Simulation Bridge for Claude Code Agent SDK workflow.

Runs inside the `robofactory` conda environment.  Accepts a task name and a
Python code file, creates the Gymnasium env, executes the code via CodeExecutor,
saves checkpoint images / state data, and writes a summary.json that the
Claude Code agent reads to decide next steps.

Usage:
    conda run -n coenv python coenv/code_agent_sdk_runner.py \
        --task dual_franka_grasp_ball \
        --code-file workspace/code.py \
        --output-dir workspace/round_1 \
        --timeout 180
"""

import os
import sys
import io
import json
import time
import argparse
import traceback

import numpy as np
import gymnasium as gym

# Register custom environments
import tasks  # noqa: F401

from tools import CameraController, save_debug_image
from tools.task_configs import get_task_config, list_available_tasks
from tools.robot_tools import MultiArmRobotController
from code_agent_executor import CodeExecutor, CheckpointData


# ---------------------------------------------------------------------------
# JSON helper
# ---------------------------------------------------------------------------

class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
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


def _save_json(data, filepath):
    """Write *data* as pretty JSON to *filepath*."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)


# ---------------------------------------------------------------------------
# Checkpoint saving
# ---------------------------------------------------------------------------

def _save_checkpoint_data(cp: CheckpointData, cp_dir: str):
    """Persist one checkpoint: images as PNG, states as JSON."""
    os.makedirs(cp_dir, exist_ok=True)

    # Save images
    for label, img in cp.images.items():
        save_debug_image(img, os.path.join(cp_dir, f"{label}.png"))

    # Save states
    _save_json(
        {
            "name": cp.name,
            "checkpoint_type": cp.checkpoint_type,
            "notes": cp.notes,
            "timestamp": cp.timestamp,
            "robot_states": cp.robot_states,
            "object_states": cp.object_states,
        },
        os.path.join(cp_dir, "states.json"),
    )


# ---------------------------------------------------------------------------
# Initial scene capture
# ---------------------------------------------------------------------------

def _capture_initial_scene(camera, robot, task_config, output_dir):
    """Capture front/top/side views and save initial state."""
    init_dir = os.path.join(output_dir, "initial_state")
    os.makedirs(init_dir, exist_ok=True)

    # Compute camera centre from objects
    positions = []
    for oc in task_config.objects:
        state = robot.get_object_state(oc.attr_name)
        if state:
            positions.append(state["position"])
    center = np.mean(positions, axis=0).tolist() if positions else [0.3, 0.3, 0.1]

    for view_name, yaw, pitch in [("front", 0.0, 0.6), ("top", 0.0, 1.2), ("side", 1.57, 0.6)]:
        try:
            img = camera.orbit(yaw=yaw, pitch=pitch, center=center)
            save_debug_image(img, os.path.join(init_dir, f"{view_name}.png"))
        except Exception as e:
            print(f"[Runner] Warning: failed to capture {view_name} view: {e}")

    # Save states
    _save_json(
        {
            "robot_states": robot.get_all_robot_states(),
            "object_states": robot.get_all_object_states(),
        },
        os.path.join(init_dir, "states.json"),
    )


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run(args):
    # Resolve user-facing paths to absolute BEFORE chdir, so relative paths
    # from the caller's CWD (repo root) are preserved.
    args.output_dir = os.path.abspath(args.output_dir)
    args.code_file = os.path.abspath(args.code_file)

    # CRITICAL: chdir to the script's directory so that relative paths
    # in TaskConfig (e.g. "configs/table/xxx.yaml") resolve correctly.
    # The caller (claude -p) may have a different CWD (repo root).
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    task_config = get_task_config(args.task)
    print(f"[Runner] Task: {args.task}  Env: {task_config.env_id}")

    # ---- Create environment ------------------------------------------------
    env = gym.make(
        task_config.env_id,
        num_envs=1,
        obs_mode="state",
        control_mode="pd_joint_pos",
        render_mode="human" if args.visualize else "rgb_array",
        config=task_config.config_path,
    )
    obs, info = env.reset()
    print(f"[Runner] Environment created and reset")

    if args.visualize:
        try:
            env.render_human()
        except Exception:
            pass

    # ---- Controllers -------------------------------------------------------
    robot = MultiArmRobotController(env, task_config, visualize=args.visualize)
    camera = CameraController(env=env, width=1920, height=1080, fov=1.0, initial_radius=1.6, debug=False)
    executor = CodeExecutor(env, robot, camera, task_config)
    print("[Runner] Controllers initialized")

    # ---- Output directory --------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- Capture initial scene ---------------------------------------------
    _capture_initial_scene(camera, robot, task_config, args.output_dir)
    print(f"[Runner] Initial scene saved to {args.output_dir}/initial_state/")

    # ---- Read code file ----------------------------------------------------
    if not os.path.isfile(args.code_file):
        # No code file yet – write summary indicating that and exit
        _save_json(
            {
                "task": args.task,
                "num_checkpoints": 0,
                "checkpoints": [],
                "has_error": True,
                "error_message": f"Code file not found: {args.code_file}",
                "execution_time_seconds": 0,
                "initial_state_images": [
                    "initial_state/front.png",
                    "initial_state/top.png",
                    "initial_state/side.png",
                ],
                "final_robot_states": robot.get_all_robot_states(),
                "final_object_states": robot.get_all_object_states(),
            },
            os.path.join(args.output_dir, "summary.json"),
        )
        env.close()
        return

    with open(args.code_file, "r", encoding="utf-8") as f:
        code = f.read()

    print(f"[Runner] Loaded code from {args.code_file} ({len(code.splitlines())} lines)")

    # ---- Execute (with stdout capture) --------------------------------------
    t0 = time.time()
    has_error = False
    error_message = None
    captured_stdout = ""

    # Capture print() output from the executed code so the agent can read it
    old_stdout = sys.stdout
    capture_buf = io.StringIO()
    sys.stdout = capture_buf

    try:
        checkpoints = executor.execute(code, timeout_seconds=args.timeout)
    except Exception as e:
        checkpoints = []
        has_error = True
        error_message = f"Runner-level exception: {e}\n{traceback.format_exc()}"
    finally:
        sys.stdout = old_stdout
        captured_stdout = capture_buf.getvalue()

    elapsed = time.time() - t0
    print(f"[Runner] Execution finished in {elapsed:.1f}s, {len(checkpoints)} checkpoints")

    # Save captured stdout
    if captured_stdout:
        stdout_path = os.path.join(args.output_dir, "execution_stdout.txt")
        with open(stdout_path, "w", encoding="utf-8") as f:
            f.write(captured_stdout)

    # ---- Check for error checkpoints --------------------------------------
    if not has_error:
        for cp in checkpoints:
            if cp.name in ("EXECUTION_ERROR", "TIMEOUT_ERROR"):
                has_error = True
                error_message = cp.notes
                break

    # ---- Save checkpoints --------------------------------------------------
    cp_dir_root = os.path.join(args.output_dir, "checkpoints")
    checkpoint_details = []
    for cp in checkpoints:
        cp_sub = os.path.join(cp_dir_root, cp.name)
        _save_checkpoint_data(cp, cp_sub)
        # Collect image file paths so the agent knows what to read
        image_files = [f"checkpoints/{cp.name}/{label}.png" for label in cp.images]
        checkpoint_details.append({
            "name": cp.name,
            "type": cp.checkpoint_type,
            "notes": cp.notes,
            "image_files": image_files,
        })

    # ---- Write summary.json ------------------------------------------------
    final_robot_states = robot.get_all_robot_states()
    final_object_states = robot.get_all_object_states()

    summary = {
        "task": args.task,
        "num_checkpoints": len(checkpoints),
        "checkpoints": checkpoint_details,
        "has_error": has_error,
        "error_message": error_message,
        "execution_time_seconds": round(elapsed, 2),
        "initial_state_images": [
            "initial_state/front.png",
            "initial_state/top.png",
            "initial_state/side.png",
        ],
        "final_robot_states": final_robot_states,
        "final_object_states": final_object_states,
    }
    _save_json(summary, os.path.join(args.output_dir, "summary.json"))
    print(f"[Runner] Summary written to {args.output_dir}/summary.json")

    # ---- Cleanup -----------------------------------------------------------
    env.close()
    print("[Runner] Done")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Simulation bridge for Claude Code Agent SDK workflow",
    )
    parser.add_argument(
        "--task", type=str, required=True,
        choices=list_available_tasks(),
        help="Task name from TASK_CONFIGS",
    )
    parser.add_argument("--code-file", type=str, required=True, help="Path to Python code file to execute")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for output files")
    parser.add_argument("--timeout", type=int, default=180, help="Execution timeout in seconds (default: 180)")
    parser.add_argument("--visualize", action="store_true", help="Enable GUI visualisation")

    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
