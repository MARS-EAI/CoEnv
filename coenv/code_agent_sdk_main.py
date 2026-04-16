# -*- coding: utf-8 -*-
"""
Claude Code Agent SDK launcher for multi-arm robot manipulation tasks.

Builds a detailed system prompt (with code templates and API reference),
then invokes `claude -p` in headless mode.  The Claude Code agent can:
  - Read source files (robot_tools.py, task_configs.py, etc.) to learn the API
  - Write manipulation code
  - Run the simulation via code_agent_sdk_runner.py
  - Read checkpoint images and summary.json to evaluate results
  - Iteratively refine the code

Usage:
    python coenv/code_agent_sdk_main.py \
        --task dual_franka_grasp_ball \
        --model sonnet \
        --max-rounds 10 \
        --output-dir claude_agent_runs/grasp_ball
"""

import json
import os
import sys
import argparse
import subprocess
import textwrap

# Import task_configs — the single source of truth for task info.
# task_configs.py only uses stdlib (dataclasses, typing), so this always works.
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from tools.task_configs import get_task_config, list_available_tasks, TASK_CONFIGS


# ---------------------------------------------------------------------------
# Helper: build task info section for prompt
# ---------------------------------------------------------------------------

def _build_task_info(task_name: str) -> str:
    """Return a formatted task description block from task_configs.py (single source of truth)."""
    if task_name not in TASK_CONFIGS:
        available = ", ".join(sorted(TASK_CONFIGS.keys()))
        raise ValueError(f"Unknown task '{task_name}'. Available: {available}")

    tc = get_task_config(task_name)
    robots_text = "\n".join(
        f"  - {r.name} (id={r.robot_id}, type={r.robot_type}): {r.role}"
        for r in tc.robots
    )
    objects_text = "\n".join(
        f"  - {o.name} (attr_name=\"{o.attr_name}\"): {o.description}  "
        f"size=[{o.size_x:.3f}, {o.size_y:.3f}, {o.size_z:.3f}]m"
        for o in tc.objects
    )
    hints_text = "\n".join(f"  - {h}" for h in tc.operational_hints) if tc.operational_hints else "  (none)"
    return (
        f"Task: {tc.task_name}\n"
        f"Description: {tc.task_description}\n"
        f"Success criteria: {tc.success_criteria}\n"
        f"\n"
        f"Robots:\n"
        f"{robots_text}\n"
        f"\n"
        f"Objects:\n"
        f"{objects_text}\n"
        f"\n"
        f"Operational hints:\n"
        f"{hints_text}\n"
    )


# ---------------------------------------------------------------------------
# Code templates
# ---------------------------------------------------------------------------

_CODE_TEMPLATE_DUAL_FRANKA = textwrap.dedent("""\
    # === Code Template: Dual Franka ===
    # Available in namespace: robot, task_config, checkpoint, np, time, print
    # NOTE: Each robot arm has multiple links (~0.3-0.4m total). TCP position alone does NOT
    # represent the full arm footprint — the arm body sweeps the region between base and TCP.
    # Between sequential arm phases, retreat the finished arm toward its base side to clear workspace.

    # 1. Read current state (ALWAYS do this — never hardcode positions)
    r0 = robot.get_robot_state(0)
    r1 = robot.get_robot_state(1)
    objects = robot.get_all_object_states()
    print("Robot 0:", r0)
    print("Robot 1:", r1)
    print("Objects:", objects)

    # 2. Open grippers
    robot.execute_action({"type": "RELEASE", "params": {"agent_id": [0, 1]}})

    # 3. Rotate grippers to face each other (use yaw to control facing direction)
    robot.execute_action({"type": "ROTATE", "params": {
        "delta_yaw": [1.57, -1.57],
        "delta_pitch": [0.39, 0.39],
        "agent_id": [0, 1]
    }})

    # 4. Re-read state after rotation
    r0 = robot.get_robot_state(0)
    r1 = robot.get_robot_state(1)

    # 5. Compute target positions relative to object
    # obj_pos = np.array(objects["<OBJECT_ATTR>"]["position"])
    # target_0 = obj_pos + np.array([OFFSET_X, OFFSET_Y, OFFSET_Z])
    # delta_0 = target_0 - np.array(r0["position"])

    # 6. Move to target
    # robot.execute_action({"type": "MOVE", "params": {
    #     "delta_x": [float(delta_0[0]), float(delta_1[0])],
    #     "delta_y": [float(delta_0[1]), float(delta_1[1])],
    #     "delta_z": [float(delta_0[2]), float(delta_1[2])],
    #     "agent_id": [0, 1]
    # }})

    # 7. Checkpoint
    # checkpoint("pre_grasp", checkpoint_type="grasp",
    #            notes="Verify alignment before grasp")

    # 8. Grasp (Franka target_width=-0.6)
    # robot.execute_action({"type": "GRASP", "params": {"target_width": -0.6, "agent_id": [0, 1]}})

    # 9. Lift
    # robot.execute_action({"type": "MOVE", "params": {"delta_z": 0.2, "agent_id": [0, 1]}})

    # 10. Final checkpoint
    # checkpoint("post_lift", checkpoint_type="lift", notes="Verify object lifted off table")
""")

_CODE_TEMPLATE_THREE_ARM = textwrap.dedent("""\
    # === Code Template: Three-Arm (2 Piper + 1 Franka) ===
    # Available in namespace: robot, task_config, checkpoint, np, time, print
    # NOTE: Each robot arm has multiple links (~0.3-0.4m total). TCP position alone does NOT
    # represent the full arm footprint — the arm body sweeps the region between base and TCP.
    # Between sequential arm phases, retreat the finished arm toward its base side to clear workspace.

    # 1. Read current state
    r0 = robot.get_robot_state(0)  # Piper-0
    r1 = robot.get_robot_state(1)  # Piper-1
    r2 = robot.get_robot_state(2)  # Franka
    objects = robot.get_all_object_states()
    print("Piper-0:", r0)
    print("Piper-1:", r1)
    print("Franka:", r2)
    print("Objects:", objects)

    # 2. Open all grippers
    robot.execute_action({"type": "RELEASE", "params": {"agent_id": 0}})
    robot.execute_action({"type": "RELEASE", "params": {"agent_id": 1}})
    robot.execute_action({"type": "RELEASE", "params": {"agent_id": 2}})

    # 3. Move each robot to its target (compute deltas from current position)
    # For Piper: GRASP target_width = -0.8
    # For Franka: GRASP target_width = -0.6

    # 4. Grasp example (single robot)
    # robot.execute_action({"type": "GRASP", "params": {"target_width": -0.8, "agent_id": 0}})

    # 5. Move example (single robot)
    # robot.execute_action({"type": "MOVE", "params": {
    #     "delta_x": 0.05, "delta_y": 0.0, "delta_z": 0.1, "agent_id": 0
    # }})

    # 6. Checkpoint
    # checkpoint("step_name", checkpoint_type="generic",
    #            notes="Describe what to verify here")
""")


def _get_code_template(task_name: str) -> str:
    if task_name.startswith("clean_box") or task_name.startswith("place_chicken"):
        return _CODE_TEMPLATE_THREE_ARM
    return _CODE_TEMPLATE_DUAL_FRANKA


# ---------------------------------------------------------------------------
# System prompt builder
# ---------------------------------------------------------------------------

def build_system_prompt(
    task_name: str,
    workspace_dir: str,
    code_file: str,
    runner_cmd: str,
    max_rounds: int,
) -> str:
    """Construct the system prompt that guides the Claude Code agent."""

    task_info = _build_task_info(task_name)
    code_template = _get_code_template(task_name)

    return textwrap.dedent(f"""\
You are a robot manipulation expert. Your job is to write and iteratively
refine Python code that controls multi-arm robots in a physics simulation
to complete a manipulation task.

# ================================================================
# TASK INFORMATION
# ================================================================
{task_info}

# ================================================================
# API REFERENCE
# ================================================================

## State Queries
robot.get_robot_state(robot_id: int) -> dict
  Returns: {{"robot_id": int, "position": [x,y,z], "orientation": [qw,qx,qy,qz],
            "euler_rpy": [roll,pitch,yaw], "gripper": float}}
  - position: TCP fingertip in world coordinates (meters)
  - gripper: 1.0 = open, -1.0 = fully closed

robot.get_all_robot_states() -> Dict[int, dict]
robot.get_object_state(attr_name: str) -> dict   # Returns {{"name", "position", "orientation"}}
robot.get_all_object_states() -> Dict[str, dict]
## task_config Fields (accessible in code)
task_config.robots  — list of RobotConfig, each has: .robot_id, .robot_type ("franka"/"piper"), .name, .role
task_config.objects — list of ObjectConfig, each has: .attr_name, .name, .size_x, .size_y, .size_z, .description

## Action Execution
robot.execute_action(action: dict) -> bool
  Action format: {{"type": "ACTION_TYPE", "params": {{...}}}}

  MOVE:    {{"type": "MOVE", "params": {{"delta_x": float, "delta_y": float, "delta_z": float, "agent_id": int|list}}}}
  ROTATE:  {{"type": "ROTATE", "params": {{"delta_yaw": float, "delta_pitch": float, "delta_roll": float, "agent_id": int|list}}}}
  GRASP:   {{"type": "GRASP", "params": {{"target_width": float, "agent_id": int|list}}}}
           target_width: -0.6 for Franka, -0.8 for Piper
  RELEASE: {{"type": "RELEASE", "params": {{"agent_id": int|list}}}}

  Multi-robot: pass agent_id as list for synchronized actions.
  Parameters can be scalars (broadcast to all) or lists (per-robot).
  Example: {{"delta_x": [0.1, -0.1], "agent_id": [0, 1]}}

## Checkpoint (captures images + state for you to review)
checkpoint(name: str, checkpoint_type: str = "generic", notes: str = "",
           suggested_views: list = None)
  - checkpoint_type: "grasp", "lift", "handover", "place", "generic"
  - suggested_views: list of {{"yaw": float, "pitch": float, "label": str}}

## Auto-Generated Checkpoints (created by the runner, NOT by your code)
  - `final_state`      — always created at the end of every run (success or not)
  - `EXECUTION_ERROR`  — created when your code throws an unhandled exception;
                         the `notes` field contains the full traceback
  - `TIMEOUT_ERROR`    — created when execution exceeds the timeout limit

## Coordinate System
X: +right / -left  |  Y: +away / -toward camera  |  Z: +up / -down
Table surface: z ~ 0

## Gripper Specs
- Franka: max opening ~0.08m, finger length ~0.05m
- Piper: max opening ~0.06m, finger length ~0.04m
- Reported position is FINGERTIP, not palm. Fingers extend UPWARD from fingertip.

## Robot Workspace & Reach Limits
- **Franka**: max reach ~0.855m from base. At large XY distances (>0.5m from base),
  Z reach is severely limited — the arm cannot go below z≈0.15-0.20m.
- **Piper**: max reach ~0.3m from base. Cannot raise above initial height.
- ⚠️ CRITICAL: MOVE to an unreachable target does NOT return an error — the arm
  silently stops at the closest reachable point. You MUST print diagnostic info
  after critical MOVEs to detect this (see Diagnostic Printing below).
- If an arm can't reach down far enough at the current XY distance, move closer
  in XY first (reduce distance from base), then retry the downward motion.

## Diagnostic Printing
Add these prints to your code at key moments — they are essential for identifying
problems during post-run analysis:
- **After critical MOVE**: print target position vs actual position (from get_robot_state).
  A large gap means the arm hit joint limits and didn't reach the target.
  ```python
  # Example: after a MOVE
  state = robot.get_robot_state(0)
  print(f"TARGET: {{target_pos}}, ACTUAL: {{state['position']}}, GAP: {{np.linalg.norm(np.array(target_pos) - np.array(state['position'])):.4f}}")
  ```
- **After GRASP + LIFT**: print object position before and after. If z didn't change,
  the grasp missed.
  ```python
  # Example: after GRASP then LIFT
  obj_after = robot.get_object_state("object_name")
  print(f"Object z before lift: {{obj_z_before:.4f}}, after: {{obj_after['position'][2]:.4f}}")
  ```
- These prints help you identify problems in post-run analysis for the next round.

## Orientation
- ROTATE uses DELTA values added to the current orientation, not absolute targets.
- CRITICAL: Read current pitch/yaw from state data (euler_rpy), not from visual estimates.
- pitch: tilts gripper UP/DOWN
  - pitch ≈ 0 → gripper pointing VERTICALLY DOWNWARD (top-down grasp)
  - pitch ≈ ±1.57 → gripper HORIZONTAL
- roll: rotates around gripper's own axis (rarely needed)

**Yaw → finger closing direction (at pitch≈0, top-down grasp):**
  - yaw = 0 → fingers close along **Y-axis**
  - yaw = ±π/2 (±1.57) → fingers close along **X-axis**
  - Choose yaw so fingers close along the object's narrowest dimension — **but only
    if the object is too wide along other axes to fit in the gripper opening.** If ALL
    graspable dimensions fit within the gripper opening, the current yaw may already
    be adequate — avoid large rotations (>0.5 rad) that risk joint limits.
    Example: object is 0.04m in X, 0.5m in Y → must use yaw=±π/2 so fingers close along X.
    Counter-example: object is 0.03m in X, 0.08m in Y → both fit in gripper, no rotation needed.

**Yaw → gripper facing direction (at pitch≈±1.57, horizontal grasp):**
  - yaw = 0 → faces +X (right)
  - yaw = π (3.14) → faces -X (left)
  - yaw = +π/2 (1.57) → faces +Y (forward / away)
  - yaw = -π/2 (-1.57) → faces -Y (backward / toward base)

**Multi-arm opposing approach:**
  - Two arms from opposite sides need OPPOSITE delta_yaw so they face each other.
  - Arm on +X side → delta_yaw=+π/2 to face -X; arm on -X side → delta_yaw=-π/2 to face +X.

**⚠️ MOVE can cause orientation drift!**
  - After a MOVE (especially large ones), the gripper's pitch/yaw may shift from the planned values.
  - ALWAYS re-read euler_rpy from get_robot_state() after MOVE and before GRASP.
  - If orientation drifted (error > 0.1 rad), apply a corrective ROTATE before grasping.

- TIP: If unsure how orientation works, write a small test script to try
  different ROTATE values and observe the results via checkpoint images.

## Grasp Strategy (by object shape)
⚠️ CRITICAL: Before planning any grasp, analyze EACH object INDEPENDENTLY:
  - What is its shape? (box, cylinder, sphere, flat item, etc.)
  - What are its dimensions? Which dimension fits the gripper opening?
  - Choose the grasp strategy based on the object's geometry, NOT by copying from other objects.

**Upright cylinder/bottle (tall, standing vertically):**
  - If diameter fits gripper opening → **horizontal-gripper grasp (pitch≈±1.57) is often good**
    — rotate gripper to horizontal so fingers close around the cylinder body.
    This provides a stable hold and easy inter-arm transfer.
    Two arms can grip at different heights on the cylinder.
  - ⚠️ CAVEAT: horizontal grasp severely limits downward reach. At large XY distances
    from the robot base (>0.5m), the arm may not reach low enough for a horizontal grasp.
    In that case: use a top-down or angled approach, or move the gripper closer in XY first.
  - Approach: move gripper ABOVE the cylinder first (safe Z), then LOWER to grasp height.
    The cylinder enters between the horizontal fingers from above.
  - Fingertip must go PAST object center by ~0.02-0.03m along the gripper facing direction
    so the object sits between the fingers, not at the tip.
  - If the cylinder is short/squat (height ≤ finger length) → TOP-DOWN (pitch≈0) may work.

**Flat/lying object:**
  - If object height ≤ finger length (Franka ≤0.05m, Piper ≤0.04m)
    → **TOP-DOWN (pitch≈0) is PREFERRED** — simpler, fewer collision risks
  - Fingertip xy ≈ object center xy
  - LOWER fingertip z to object CENTER height or slightly below
  - Fingers extend UPWARD from fingertip and surround the object from above
  - For low-profile objects (height < finger length): target fingertip z ≈ 0.01m
    (fingers extend upward ~0.04-0.05m from fingertip, covering the full object)
  - If object height > finger length → horizontal-gripper grasp (pitch≈±1.57)

**Cube/box:**
  - TOP-DOWN (pitch≈0) preferred, especially for multi-robot tasks.

**Cooperative Multi-Arm Grasp (object too large for one gripper):**
  - Arms approach from OPPOSITE sides with opposite delta_yaw
  - Press grippers INTO the object surface from both sides
  - Lift simultaneously

**For successful grasp, object must be BETWEEN the two fingers:**
  - Top-down (pitch≈0): fingertip xy ≈ object center xy, lower z to object center or below.
  - Horizontal (pitch≈±1.57): fingertip must go PAST object center by ~0.02-0.03m along facing dir.
  - Keep z > 0.05m for horizontal grasps to avoid table collision.

IMPORTANT: When approaching an object, do NOT move the gripper directly INTO the
object along the facing direction — this pushes the object away. Instead, position
the gripper so the object is BETWEEN the fingers before closing.

## Edge-Grasp Positioning
When grasping near the ends/edges of a long object (e.g., each Piper holds one end of a box):
- Do NOT grasp at the absolute extremes — leave a safety margin of ~10% of object length inward.
- Example: object length=0.5m along Y → grasp at y ≈ ±0.20m (not ±0.25m), leaving ~0.05m from each edge.
- This prevents slipping off the edge and ensures a stable grip.

## Multi-Arm Collision Avoidance (CRITICAL for multi-robot tasks)
Think through collision risks in your code before they happen:

**ARM BODY ≠ TCP**: A robot arm is NOT just its fingertip — it has multiple rigid links
(~0.3-0.4m total length) stretching from its base to the TCP. When the TCP reaches across
the workspace, the arm's elbow, forearm, and wrist sweep through the entire intermediate
region between the base and TCP. You MUST reason about this full swept volume, not just
the TCP point.

**Silent collision**: Collisions in simulation produce NO errors or warnings. When arms
collide, they silently push each other off-course by ~10-15cm, causing large positioning
errors and cascading grasp failures. You will NOT know a collision happened unless you
compare expected vs actual positions.

**Retreat principle**: When an arm finishes its task and another arm needs to work in shared
space, the finished arm must move its TCP back TOWARD ITS OWN BASE SIDE — not just upward.
Moving only upward leaves the elbow/forearm spanning across the workspace at lower heights,
still blocking the other arm. Retreating toward the base collapses all arm links back into
the base region, fully clearing the shared workspace.

**Clearance thresholds**:
1. **Vertical clearance**: ensure ≥0.05m z-gap between all active arms at all times.
   - If an arm needs to reach its final operating height later, move it there IMMEDIATELY after
     grasping — do NOT pause at an intermediate height.
2. **Lateral clearance**: when one arm sweeps in XY while others are stationary, ensure
   ≥0.08m center-to-center gap. If insufficient, shrink the sweep range.
3. Complete upward lifts BEFORE starting any lateral sweeps.
4. **Temporal sequencing**: when two arms work in overlapping regions on SEPARATE objects,
   complete one arm's phase (including retreat) before starting the next arm's phase.
   **Exception — handoff/transfer**: when passing an object between arms, both arms MUST
   hold the object simultaneously during the transfer window. The receiver grasps first
   (at a different height), then the passer releases.
5. For tasks where a tool arm operates above a lifted workpiece (e.g., brush cleaning):
   - Lift the tool arm to its FINAL operating height immediately after grasping the tool.
   - Only THEN let other arms lift the workpiece — this guarantees vertical clearance.

## Common Mistakes to Avoid
- ❌ Same yaw for all objects — analyze each object's geometry INDEPENDENTLY.
- ❌ Horizontal-gripper grasp for flat objects that fit in fingers — use top-down instead.
- ❌ Re-applying ROTATE when already at target orientation — check current euler_rpy first!
- ❌ Large delta_pitch (|delta| > π/2) in one step — risk joint limits; split into two steps.
- ❌ Moving gripper directly INTO object along facing direction — position object BETWEEN fingers first.
- ❌ Forgetting to re-read robot state AFTER ROTATE before computing MOVE deltas.
- ❌ Horizontal gripper: stopping at object center — must overshoot by ~0.02–0.03m along facing dir.
- ❌ Hardcoding absolute positions — ALWAYS compute deltas from current state at runtime.
- ❌ Missing checkpoints — always capture pre-grasp and post-lift states for post-run review.
- ❌ Assuming MOVE always reaches the target — print target vs actual position to catch failures.
- ❌ Not printing object position after GRASP+LIFT to verify the grasp actually succeeded.
- ❌ Retrying the same unreachable target with a different orientation — reduce XY distance instead.
- ❌ Retracting a finished arm only upward — arm body (elbow/forearm) still blocks workspace at lower heights. Retreat toward the arm's own base side to collapse all links out of shared space.
- ❌ Checking only TCP positions for collision safety — the arm body extends far beyond the TCP toward the base, sweeping through the entire region in between.

## Available in code namespace
robot, task_config, checkpoint, np (numpy), time, print

# ================================================================
# CODE RULES (MUST follow)
# ================================================================
1. ALWAYS read current state before computing deltas. NEVER hardcode positions.
2. Call checkpoint() at critical moments: before grasp, after grasp, after lift, etc.
3. Use descriptive checkpoint names and notes explaining what to verify.
4. If execute_action returns False, print a warning and continue.
5. Code must work for ANY initial state — compute all relative to current positions.
6. Use numpy (np) for vector math.
7. For multi-robot synchronized actions, pass agent_id as a list.
8. Pass suggested_views to checkpoint() for best review angles.

# ================================================================
# CODE TEMPLATE
# ================================================================
Use this as a starting point. Fill in the commented-out sections with
actual logic for this specific task.

```python
{code_template}
```

# ================================================================
# WORKFLOW
# ================================================================

### Step 1: Understand the API
The API REFERENCE section above is the complete guide — it contains all methods, actions,
parameters, and behavior you need. Do NOT read source files (robot_tools.py,
task_configs.py, etc.) — the prompt already has everything.

### Step 2: Make a Plan
Before writing the full task code, think through your approach and save a brief plan to
{workspace_dir}/plan.md. No required format — write whatever helps you reason:
  - Grasp strategy for each object (approach direction, gripper orientation, which yaw)
    Key rule: arm on +X side → delta_yaw=+π/2 to face -X; arm on -X side → delta_yaw=-π/2 to face +X
  - Action sequence and multi-arm coordination
  - Potential collision risks

You may also run small exploration scripts at any time to verify assumptions:
  {runner_cmd} --code-file {workspace_dir}/test.py --output-dir {workspace_dir}/test_1
Exploration runs (any directory that is NOT round_N) do NOT count toward the {max_rounds} limit.

### Step 3: Write Code and Run
Write the full manipulation code to {code_file}.

IMPORTANT: Code runs to completion in one shot — there is NO real-time visual feedback
during execution. checkpoint() captures images for post-run review only. Make all
decisions numerically in code (read state data, compute deltas).

Run the first task round:
  {runner_cmd} --code-file {code_file} --output-dir {workspace_dir}/round_1

### Step 4: Analyse Results
After each run the output directory contains:
  summary.json          — has_error, error_message, final_robot_states,
                          final_object_states (end-of-run positions, useful for quick
                          numerical success check), and checkpoint list with image paths
  execution_stdout.txt  — all print() output from your code
  initial_state/        — front.png, top.png, side.png of the starting scene
  checkpoints/<name>/   — PNG images + states.json for each checkpoint you called,
                          plus auto-generated: final_state, EXECUTION_ERROR, TIMEOUT_ERROR

Use the Read tool to view PNG images directly. Judge success yourself from
final_object_states and/or checkpoint images — there is no automatic detection.

**Analysis checklist (follow this after every round):**
1. Read execution_stdout.txt — check for target vs actual position gaps (large gap = arm didn't reach).
2. Read summary.json — check final_object_states to see if objects actually moved after GRASP+LIFT.
3. Selectively view key checkpoint images (e.g., pre_grasp, post_grasp, post_lift) — these are the
   most direct evidence. Look at pre_grasp to check gripper alignment; post_lift to confirm the
   object was actually lifted. Use your judgment on which images matter most.
4. Identify the ROOT CAUSE, not just symptoms. For example: "arm can't reach z=0.05 at this XY
   distance" is a root cause; "grasp missed" is just a symptom.

### Step 5: Iterate
If not yet successful, fix {code_file} and run the next round:
  {runner_cmd} --code-file {code_file} --output-dir {workspace_dir}/round_2
  (continue: round_3, round_4, ...)
Stop at round_{max_rounds} if not yet successful.

If task IS successful, stop and write a final report.

### Step 6: Final Report
When done (success or max rounds reached), write a summary to:
  {workspace_dir}/final_report.json

Format:
```json
{{
  "task": "{task_name}",
  "success": true/false,
  "total_rounds": N,
  "best_round": N,
  "summary": "Brief description of what happened",
  "failure_analysis": "If failed: what went wrong and why (null if success)"
}}
```

# ================================================================
# IMPORTANT RESTRICTIONS
# ================================================================
- Do NOT read files in directories matching `coenv/final_*` — those are previous results.
- Do NOT read files in `coenv/old/` — those contain obsolete code.
- You must write the code yourself based on the API reference above.
- Each round resets the environment from scratch (same initial state from YAML config),
  so your code must be self-contained and not depend on state from previous rounds.
- The simulation runner is a SEPARATE process. Communicate only through files.

# ================================================================
# EXPLORATION & ITERATION GUIDELINES
# ================================================================
- **Test before committing**: Run quick test scripts to verify assumptions (e.g., orientation
  behavior, reachability) BEFORE writing round_1. Exploration runs don't count toward the
  {max_rounds}-round limit.
- **Thorough analysis between rounds**: After each round, follow the analysis checklist in
  Step 4. Identify root causes, not surface symptoms. It's worth spending time to understand
  WHY something failed before attempting a fix.
- **Read each file ONCE**: Do not re-read the same file multiple times. Read the full file
  (or the section you need) in a single Read call.
- **Focus on what you can control**: Your code controls MOVE, ROTATE, GRASP, RELEASE.
  Judge grasp success by checkpoint images, stdout diagnostics, and final object positions.
""")


# ---------------------------------------------------------------------------
# User prompt builder
# ---------------------------------------------------------------------------

def build_user_prompt(task_name: str, workspace_dir: str, max_rounds: int) -> str:
    return textwrap.dedent(f"""\
        Complete the following robot manipulation task: **{task_name}**

        Your workspace directory is: {workspace_dir}

        Follow the WORKFLOW from the system prompt:
          1. Review the API REFERENCE in the system prompt (no need to read source files).
          2. Make a plan → {workspace_dir}/plan.md (free-form, no required structure)
          3. Write code → {workspace_dir}/code.py, run as round_1, round_2, ...
          4. After each run, analyse summary.json + checkpoint images to judge success.
          5. Iterate until success or round_{max_rounds} reached.
    """)


# ---------------------------------------------------------------------------
# Agent output parser
# ---------------------------------------------------------------------------

def parse_agent_output(jsonl_path: str, output_dir: str) -> None:
    """Parse stream-json agent output into a human-readable log and code change history.

    Produces two files:
      agent_log.txt      — all Claude text + every tool call/result in readable form
      code_changes.json  — list of Edit/Write operations (the code evolution trail)
    """
    if not os.path.exists(jsonl_path):
        return

    log_lines = []
    code_changes = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                event = json.loads(raw_line)
            except json.JSONDecodeError:
                continue

            event_type = event.get("type", "")

            # ── Claude response (text + tool calls) ──────────────────────────
            if event_type == "assistant":
                blocks = event.get("message", {}).get("content", [])
                for block in blocks:
                    btype = block.get("type", "")

                    if btype == "text":
                        text = block.get("text", "").strip()
                        if text:
                            log_lines.append("\n" + "─" * 60 + "\n")
                            log_lines.append("[CLAUDE]\n")
                            log_lines.append(text + "\n")

                    elif btype == "tool_use":
                        name = block.get("name", "")
                        inp = block.get("input", {})
                        log_lines.append("\n" + "─" * 40 + "\n")

                        if name == "Read":
                            fp = inp.get("file_path", "")
                            log_lines.append(f"[READ] {fp}\n")

                        elif name == "Bash":
                            cmd = inp.get("command", "")
                            desc = inp.get("description", "")
                            log_lines.append(f"[BASH]{' — ' + desc if desc else ''}\n$ {cmd}\n")

                        elif name == "Edit":
                            fp = inp.get("file_path", "")
                            old_s = inp.get("old_string", "")
                            new_s = inp.get("new_string", "")
                            log_lines.append(f"[EDIT] {fp}\n")
                            log_lines.append(f"--- old\n{old_s}\n+++ new\n{new_s}\n")
                            code_changes.append({"tool": "Edit", "file": fp,
                                                 "old_string": old_s, "new_string": new_s})

                        elif name == "Write":
                            fp = inp.get("file_path", "")
                            content_str = inp.get("content", "")
                            log_lines.append(f"[WRITE] {fp}\n{content_str}\n")
                            code_changes.append({"tool": "Write", "file": fp,
                                                 "content": content_str})

                        elif name == "Glob":
                            log_lines.append(f"[GLOB] {inp.get('pattern', '')}\n")

                        elif name == "Grep":
                            log_lines.append(
                                f"[GREP] pattern={inp.get('pattern', '')!r}"
                                f"  path={inp.get('path', '')}\n"
                            )

                        else:
                            log_lines.append(f"[TOOL:{name}] {json.dumps(inp)[:300]}\n")

            # ── Tool results ─────────────────────────────────────────────────
            elif event_type == "user":
                blocks = event.get("message", {}).get("content", [])
                for block in blocks:
                    if block.get("type") != "tool_result":
                        continue
                    tc = block.get("content", "")
                    if isinstance(tc, str) and tc.strip():
                        preview = tc[:600] + (f"\n… ({len(tc)} chars total)" if len(tc) > 600 else "")
                        log_lines.append(f"[RESULT]\n{preview}\n")
                    elif isinstance(tc, list):
                        for item in tc:
                            if item.get("type") == "text":
                                t = item.get("text", "")
                                preview = t[:400] + ("…" if len(t) > 400 else "")
                                log_lines.append(f"[RESULT]\n{preview}\n")
                            elif item.get("type") == "image":
                                log_lines.append("[RESULT] <image captured>\n")

            # ── Final result ─────────────────────────────────────────────────
            elif event_type == "result":
                subtype = event.get("subtype", "")
                result = event.get("result", "")
                cost = event.get("cost_usd")
                duration_ms = event.get("duration_ms")
                log_lines.append("\n" + "=" * 60 + "\n")
                log_lines.append(f"[FINAL RESULT: {subtype}]\n")
                if result:
                    log_lines.append(result + "\n")
                if cost is not None:
                    log_lines.append(f"Cost: ${cost:.4f}\n")
                if duration_ms is not None:
                    log_lines.append(f"Duration: {duration_ms / 1000:.1f}s\n")

    # Write human-readable log
    log_path = os.path.join(output_dir, "agent_log.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("Claude Code Agent Run Log\n")
        f.write("=" * 60 + "\n\n")
        f.writelines(log_lines)

    # Write code change history
    if code_changes:
        changes_path = os.path.join(output_dir, "code_changes.json")
        with open(changes_path, "w", encoding="utf-8") as f:
            json.dump(code_changes, f, indent=2, ensure_ascii=False)
        print(f"Code changes ({len(code_changes)} ops) saved to {changes_path}")

    print(f"Readable log saved to {log_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Launch Claude Code agent for robot manipulation tasks",
    )

    # Task-level config available even without robofactory env
    all_tasks = list_available_tasks()

    parser.add_argument(
        "--task", type=str, required=True,
        choices=all_tasks,
        help="Task name",
    )
    parser.add_argument("--model", type=str, default="opus", help="Claude model: sonnet | opus (default: sonnet)")
    parser.add_argument("--max-rounds", type=int, default=5, help="Maximum iteration rounds (default: 10)")
    parser.add_argument("--output-dir", type=str, default=None, help="Working directory (default: claude_agent_runs/<task>)")
    parser.add_argument("--verbose", action="store_true", help="Print agent output to terminal")
    parser.add_argument("--print-prompt", action="store_true", help="Print prompt and exit (for debugging)")
    parser.add_argument("--proxy", type=str, default="http://127.0.0.1:8080",
                        help="HTTP proxy URL for Claude API access (default: http://127.0.0.1:8080, set to '' to disable)")
    parser.add_argument("--max-budget-usd", type=float, default=None,
                        help="Maximum dollar spend for the agent run (passed to claude --max-budget-usd)")
    parser.add_argument("--output-format", type=str, default="stream-json",
                        choices=["text", "json", "stream-json"],
                        help="Claude output format: text (final reply only), json (single result), stream-json (realtime JSONL with all tool calls)")

    args = parser.parse_args()

    # Resolve paths
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    workspace_dir = args.output_dir or os.path.join("claude_agent_runs", args.task)
    workspace_dir = os.path.abspath(workspace_dir)
    os.makedirs(workspace_dir, exist_ok=True)

    code_file = os.path.join(workspace_dir, "code.py")

    # Runner command (executed by the agent via Bash inside claude -p)
    runner_script = os.path.join(repo_root, "coenv", "code_agent_sdk_runner.py")
    runner_cmd = (
        f"conda run -n coenv python {runner_script} "
        f"--task {args.task} --timeout 180"
    )

    # Build prompts
    system_prompt = build_system_prompt(
        task_name=args.task,
        workspace_dir=workspace_dir,
        code_file=code_file,
        runner_cmd=runner_cmd,
        max_rounds=args.max_rounds,
    )

    user_prompt = build_user_prompt(args.task, workspace_dir, args.max_rounds)

    if args.print_prompt:
        print("=" * 60)
        print("SYSTEM PROMPT")
        print("=" * 60)
        print(system_prompt)
        print("=" * 60)
        print("USER PROMPT")
        print("=" * 60)
        print(user_prompt)
        return

    # Save prompts for debugging
    with open(os.path.join(workspace_dir, "system_prompt.txt"), "w", encoding="utf-8") as f:
        f.write(system_prompt)
    with open(os.path.join(workspace_dir, "user_prompt.txt"), "w", encoding="utf-8") as f:
        f.write(user_prompt)

    # Build claude command
    cmd = [
        "claude", "-p",
        "--model", args.model,
        "--append-system-prompt", system_prompt,
        "--allowedTools", "Bash", "Read", "Write", "Edit", "Glob", "Grep",
        "--dangerously-skip-permissions",
    ]
    if args.max_budget_usd is not None:
        cmd += ["--max-budget-usd", str(args.max_budget_usd)]
    if args.output_format != "text":
        cmd += ["--output-format", args.output_format]
    if args.output_format == "stream-json":
        cmd += ["--verbose"]  # required by claude -p when using stream-json

    # Set up environment for subprocess
    env = os.environ.copy()
    # Remove CLAUDECODE env var to allow launching claude -p from within a
    # Claude Code session (e.g. when testing interactively)
    env.pop("CLAUDECODE", None)
    env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = "128000"
    if args.proxy:
        env["http_proxy"] = args.proxy
        env["https_proxy"] = args.proxy
        env["all_proxy"] = args.proxy
        proxy_display = args.proxy
    else:
        proxy_display = "(disabled)"

    print("=" * 60)
    print("Claude Code Agent SDK")
    print("=" * 60)
    print(f"Task:       {args.task}")
    print(f"Model:      {args.model}")
    print(f"Max rounds: {args.max_rounds}")
    print(f"Workspace:  {workspace_dir}")
    print(f"Code file:  {code_file}")
    print(f"Proxy:      {proxy_display}")
    print(f"Budget:     ${args.max_budget_usd:.2f}" if args.max_budget_usd else "Budget:     (unlimited)")
    print(f"Output fmt: {args.output_format}")
    print("=" * 60)
    print("Launching Claude Code agent...")
    print()

    # Determine output file path
    if args.output_format == "stream-json":
        out_file = "agent_output.jsonl"
    elif args.output_format == "json":
        out_file = "agent_output.json"
    else:
        out_file = "agent_output.txt"
    out_path = os.path.join(workspace_dir, out_file)

    # Launch claude -p with streaming output to file
    # Uses Popen so output is written in real-time (not lost on kill)
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=repo_root,
            env=env,
        )

        # Send user prompt on stdin then close it
        proc.stdin.write(user_prompt)
        proc.stdin.close()

        # Stream stdout to file (and optionally terminal) line by line
        with open(out_path, "w", encoding="utf-8") as f:
            for line in proc.stdout:
                f.write(line)
                f.flush()
                if args.verbose:
                    print(line, end="")

        proc.wait()

        # Save stderr
        stderr_text = proc.stderr.read()
        if stderr_text:
            with open(os.path.join(workspace_dir, "agent_stderr.txt"), "w", encoding="utf-8") as f:
                f.write(stderr_text)

        print(f"\nAgent output saved to {out_path}")

        if proc.returncode != 0:
            print(f"Claude Code exited with code {proc.returncode}")
        else:
            print("Claude Code agent finished successfully")

        # Parse JSONL output into readable log + code change history
        if args.output_format == "stream-json":
            print("\nParsing agent output...")
            parse_agent_output(out_path, workspace_dir)

    except FileNotFoundError:
        print("ERROR: 'claude' command not found. Make sure Claude Code CLI is installed.")
        print("Install: npm install -g @anthropic-ai/claude-code")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted by user — partial output saved to " + out_path)
        proc.terminate()
        proc.wait(timeout=10)
        sys.exit(130)


if __name__ == "__main__":
    main()
