# -*- coding: utf-8 -*-
"""
Prompt templates for Code Agent Workflow.

Provides 4 prompt builders:
1. build_planning_prompt     - LLM analyzes scene and creates structured plan
2. build_code_generation_prompt - LLM generates executable Python code
3. build_vlm_review_prompt   - VLM reviews checkpoint images post-execution
4. build_refine_prompt       - LLM refines code based on VLM feedback
"""

from typing import Dict, List, Any, Optional
from tools.task_configs import TaskConfig


# =============================================================================
# API Reference (shared across prompts)
# =============================================================================

API_REFERENCE = """
# Available API

## State Queries
robot.get_robot_state(robot_id: int) -> dict
  Returns: {"robot_id": int, "position": [x,y,z], "orientation": [qw,qx,qy,qz], "euler_rpy": [roll,pitch,yaw], "gripper": float}
  - position: TCP fingertip in world coordinates (meters)
  - orientation: quaternion [qw, qx, qy, qz]
  - euler_rpy: orientation as [roll, pitch, yaw] in radians
  - gripper: 1.0 = open, -1.0 = fully closed

robot.get_all_robot_states() -> Dict[int, dict]
  Returns states for all robots.

robot.get_object_state(attr_name: str) -> dict
  Returns: {"name": str, "position": [x,y,z], "orientation": [qw,qx,qy,qz]}

robot.get_all_object_states() -> Dict[str, dict]
  Returns states for all objects.

robot.check_grasp_success(robot_id: int, object_attr_name: str) -> bool
  Check if robot is grasping the specified object.

## Action Execution
robot.execute_action(action: dict) -> bool
  Execute a robot action. Returns True if successful.

  Action format: {"type": "ACTION_TYPE", "params": {...}}

  Supported actions:
  - MOVE:    {"type": "MOVE", "params": {"delta_x": float, "delta_y": float, "delta_z": float, "agent_id": int|list}}
  - ROTATE:  {"type": "ROTATE", "params": {"delta_yaw": float, "delta_pitch": float, "delta_roll": float, "agent_id": int|list}}
  - GRASP:   {"type": "GRASP", "params": {"target_width": float, "agent_id": int|list}}
             target_width: -0.6 for Franka, -0.8 for Piper
  - RELEASE: {"type": "RELEASE", "params": {"agent_id": int|list}}

  Multi-robot: use agent_id as list for synchronized actions.
  Parameters can be scalars (broadcast) or lists (per-robot).
  Example: {"delta_x": [0.1, -0.1], "agent_id": [0, 1]}

## Checkpoint (for VLM review)
checkpoint(name: str, checkpoint_type: str = "generic", notes: str = "", suggested_views: list = None)
  Capture current state for post-execution VLM review.
  - name: descriptive name (e.g., "pre_grasp", "post_lift")
  - checkpoint_type: "grasp", "lift", "handover", "place", or "generic"
  - notes: what to verify at this point
  - suggested_views: list of {"yaw": float, "pitch": float, "label": str} dicts

## Coordinate System
X: +right/-left | Y: +away/-toward camera | Z: +up/-down | Table surface: z ≈ 0

## Available modules
np (numpy), time
""".strip()


CODE_RULES = """
# Code Rules (MUST follow)
1. ALWAYS read current state before computing deltas. NEVER hardcode absolute positions.
2. Call checkpoint() at critical moments: before grasp, after grasp, after lift, after handover.
3. Use descriptive checkpoint names and notes explaining what to verify.
4. If execute_action returns False, print a warning and continue (motion planning may fail near joint limits).
5. Code must work for ANY initial state — compute all movements relative to current positions.
6. Use numpy (np) for vector math.
7. For multi-robot synchronized actions, pass agent_id as a list.
8. Pass suggested_views to checkpoint() when you know which angles best verify the step.
""".strip()


# =============================================================================
# 1. Planning Prompt
# =============================================================================

def build_planning_prompt(
    task_config: TaskConfig,
    robot_states: Dict[int, Dict],
    object_states: Dict[str, Dict],
) -> str:
    """Build prompt for LLM to generate a structured execution plan."""

    # Format current state
    state_lines = []
    for rc in task_config.robots:
        rs = robot_states.get(rc.robot_id, {})
        pos = rs.get("position", [0, 0, 0])
        rpy = rs.get("euler_rpy", [0, 0, 0])
        grip = rs.get("gripper", 1.0)
        state_lines.append(
            f"  {rc.name} (id={rc.robot_id}, type={rc.robot_type}):\n"
            f"    Role: {rc.role}\n"
            f"    Position: x={pos[0]:.3f}, y={pos[1]:.3f}, z={pos[2]:.3f}\n"
            f"    Orientation: roll={rpy[0]:.3f}, pitch={rpy[1]:.3f}, yaw={rpy[2]:.3f} (rad)\n"
            f"    Gripper: {grip:.2f} ({'open' if grip > 0.5 else 'closed'})"
        )

    for oc in task_config.objects:
        os_ = object_states.get(oc.attr_name, {})
        pos = os_.get("position", [0, 0, 0])
        state_lines.append(
            f"  {oc.name} (attr_name=\"{oc.attr_name}\"):\n"
            f"    {oc.description}\n"
            f"    Position: x={pos[0]:.3f}, y={pos[1]:.3f}, z={pos[2]:.3f}\n"
            f"    Bounding box: {oc.size_x:.3f} x {oc.size_y:.3f} x {oc.size_z:.3f} m"
        )

    state_section = "\n".join(state_lines)

    # Operational hints
    hints_section = ""
    if task_config.operational_hints:
        hints_list = "\n".join([f"- {h}" for h in task_config.operational_hints])
        hints_section = f"\n\n# Operational Hints (from experience)\n{hints_list}"

    return f"""You are a robotics expert. Analyze the scene and create a detailed execution plan.

# Task
{task_config.task_name}: {task_config.task_description}
Success criteria: {task_config.success_criteria}{hints_section}

# Current State
{state_section}

# Gripper Specs
- Franka: max opening ~0.08m, finger length ~0.05m
- Piper: max opening ~0.06m, finger length ~0.04m
- Reported position is the FINGERTIP, not palm. Fingers extend upward from fingertip.
- For horizontal grasps, keep z > 0.05m to avoid table collision.

# Orientation Reference
- ROTATE uses DELTA values, not absolute targets
- pitch ≈ 0 → gripper pointing vertically downward (top-down grasp)
- pitch ≈ ±1.57 → gripper horizontal (side grasp)
- yaw controls finger closing direction (when pitch≈0: yaw=0 → close along Y, yaw=±1.57 → close along X)
- Multi-arm opposing approach: use OPPOSITE delta_yaw (e.g., +π/2 vs -π/2)

# Output Format

Produce a structured plan in the following format:

<plan>
## Analysis
- Object positions, orientations, shapes
- Grasp strategy for each object (top-down vs side, why)
- Multi-arm coordination strategy
- Key constraints and risks

## Steps
For each step, specify:
- Which robot(s): [Robot-0], [Robot-1], or [Robot-0, Robot-1] for synchronized
- Action type: RELEASE, ROTATE, MOVE, GRASP
- Approximate parameters (will be computed from state at runtime)
- Whether this step needs a CHECKPOINT

Format:
1. [Robot-0, Robot-1] RELEASE - open grippers
2. [Robot-0, Robot-1] ROTATE delta_yaw=[+π/2, -π/2], delta_pitch=[+π/8, +π/8] - face each other
3. [Robot-0, Robot-1] MOVE to pre-grasp positions (±0.18m from ball center along X)
   CHECKPOINT: pre_grasp
   Type: grasp
   Suggested views: front(yaw=0.0, pitch=0.5), right_side(yaw=-1.57, pitch=0.5)
   Verify: both grippers aligned with ball center at same height
4. [Robot-0, Robot-1] MOVE approach ball (close in ~0.06m along X)
   CHECKPOINT: contact
   Type: grasp
   Suggested views: front(yaw=0.0, pitch=0.5), top(yaw=0.0, pitch=1.2)
   Verify: grippers pressing firmly against ball surface
5. [Robot-0, Robot-1] MOVE delta_z=0.2 (lift)
   CHECKPOINT: post_lift
   Type: lift
   Suggested views: front(yaw=0.0, pitch=0.6), top(yaw=0.0, pitch=1.2)
   Verify: ball lifted off table, held stably

## Key Constraints
- List critical constraints that the code must respect
- E.g., "Both robots must lift simultaneously", "Gripper opening too small for direct grasp"
</plan>
"""


# =============================================================================
# 2. Code Generation Prompt
# =============================================================================

def build_code_generation_prompt(
    plan: str,
    task_config: TaskConfig,
    robot_states: Dict[int, Dict],
    object_states: Dict[str, Dict],
    feedback: Optional[str] = None,
    previous_code: Optional[str] = None,
) -> str:
    """Build prompt for LLM to generate executable Python code."""

    # Format current state compactly
    state_lines = []
    for rc in task_config.robots:
        rs = robot_states.get(rc.robot_id, {})
        pos = rs.get("position", [0, 0, 0])
        rpy = rs.get("euler_rpy", [0, 0, 0])
        grip = rs.get("gripper", 1.0)
        state_lines.append(
            f"{rc.name} (id={rc.robot_id}): pos=[{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}], "
            f"rpy=[{rpy[0]:.3f}, {rpy[1]:.3f}, {rpy[2]:.3f}], gripper={grip:.2f}"
        )
    for oc in task_config.objects:
        os_ = object_states.get(oc.attr_name, {})
        pos = os_.get("position", [0, 0, 0])
        state_lines.append(
            f"{oc.name} (\"{oc.attr_name}\"): pos=[{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}], "
            f"size=[{oc.size_x:.3f}, {oc.size_y:.3f}, {oc.size_z:.3f}]"
        )
    state_text = "\n".join(state_lines)

    # Example code snippet
    example = """
# Example: two robots approach a ball from opposite sides and lift
ball = robot.get_object_state("ball")
ball_pos = np.array(ball["position"])

# Read current states
r0 = robot.get_robot_state(0)
r1 = robot.get_robot_state(1)

# Open grippers
robot.execute_action({"type": "RELEASE", "params": {"agent_id": [0, 1]}})

# Rotate to face each other
robot.execute_action({"type": "ROTATE", "params": {
    "delta_yaw": [1.57, -1.57], "delta_pitch": [0.39, 0.39], "agent_id": [0, 1]
}})

# Compute deltas to pre-grasp positions
r0 = robot.get_robot_state(0)  # re-read after rotate
r1 = robot.get_robot_state(1)
target_0 = ball_pos + np.array([0.18, 0.02, 0.0])
target_1 = ball_pos + np.array([-0.18, 0.02, 0.0])
delta_0 = target_0 - np.array(r0["position"])
delta_1 = target_1 - np.array(r1["position"])

robot.execute_action({"type": "MOVE", "params": {
    "delta_x": [float(delta_0[0]), float(delta_1[0])],
    "delta_y": [float(delta_0[1]), float(delta_1[1])],
    "delta_z": [float(delta_0[2]), float(delta_1[2])],
    "agent_id": [0, 1]
}})

checkpoint("pre_grasp", checkpoint_type="grasp",
           notes="Both arms at pre-grasp, verify alignment before approach",
           suggested_views=[{"yaw": 0.0, "pitch": 0.5, "label": "front"},
                            {"yaw": -1.57, "pitch": 0.5, "label": "right_side"}])
""".strip()

    # Build the prompt
    prompt = f"""You are a robot manipulation code generator. Generate Python code to execute the following task.

{API_REFERENCE}

{CODE_RULES}

# Task
{task_config.task_name}: {task_config.task_description}
Success criteria: {task_config.success_criteria}

# Current State
{state_text}

# Plan
{plan}

# Example Code Pattern
```python
{example}
```

"""

    if feedback and previous_code:
        prompt += f"""# Previous Code (needs refinement)
```python
{previous_code}
```

# VLM Review Feedback
{feedback}

Modify the code to fix the issues identified in the feedback. Keep working parts unchanged.

"""

    prompt += """# Instructions
Generate the complete Python code body. Do NOT include imports or function definitions.
The code will be executed in a namespace where `robot`, `task_config`, `checkpoint`, `np`, `time`, and `print` are available.

Output ONLY the code between ```python and ```.
"""
    return prompt


# =============================================================================
# 3. VLM Review Prompt
# =============================================================================

def build_vlm_review_prompt(
    checkpoints_info: List[Dict[str, Any]],
    task_config: TaskConfig,
    plan: str,
) -> str:
    """Build prompt for VLM to review checkpoint images post-execution.

    checkpoints_info: list of dicts with keys:
        - name, checkpoint_type, notes
        - robot_states, object_states (formatted strings)
        - image_count (number of images attached)
    Images are attached separately in the message content.
    """

    cp_descriptions = []
    for i, cp in enumerate(checkpoints_info, 1):
        cp_descriptions.append(
            f"[Checkpoint {i}: \"{cp['name']}\" (type: {cp['checkpoint_type']})]\n"
            f"Notes from code: {cp.get('notes', 'N/A')}\n"
            f"Robot states:\n{cp['robot_states_text']}\n"
            f"Object states:\n{cp['object_states_text']}\n"
            f"Images: {cp['image_count']} view(s) attached above this checkpoint description"
        )

    checkpoints_text = "\n\n".join(cp_descriptions)

    return f"""You are reviewing the execution of a robot manipulation task by analyzing checkpoint images and state data.

# Task
{task_config.task_name}: {task_config.task_description}
Success criteria: {task_config.success_criteria}

# Execution Plan
{plan}

# Checkpoints (in execution order)
{checkpoints_text}

# Instructions
Review each checkpoint in order. For each:
1. Analyze the images - are the robots and objects where they should be?
2. Compare the state data with what the plan expected at this point
3. Identify any issues (misalignment, wrong orientation, dropped object, etc.)

# Output Format (JSON)
Output ONLY valid JSON between ```json and ```:
```json
{{
    "success": true/false,
    "checkpoint_reviews": [
        {{
            "checkpoint": "checkpoint_name",
            "status": "success" | "partial" | "failure",
            "observations": "What I see in the images and state data...",
            "issues": ["List of specific problems, empty if none"]
        }}
    ],
    "overall_assessment": "Summary of task execution quality",
    "failed_at_checkpoint": null or "name of first failed checkpoint",
    "failure_reason": null or "Why the task failed",
    "suggestions": [
        "Specific, actionable code modification suggestion 1",
        "Specific, actionable code modification suggestion 2"
    ]
}}
```
"""


# =============================================================================
# 4. Code Refinement Prompt
# =============================================================================

def build_refine_prompt(
    original_code: str,
    review_feedback: Dict[str, Any],
    plan: str,
    task_config: TaskConfig,
    robot_states: Dict[int, Dict],
    object_states: Dict[str, Dict],
    history: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Build prompt for LLM to refine code based on VLM review feedback."""

    # Format state compactly
    state_lines = []
    for rc in task_config.robots:
        rs = robot_states.get(rc.robot_id, {})
        pos = rs.get("position", [0, 0, 0])
        state_lines.append(f"{rc.name} (id={rc.robot_id}): pos=[{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]")
    for oc in task_config.objects:
        os_ = object_states.get(oc.attr_name, {})
        pos = os_.get("position", [0, 0, 0])
        state_lines.append(f"{oc.name} (\"{oc.attr_name}\"): pos=[{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]")
    state_text = "\n".join(state_lines)

    # Format review feedback
    feedback_text = (
        f"Success: {review_feedback.get('success', False)}\n"
        f"Failed at: {review_feedback.get('failed_at_checkpoint', 'N/A')}\n"
        f"Failure reason: {review_feedback.get('failure_reason', 'N/A')}\n"
        f"Overall assessment: {review_feedback.get('overall_assessment', 'N/A')}\n"
        f"Suggestions:\n"
    )
    for s in review_feedback.get("suggestions", []):
        feedback_text += f"  - {s}\n"

    # Checkpoint-level reviews
    for cr in review_feedback.get("checkpoint_reviews", []):
        feedback_text += (
            f"\nCheckpoint \"{cr['checkpoint']}\": {cr['status']}\n"
            f"  Observations: {cr.get('observations', '')}\n"
            f"  Issues: {cr.get('issues', [])}\n"
        )

    # Previous attempts history
    history_text = ""
    if history:
        history_text = "\n# Previous Attempts (avoid repeating same mistakes)\n"
        for i, h in enumerate(history, 1):
            history_text += (
                f"Round {i}: Failed at \"{h.get('failed_at', 'N/A')}\", "
                f"reason: {h.get('reason', 'N/A')}\n"
            )

    return f"""You are refining robot manipulation code based on visual review feedback.

{API_REFERENCE}

{CODE_RULES}

# Task
{task_config.task_name}: {task_config.task_description}

# Initial State (environment resets to this each round)
{state_text}

# Plan
{plan}

# Original Code
```python
{original_code}
```

# VLM Review Feedback
{feedback_text}
{history_text}

# Instructions
1. Analyze what went wrong based on the feedback and checkpoint reviews.
2. Modify the code to fix the identified issues.
3. Keep all working code before the failure point (unless the fix requires earlier changes).
4. You may adjust parameters, add retry logic, or add/modify checkpoint() calls.
5. Ensure the code still follows all Code Rules.

Output the complete revised code between ```python and ```.
"""


# =============================================================================
# Helper: Format states for review prompt
# =============================================================================

def format_states_for_review(
    robot_states: Dict[int, Dict],
    object_states: Dict[str, Dict],
    task_config: TaskConfig,
) -> tuple:
    """Format robot and object states as readable text for VLM review.

    Returns (robot_states_text, object_states_text)
    """
    robot_lines = []
    for rc in task_config.robots:
        rs = robot_states.get(rc.robot_id, {})
        pos = rs.get("position", [0, 0, 0])
        rpy = rs.get("euler_rpy", [0, 0, 0])
        grip = rs.get("gripper", 1.0)
        robot_lines.append(
            f"  {rc.name}: pos=[{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}], "
            f"rpy=[{rpy[0]:.3f}, {rpy[1]:.3f}, {rpy[2]:.3f}], "
            f"gripper={grip:.2f}"
        )

    obj_lines = []
    for oc in task_config.objects:
        os_ = object_states.get(oc.attr_name, {})
        pos = os_.get("position", [0, 0, 0])
        obj_lines.append(
            f"  {oc.name}: pos=[{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]"
        )

    return "\n".join(robot_lines), "\n".join(obj_lines)
