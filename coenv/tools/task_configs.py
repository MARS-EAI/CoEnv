"""
Task Configuration System for Multi-Arm VLM Workflow

Provides dataclasses and configurations for 5 multi-arm manipulation tasks.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class RobotConfig:
    """Configuration for a single robot in a multi-arm task."""
    robot_id: int           # Index in env.unwrapped.agent.agents
    robot_type: str         # "piper" or "franka"
    name: str               # Display name for VLM (e.g., "Franka-0 (Right)")
    role: str               # Task role description


@dataclass
class ObjectConfig:
    """Configuration for an object in the task."""
    name: str               # Display name for VLM
    attr_name: str          # Attribute name on env.unwrapped (e.g., "ball", "cube")
    description: str        # Description for VLM
    # Bounding box dimensions (meters) - objective info for VLM reasoning
    size_x: float = 0.0     # Width (X-axis)
    size_y: float = 0.0     # Depth (Y-axis)
    size_z: float = 0.0     # Height (Z-axis)


@dataclass
class TaskConfig:
    """Complete configuration for a multi-arm manipulation task."""
    task_name: str          # Task identifier
    env_id: str             # Gymnasium environment ID
    config_path: str        # Path to YAML config file
    robots: List[RobotConfig]
    objects: List[ObjectConfig]
    task_description: str   # Full task description for VLM
    success_criteria: str   # How to determine task success
    operational_hints: List[str] = field(default_factory=list)  # Experience-based operational guidance
    cycling: bool = False   # If True, reset plan and repeat when all steps are completed


# =============================================================================
# Task Configurations
# =============================================================================

TASK_CONFIGS = {
    # -------------------------------------------------------------------------
    # Dual Franka Tasks
    # -------------------------------------------------------------------------
    "dual_franka_grasp_ball": TaskConfig(
        task_name="dual_franka_grasp_ball",
        env_id="DualFranka-rf",
        config_path="configs/table/dual_franka_grasp_ball.yaml",
        robots=[
            RobotConfig(
                robot_id=0,
                robot_type="franka",
                name="Franka-0 (Right)",
                role="Approaches ball from the right side (+X direction)"
            ),
            RobotConfig(
                robot_id=1,
                robot_type="franka",
                name="Franka-1 (Left)",
                role="Approaches ball from the left side (-X direction)"
            ),
        ],
        objects=[
            ObjectConfig(
                name="Ball",
                attr_name="ball",
                description="A ball in the table that needs to be grasped cooperatively",
                size_x=0.20, size_y=0.20, size_z=0.20,  # original: 1.936m diameter, scale 0.1033, spherical
            ),
        ],
        # task_description="Two Franka robots need to cooperatively lift a large ball from both sides. Due to the ball's large size, it cannot be grasped by a single gripper. Instead, both robots must simultaneously contact the ball from opposite sides and lift it together in a coordinated manner.",
        task_description="Two Franka robots need to cooperatively lift a large ball from both sides.",
        success_criteria="Both robots have contacted the ball from opposite sides and lifted it off the table",
        operational_hints=[
            "Both arms must PUSH against the ball from opposite sides with grippers OPEN, then LIFT together.",
            "Both arms use OPPOSITE delta_yaw so they FACE each other.",
            "Grippers must firmly press INTO the ball surface, not just touch the edge. Insufficient inward pressure will cause the ball to slip out during lifting.",
        ]
    ),

    "dual_franka_pass_cylinder": TaskConfig(
        task_name="dual_franka_pass_cylinder",
        env_id="DualFranka-rf",
        config_path="configs/table/dual_franka_pass_cylinder.yaml",
        robots=[
            RobotConfig(
                robot_id=0,
                robot_type="franka",
                name="Franka-0 (Right)",
                role="Picks up cylinder and passes it to the other robot"
            ),
            RobotConfig(
                robot_id=1,
                robot_type="franka",
                name="Franka-1 (Left)",
                role="Receives cylinder from the other robot"
            ),
        ],
        objects=[
            ObjectConfig(
                name="Cylinder",
                attr_name="cylinder",
                description="A graduated cylinder that needs to be passed between robots",
                # size_x=0.068, size_y=0.224, size_z=0.060,  # original: 0.652x2.0x0.588 m, scale [0.1042, 0.112, 0.102]
                size_x=0.068, size_y=0.060, size_z=0.224,
            ),
        ],
        task_description="Two Franka robots need to pass a cylinder from one robot to another. The handoff must occur near the midpoint between the two robot bases. The passer (Franka-0) must carry the object toward the center before the receiver (Franka-1) approaches.",
        success_criteria="Cylinder successfully transferred to the second robot",
        operational_hints=[
            "For tall cylindrical objects, maintaining vertical orientation during handoff reduces the risk of tipping",
            "The passer and receiver MUST grip at DIFFERENT heights (staggered by ≥0.05m). This prevents finger collision and allows both grippers to hold simultaneously during the transfer window"
        ]
    ),

    "dual_franka_stack_cubes": TaskConfig(
        task_name="dual_franka_stack_cubes",
        env_id="DualFranka-rf",
        config_path="configs/table/dual_franka_stack_cubes.yaml",
        robots=[
            RobotConfig(
                robot_id=0,
                robot_type="franka",
                name="Franka-0 (Right)",
                role="Handles the red cube (cubeA) on the right side"
            ),
            RobotConfig(
                robot_id=1,
                robot_type="franka",
                name="Franka-1 (Left)",
                role="Handles the blue cube (cubeB) on the left side"
            ),
        ],
        objects=[
            ObjectConfig(
                name="Red Cube (cubeA)",
                attr_name="cubeA",
                description="A 5cm red cube on the right side of the table",
                size_x=0.05, size_y=0.05, size_z=0.05,  # half_size=0.025 → 5cm cube
            ),
            ObjectConfig(
                name="Blue Cube (cubeB)",
                attr_name="cubeB",
                description="A 5cm blue cube on the left side of the table",
                size_x=0.05, size_y=0.05, size_z=0.05,  # half_size=0.025 → 5cm cube
            ),
        ],
        task_description="Two Franka robots need to move both cubes to the center of the table and stack them. Both robots must work together to bring their respective cubes to a central location and stack one on top of the other.",
        success_criteria="Both cubes are moved to the center and stacked, with one cube on top of the other",
        operational_hints=[
            # "When stacking objects, the base object should be placed and stabilized before attempting to position the upper object",
            # "For precise stacking, lowering the upper object slowly while monitoring alignment helps achieve stable placement"
            "Sequential operation of the robotic arm avoids collisions",
            # "WORKSPACE CONSTRAINT: Both Franka bases are at x=±0.41 facing +Y. Their reachable overlap zone is approximately x∈[-0.20, 0.20], y∈[0.25, 0.45]. The stacking target should be near (0.0, 0.35) — do NOT use (0,0) as it is outside both arms' reachable workspace. Large single-step moves (>0.25m) risk hitting joint limits; break them into smaller increments and verify after each.",
        ]
    ),

    "dual_franka_stack_cubes_with_reset": TaskConfig(
        task_name="dual_franka_stack_cubes_with_reset",
        env_id="DualFranka-rf",
        config_path="configs/table/dual_franka_stack_cubes_with_reset.yaml",
        robots=[
            RobotConfig(
                robot_id=0,
                robot_type="franka",
                name="Franka-0 (Right)",
                role="Handles the red cube (cubeA) on the right side"
            ),
            RobotConfig(
                robot_id=1,
                robot_type="franka",
                name="Franka-1 (Left)",
                role="Handles the blue cube (cubeB) on the left side"
            ),
        ],
        objects=[
            ObjectConfig(
                name="Red Cube (cubeA)",
                attr_name="cubeA",
                description="A 5cm red cube, initial position at [0.45, 0.45, 0.025] (right side)",
                size_x=0.05, size_y=0.05, size_z=0.05,
            ),
            ObjectConfig(
                name="Blue Cube (cubeB)",
                attr_name="cubeB",
                description="A 5cm blue cube, initial position at [-0.45, 0.45, 0.025] (left side)",
                size_x=0.05, size_y=0.05, size_z=0.05,
            ),
        ],
        task_description=(
            "This is a CYCLING CONSISTENCY task. Two Franka robots must perform 20 consecutive "
            "stack-and-reset cycles in a SINGLE execution. The environment does NOT reset between "
            "cycles — each cycle continues from the state left by the previous cycle.\n\n"
            "Each cycle has 4 steps:\n"
            "  Step 1 (Stack): Read the current positions of both cubes, move them to the "
            "table center, and stack one on top of the other.\n"
            "  Step 2 (Return arms): Both arms retreat to rest positions.\n"
            "  Step 3 (Reset): Unstack the cubes and place each cube at a random position "
            "on the table. Each cycle should reset to a DIFFERENT position so the next cycle "
            "starts from a new state. The two cubes should be separated (not touching). "
            "Cubes must stay within the reachable workspace of the robots.\n"
            "  Step 4 (Return arms): Call reset_robots() to return both arms to their "
            "initial default joint positions. This function is available in the namespace "
            "alongside robot, checkpoint, np, and time.\n\n"
            "The goal is to complete as many consecutive successful cycles as possible out of 20.\n\n"
            "TIMEOUT: Use --timeout 1200 when running the simulation."
        ),
        success_criteria=(
            "STACK success: both cubes are stacked at the table center, one on top of the other. "
            "RESET success: both cubes are separated and placed on the table surface."
        ),
        operational_hints=[
            "Sequential operation of the robotic arm avoids collisions.",
            "WORKSPACE CONSTRAINT: Both Franka bases are at x=±0.41 facing +Y. Their reachable overlap zone is approximately x∈[-0.20, 0.20], y∈[0.25, 0.45]. The stacking target should be near (0.0, 0.35).",
            "Always read the current orientation (roll, pitch, yaw) from the latest state data before deciding ROTATE deltas. Do not estimate orientation from previous actions — IK solving may shift joints unpredictably.",
            # "EFFICIENCY: Each arm starts near its own cube — move directly to the cube to grasp it. Do NOT waste iterations moving arms to a 'park' or 'safe' position first; the initial positions are already safe.",
        ],
        cycling=True,
    ),

    # VLM-specific version: removes code-agent references (reset_robots(), namespace, timeout)
    "dual_franka_stack_cubes_with_reset_vlm": TaskConfig(
        task_name="dual_franka_stack_cubes_with_reset_vlm",
        env_id="DualFranka-rf",
        config_path="configs/table/dual_franka_stack_cubes_with_reset.yaml",
        robots=[
            RobotConfig(
                robot_id=0,
                robot_type="franka",
                name="Franka-0 (Right)",
                role="Handles the red cube (cubeA) on the right side"
            ),
            RobotConfig(
                robot_id=1,
                robot_type="franka",
                name="Franka-1 (Left)",
                role="Handles the blue cube (cubeB) on the left side"
            ),
        ],
        objects=[
            ObjectConfig(
                name="Red Cube (cubeA)",
                attr_name="cubeA",
                description="A 5cm red cube, initial position at [0.45, 0.45, 0.025] (right side)",
                size_x=0.05, size_y=0.05, size_z=0.05,
            ),
            ObjectConfig(
                name="Blue Cube (cubeB)",
                attr_name="cubeB",
                description="A 5cm blue cube, initial position at [-0.45, 0.45, 0.025] (left side)",
                size_x=0.05, size_y=0.05, size_z=0.05,
            ),
        ],
        task_description=(
            "This is a CYCLING CONSISTENCY task. Two Franka robots must perform repeated "
            "stack-and-reset cycles. The environment does NOT reset between cycles — each "
            "cycle continues from the state left by the previous cycle.\n\n"
            "Each cycle has 2 phases (robot arms are automatically returned to initial "
            "positions after each phase — do NOT plan arm return/parking moves):\n"
            "  Phase 1 (Stack): Observe the current positions of both cubes, move them to the "
            "table center, and stack one on top of the other.\n"
            "  Phase 2 (Reset): Unstack the cubes and place each cube at a different position "
            "on the table. The two cubes should be separated (not touching) and stay within "
            "the reachable workspace of the robots.\n\n"
            "The goal is to complete as many consecutive successful cycles as possible."
        ),
        success_criteria=(
            "STACK success: both cubes are stacked at the table center, one on top of the other. "
            "RESET success: both cubes are separated and placed on the table surface."
        ),
        operational_hints=[
            "Sequential operation of the robotic arm avoids collisions.",
            "WORKSPACE CONSTRAINT: Both Franka bases are at x=±0.41 facing +Y. Their reachable overlap zone is approximately x∈[-0.20, 0.20], y∈[0.25, 0.45]. The stacking target should be near (0.0, 0.35).",
            "Always read the current orientation (roll, pitch, yaw) from the latest state data before deciding ROTATE deltas. Do not estimate orientation from previous actions — IK solving may shift joints unpredictably.",
            # "EFFICIENCY: Each arm starts near its own cube — move directly to the cube to grasp it. Do NOT waste iterations moving arms to a 'park' or 'safe' position first; the initial positions are already safe.",
        ],
        cycling=True,
    ),

    # -------------------------------------------------------------------------
    # Three-Arm Tasks (2 Piper + 1 Franka)
    # -------------------------------------------------------------------------
    "clean_box": TaskConfig(
        task_name="clean_box",
        env_id="CleanBox-rf",
        config_path="configs/table/clean_box_new_pos.yaml",
        robots=[
            RobotConfig(
                robot_id=0,
                robot_type="piper",
                name="Piper-0 (Left)",
                role="Holds the left end of the long box"
            ),
            RobotConfig(
                robot_id=1,
                robot_type="piper",
                name="Piper-1 (Right)",
                role="Holds the right end of the long box"
            ),
            RobotConfig(
                robot_id=2,
                robot_type="franka",
                name="Franka (Back)",
                role="Picks up the brush and cleans the box"
            ),
        ],
        objects=[
            ObjectConfig(
                name="Long Box",
                attr_name="long_box",
                description="A long box in the center that needs to be held and cleaned",
                size_x=0.036, size_y=0.60, size_z=0.036,  # original: 2.0x0.1228x0.2132 m, scale [0.3, 0.293, 0.168]
            ),
            ObjectConfig(
                name="Brush",
                attr_name="brush",
                description="A brush (handle + bristle head). When grasped by the handle, the bristle head extends horizontally beyond the fingertips, at the same height as the fingertips.",
                size_x=0.22, size_y=0.042, size_z=0.044,  # original: 0.3854x2.0x0.3974 m, scale [0.11, 0.11, 0.11]
            ),
        ],
        task_description="Three robots cooperate to clean a box: two Piper robots hold the box by its side edges while Franka uses a brush to clean it.",
        success_criteria="Box has been lifted at least 0.15m above the table, cleaned with the brush along its full length, and placed back down",
        operational_hints=[
            "When multiple robots jointly support an object, coordinated lifting motions help maintain object stability and prevent tilting",
            "After grasping the brush, the bristle head extends horizontally from the fingertips — not downward. To clean the box surface, lower the gripper to the box surface height and offset the gripper so the bristle tip (not the fingertip) is over the box.",
            "Franka arm links are much wider than Piper arms. Keep the brush sweep range small — a short back-and-forth near the center is sufficient. Do NOT sweep the full box length, as this risks colliding with the Piper arms.",
        ]
    ),

    # --- clean_box cycling variants ---
    "clean_box_with_reset": TaskConfig(
        task_name="clean_box_with_reset",
        env_id="CleanBox-rf",
        config_path="configs/table/clean_box_new_pos.yaml",
        robots=[
            RobotConfig(
                robot_id=0,
                robot_type="piper",
                name="Piper-0 (Left)",
                role="Holds the left end of the long box"
            ),
            RobotConfig(
                robot_id=1,
                robot_type="piper",
                name="Piper-1 (Right)",
                role="Holds the right end of the long box"
            ),
            RobotConfig(
                robot_id=2,
                robot_type="franka",
                name="Franka (Back)",
                role="Picks up the brush and cleans the box"
            ),
        ],
        objects=[
            ObjectConfig(
                name="Long Box",
                attr_name="long_box",
                description="A long box in the center that needs to be held and cleaned",
                size_x=0.036, size_y=0.60, size_z=0.036,
            ),
            ObjectConfig(
                name="Brush",
                attr_name="brush",
                description="A brush (handle + bristle head). When grasped by the handle, the bristle head extends horizontally beyond the fingertips, at the same height as the fingertips.",
                size_x=0.22, size_y=0.042, size_z=0.044,
            ),
        ],
        task_description=(
            "This is a CYCLING CONSISTENCY task. Three robots must perform repeated "
            "clean-and-reset cycles in a SINGLE execution. The environment does NOT reset "
            "between cycles — each cycle continues from the state left by the previous cycle.\n\n"
            "Each cycle has 3 steps:\n"
            "  Step 1 (Clean): Two Piper robots grasp the long box by its side edges and lift it. "
            "Franka picks up the brush and sweeps the box surface.\n"
            "  Step 2 (Reset): Franka places the brush back on the table at a slightly different "
            "position from last time. The two Pipers lower the box back to the table surface and "
            "release it at a slightly different position. Each cycle should reset to a DIFFERENT "
            "layout so the next cycle starts from a new state. Objects must stay within the "
            "reachable workspace of their respective robots and not overlap each other.\n"
            "  Step 3 (Return arms): Call reset_robots() to return all three arms to their "
            "initial default joint positions. This function is available in the namespace "
            "alongside robot, checkpoint, np, and time.\n\n"
            "The goal is to complete as many consecutive successful cycles as possible out of 20.\n\n"
            "TIMEOUT: Use --timeout 1200 when running the simulation."
        ),
        success_criteria=(
            "CLEAN success: box is lifted and brush sweeps across the box surface. "
            "RESET success: brush and box are placed back on the table at new positions, "
            "arms returned to rest."
        ),
        operational_hints=[
            "When multiple robots jointly support an object, coordinated lifting motions help maintain object stability and prevent tilting",
            "After grasping the brush, the bristle head extends horizontally from the fingertips — not downward. To clean the box surface, lower the gripper to the box surface height and offset the gripper so the bristle tip (not the fingertip) is over the box.",
            "Franka arm links are much wider than Piper arms. Keep the brush sweep range small — a short back-and-forth near the center is sufficient. Do NOT sweep the full box length, as this risks colliding with the Piper arms.",
        ],
        cycling=True,
    ),

    "clean_box_with_reset_vlm": TaskConfig(
        task_name="clean_box_with_reset_vlm",
        env_id="CleanBox-rf",
        config_path="configs/table/clean_box_new_pos.yaml",
        robots=[
            RobotConfig(
                robot_id=0,
                robot_type="piper",
                name="Piper-0 (Left)",
                role="Holds the left end of the long box"
            ),
            RobotConfig(
                robot_id=1,
                robot_type="piper",
                name="Piper-1 (Right)",
                role="Holds the right end of the long box"
            ),
            RobotConfig(
                robot_id=2,
                robot_type="franka",
                name="Franka (Back)",
                role="Picks up the brush and cleans the box"
            ),
        ],
        objects=[
            ObjectConfig(
                name="Long Box",
                attr_name="long_box",
                description="A long box in the center that needs to be held and cleaned",
                size_x=0.036, size_y=0.60, size_z=0.036,
            ),
            ObjectConfig(
                name="Brush",
                attr_name="brush",
                description="A brush (handle + bristle head). When grasped by the handle, the bristle head extends horizontally beyond the fingertips, at the same height as the fingertips.",
                size_x=0.22, size_y=0.042, size_z=0.044,
            ),
        ],
        task_description=(
            "This is a CYCLING CONSISTENCY task. Three robots must perform repeated "
            "clean-and-reset cycles. The environment does NOT reset between cycles — each "
            "cycle continues from the state left by the previous cycle.\n\n"
            "Each cycle has 3 steps:\n"
            "  Step 1 (Clean): Two Piper robots grasp the long box by its side edges and lift it. "
            "Franka picks up the brush and sweeps the box surface.\n"
            "  Step 2 (Reset): Franka places the brush back on the table at a slightly different "
            "position from last time. The two Pipers lower the box back to the table surface and "
            "release it at a slightly different position. Each cycle should reset to a DIFFERENT "
            "layout so the next cycle starts from a new state. Objects must stay within the "
            "reachable workspace of their respective robots and not overlap each other.\n"
            "  Step 3 (Return arms): Move all three arms back to a safe rest position above the "
            "table, away from the objects.\n\n"
            "The goal is to complete as many consecutive successful cycles as possible."
        ),
        success_criteria=(
            "CLEAN success: box is lifted and brush sweeps across the box surface. "
            "RESET success: brush and box are placed back on the table at new positions, "
            "arms returned to rest."
        ),
        operational_hints=[
            "When multiple robots jointly support an object, coordinated lifting motions help maintain object stability and prevent tilting",
            "After grasping the brush, the bristle head extends horizontally from the fingertips — not downward. To clean the box surface, lower the gripper to the box surface height and offset the gripper so the bristle tip (not the fingertip) is over the box.",
            "Franka arm links are much wider than Piper arms. Keep the brush sweep range small — a short back-and-forth near the center is sufficient. Do NOT sweep the full box length, as this risks colliding with the Piper arms.",
        ],
        cycling=True,
    ),

    "place_chicken_in_pot": TaskConfig(
        task_name="place_cucumber_in_pot",
        env_id="PlaceChickenInPotMulti-rf",
        config_path="configs/table/place_chicken_in_pot_multi_small_new_pos.yaml",
        robots=[
            RobotConfig(
                robot_id=0,
                robot_type="piper",
                name="Piper-0",
                role="Picks up cucumber2"
            ),
            RobotConfig(
                robot_id=1,
                robot_type="piper",
                name="Piper-1",
                role="Picks up cucumber1"
            ),
            RobotConfig(
                robot_id=2,
                robot_type="franka",
                name="Franka (Back)",
                role="Opens and closes the pot lid"
            ),
        ],
        objects=[
            ObjectConfig(
                name="Pot",
                attr_name="pot",
                description="A pot in the center where cucumbers should be placed",
                size_x=0.161, size_y=0.286, size_z=0.211,
            ),
            # ObjectConfig(
            #     name="Pot Lid",
            #     attr_name="pot_lid",
            #     description="The lid covering the pot that needs to be removed and replaced",
            #     size_x=0.268, size_y=0.477, size_z=0.05,
            # ),
            ObjectConfig(
                name="Cucumber 1",
                attr_name="chicken1",
                description="First small cucumber",
                size_x=0.100, size_y=0.028, size_z=0.031,
            ),
            ObjectConfig(
                name="Cucumber 2",
                attr_name="chicken2",
                description="Second small cucumber",
                size_x=0.100, size_y=0.025, size_z=0.029,
            ),
        ],
        task_description="Three robots cooperate to place two small cucumbers into a pot: Franka opens the pot lid, two Pipers place cucumbers inside, then Franka closes the lid.",
        success_criteria="Pot lid is opened, both cucumbers are placed inside the pot, and the lid is closed again",
        operational_hints=[
            "The pot lid should be lifted vertically to a sufficient height to provide clear access for placing cucumbers. You should lift the lid higher than the gripper's initial height to ensure no collision with cucumbers and grippers during placement (e.g.,0.50). The Pot lid (knob)'s coordinate height is 0.156",
            "When placing objects into a container, positioning the gripper above the container opening before release ensures accurate placement",
            "The Piper robots have joint limits and cannot raise their end-effector above their initial height. Always keep the Piper gripper at or below its starting height to avoid hitting joint limits.",
            "When multiple objects need to be placed into the same container, completing the full pick-and-place cycle for one object before starting the next minimizes the risk of mid-air collisions and gripper interference near the container opening.",
            # "For containers with depth, releasing objects from a moderate height above the bottom reduces the risk of gripper collision with container walls",
            # "After placing all objects, the lid should be carefully lowered back to cover the pot opening",
        ]
    ),

    # -------------------------------------------------------------------------
    # Perturbed (_rand) variants — same tasks with ±2cm position perturbation
    # and ±10-15° orientation perturbation on brush/cucumbers.
    # Generated by: python configs/generate_rand_configs.py
    # -------------------------------------------------------------------------
    "dual_franka_grasp_ball_rand": TaskConfig(
        task_name="dual_franka_grasp_ball_rand",
        env_id="DualFranka-rf",
        config_path="configs/table/dual_franka_grasp_ball_rand.yaml",
        robots=[
            RobotConfig(
                robot_id=0,
                robot_type="franka",
                name="Franka-0 (Right)",
                role="Approaches ball from the right side (+X direction)"
            ),
            RobotConfig(
                robot_id=1,
                robot_type="franka",
                name="Franka-1 (Left)",
                role="Approaches ball from the left side (-X direction)"
            ),
        ],
        objects=[
            ObjectConfig(
                name="Ball",
                attr_name="ball",
                description="A ball in the table that needs to be grasped cooperatively",
                size_x=0.20, size_y=0.20, size_z=0.20,
            ),
        ],
        task_description="Two Franka robots need to cooperatively lift a large ball from both sides.",
        success_criteria="Both robots have contacted the ball from opposite sides and lifted it off the table",
        operational_hints=[
            "Both arms must PUSH against the ball from opposite sides with grippers OPEN, then LIFT together.",
            "Both arms use OPPOSITE delta_yaw (e.g. +π/2 and -π/2) so they FACE each other along X. Do NOT use large delta_pitch for this — pitch only fine-tunes tilt.",
            "Grippers must firmly press INTO the ball surface, not just touch the edge. Insufficient inward pressure will cause the ball to slip out during lifting.",
        ]
    ),

    "dual_franka_pass_cylinder_rand": TaskConfig(
        task_name="dual_franka_pass_cylinder_rand",
        env_id="DualFranka-rf",
        config_path="configs/table/dual_franka_pass_cylinder_rand.yaml",
        robots=[
            RobotConfig(
                robot_id=0,
                robot_type="franka",
                name="Franka-0 (Right)",
                role="Picks up cylinder and passes it to the other robot"
            ),
            RobotConfig(
                robot_id=1,
                robot_type="franka",
                name="Franka-1 (Left)",
                role="Receives cylinder from the other robot"
            ),
        ],
        objects=[
            ObjectConfig(
                name="Cylinder",
                attr_name="cylinder",
                description="A graduated cylinder that needs to be passed between robots",
                size_x=0.068, size_y=0.060, size_z=0.224,
            ),
        ],
        task_description="Two Franka robots need to pass a cylinder from one robot to another. The handoff must occur near the midpoint between the two robot bases. The passer (Franka-0) must carry the object toward the center before the receiver (Franka-1) approaches.",
        success_criteria="Cylinder successfully transferred to the second robot",
        operational_hints=[
            "For tall cylindrical objects, maintaining vertical orientation during handoff reduces the risk of tipping",
            "The passer and receiver MUST grip at DIFFERENT heights (staggered by ≥0.05m). This prevents finger collision and allows both grippers to hold simultaneously during the transfer window"
        ]
    ),

    "dual_franka_stack_cubes_rand": TaskConfig(
        task_name="dual_franka_stack_cubes_rand",
        env_id="DualFranka-rf",
        config_path="configs/table/dual_franka_stack_cubes_rand.yaml",
        robots=[
            RobotConfig(
                robot_id=0,
                robot_type="franka",
                name="Franka-0 (Right)",
                role="Handles the red cube (cubeA) on the right side"
            ),
            RobotConfig(
                robot_id=1,
                robot_type="franka",
                name="Franka-1 (Left)",
                role="Handles the blue cube (cubeB) on the left side"
            ),
        ],
        objects=[
            ObjectConfig(
                name="Red Cube (cubeA)",
                attr_name="cubeA",
                description="A 5cm red cube on the right side of the table",
                size_x=0.05, size_y=0.05, size_z=0.05,
            ),
            ObjectConfig(
                name="Blue Cube (cubeB)",
                attr_name="cubeB",
                description="A 5cm blue cube on the left side of the table",
                size_x=0.05, size_y=0.05, size_z=0.05,
            ),
        ],
        task_description="Two Franka robots need to move both cubes to the center of the table and stack them. Both robots must work together to bring their respective cubes to a central location and stack one on top of the other.",
        success_criteria="Both cubes are moved to the center and stacked, with one cube on top of the other",
        operational_hints=[
            "Sequential operation of the robotic arm avoids collisions",
            # "WORKSPACE CONSTRAINT: Both Franka bases are at x=±0.41 facing +Y. Their reachable overlap zone is approximately x∈[-0.20, 0.20], y∈[0.25, 0.45]. The stacking target should be near (0.0, 0.35) — do NOT use (0,0) as it is outside both arms' reachable workspace. Large single-step moves (>0.25m) risk hitting joint limits; break them into smaller increments and verify after each.",
        ]
    ),

    "clean_box_rand": TaskConfig(
        task_name="clean_box_rand",
        env_id="CleanBox-rf",
        config_path="configs/table/clean_box_new_pos_rand.yaml",
        robots=[
            RobotConfig(
                robot_id=0,
                robot_type="piper",
                name="Piper-0 (Left)",
                role="Holds the left end of the long box"
            ),
            RobotConfig(
                robot_id=1,
                robot_type="piper",
                name="Piper-1 (Right)",
                role="Holds the right end of the long box"
            ),
            RobotConfig(
                robot_id=2,
                robot_type="franka",
                name="Franka (Back)",
                role="Picks up the brush and cleans the box"
            ),
        ],
        objects=[
            ObjectConfig(
                name="Long Box",
                attr_name="long_box",
                description="A long box in the center that needs to be held and cleaned",
                size_x=0.036, size_y=0.60, size_z=0.036,
            ),
            ObjectConfig(
                name="Brush",
                attr_name="brush",
                description="A brush (handle + bristle head). When grasped by the handle, the bristle head extends horizontally beyond the fingertips, at the same height as the fingertips.",
                size_x=0.22, size_y=0.042, size_z=0.044,
            ),
        ],
        task_description="Three robots cooperate to clean a box: two Piper robots hold the box by its side edges while Franka uses a brush to clean it.",
        success_criteria="Box has been lifted at least 0.15m above the table, cleaned with the brush along its full length, and placed back down",
        operational_hints=[
            "When multiple robots jointly support an object, coordinated lifting motions help maintain object stability and prevent tilting",
            "After grasping the brush, the bristle head extends horizontally from the fingertips — not downward. To clean the box surface, lower the gripper to the box surface height and offset the gripper so the bristle tip (not the fingertip) is over the box.",
            "Franka arm links are much wider than Piper arms. Keep the brush sweep range small — a short back-and-forth near the center is sufficient. Do NOT sweep the full box length, as this risks colliding with the Piper arms.",
        ]
    ),

    "place_chicken_in_pot_rand": TaskConfig(
        task_name="place_cucumber_in_pot_rand",
        env_id="PlaceChickenInPotMulti-rf",
        config_path="configs/table/place_chicken_in_pot_multi_small_new_pos_rand.yaml",
        robots=[
            RobotConfig(
                robot_id=0,
                robot_type="piper",
                name="Piper-0",
                role="Picks up cucumber2"
            ),
            RobotConfig(
                robot_id=1,
                robot_type="piper",
                name="Piper-1",
                role="Picks up cucumber1"
            ),
            RobotConfig(
                robot_id=2,
                robot_type="franka",
                name="Franka (Back)",
                role="Opens and closes the pot lid"
            ),
        ],
        objects=[
            ObjectConfig(
                name="Pot",
                attr_name="pot",
                description="A pot in the center where cucumbers should be placed",
                size_x=0.161, size_y=0.286, size_z=0.211,
            ),
            ObjectConfig(
                name="Cucumber 1",
                attr_name="chicken1",
                description="First small cucumber",
                size_x=0.100, size_y=0.028, size_z=0.031,
            ),
            ObjectConfig(
                name="Cucumber 2",
                attr_name="chicken2",
                description="Second small cucumber",
                size_x=0.100, size_y=0.025, size_z=0.029,
            ),
        ],
        task_description="Three robots cooperate to place two small cucumbers into a pot: Franka opens the pot lid, two Pipers place cucumbers inside, then Franka closes the lid.",
        success_criteria="Pot lid is opened, both cucumbers are placed inside the pot, and the lid is closed again",
        operational_hints=[
            "The pot lid should be lifted vertically to a sufficient height to provide clear access for placing cucumbers. You should lift the lid higher than the gripper's initial height to ensure no collision with cucumbers and grippers during placement (e.g.,0.50). The Pot lid (knob)'s coordinate height is 0.156",
            "When placing objects into a container, positioning the gripper above the container opening before release ensures accurate placement",
            "The Piper robots have joint limits and cannot raise their end-effector above their initial height. Always keep the Piper gripper at or below its starting height to avoid hitting joint limits.",
            "When multiple objects need to be placed into the same container, completing the full pick-and-place cycle for one object before starting the next minimizes the risk of mid-air collisions and gripper interference near the container opening.",
        ]
    ),
}


def get_task_config(task_name: str) -> TaskConfig:
    """Get task configuration by name.

    Parameters
    ----------
    task_name : str
        Name of the task (e.g., "dual_franka_grasp_ball")

    Returns
    -------
    TaskConfig
        The task configuration

    Raises
    ------
    ValueError
        If task_name is not found
    """
    if task_name not in TASK_CONFIGS:
        available = list(TASK_CONFIGS.keys())
        raise ValueError(f"Unknown task: {task_name}. Available tasks: {available}")
    return TASK_CONFIGS[task_name]


def list_available_tasks() -> List[str]:
    """Return list of available task names."""
    return list(TASK_CONFIGS.keys())
