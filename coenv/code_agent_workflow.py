# -*- coding: utf-8 -*-
"""
Code Agent Workflow for Multi-Arm Robot Manipulation Tasks.

Alternative to the pure VLM workflow. Instead of iterative observe-act (30 VLM calls),
this approach:
1. LLM generates a structured plan
2. LLM generates executable Python code from the plan
3. Code executes one-shot (like run_demo scripts)
4. VLM reviews checkpoint images post-execution
5. LLM refines code based on feedback
6. Iterates for multiple rounds

Supports the same 5 tasks as the VLM workflow:
- dual_franka_grasp_ball
- dual_franka_pass_cylinder
- dual_franka_stack_cubes
- clean_box (2 Piper + 1 Franka)
- place_chicken_in_pot (2 Piper + 1 Franka)
"""

import os
import json
import time
import argparse
import re
import numpy as np
import gymnasium as gym

# Register environments
import tasks

from anthropic import Anthropic
from typing import List, Dict, Any, Optional

from tools import (
    CameraController,
    encode_image_base64,
    save_debug_image,
)
from tools.task_configs import TaskConfig, TASK_CONFIGS, get_task_config, list_available_tasks
from tools.robot_tools import MultiArmRobotController

from code_agent_executor import CodeExecutor, CheckpointData
from code_agent_prompts import (
    build_planning_prompt,
    build_code_generation_prompt,
    build_vlm_review_prompt,
    build_refine_prompt,
    format_states_for_review,
)


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder for numpy types."""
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


class CodeAgentWorkflow:
    """Code Agent workflow: plan → generate code → execute → VLM review → refine."""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-20250514",
        task_config: TaskConfig = None,
        max_refine_rounds: int = 5,
        debug: bool = True,
        visualize: bool = False,
        output_dir: str = "code_agent_debug",
    ):
        if task_config is None:
            raise ValueError("task_config is required")

        self.task_config = task_config
        self.model = model
        self.max_refine_rounds = max_refine_rounds
        self.debug = debug
        self.visualize = visualize
        self.output_dir = os.path.join(output_dir, task_config.task_name)
        os.makedirs(self.output_dir, exist_ok=True)

        # Initialize Anthropic client
        self.client = Anthropic(api_key=api_key)
        print(f"[CodeAgent] Initialized: {model}")

        # Create environment
        print(f"\n{'='*60}")
        print(f"Code Agent Workflow - {task_config.task_name}")
        print(f"{'='*60}")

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

        if visualize:
            try:
                self.env.render_human()
            except Exception:
                pass

        # Initialize controllers
        self.robot = MultiArmRobotController(self.env, task_config, visualize=visualize)
        self.camera = CameraController(
            env=self.env, width=1920, height=1080,
            fov=1.0, initial_radius=1.6, debug=False,
        )
        self.executor = CodeExecutor(self.env, self.robot, self.camera, task_config)
        print("All controllers initialized")

        # State tracking
        self.plan = None
        self.refine_history = []

    # =========================================================================
    # Main entry point
    # =========================================================================

    def run(self):
        """Run the full Code Agent workflow."""
        start_time = time.time()

        # Phase 1: Planning
        print(f"\n{'='*60}")
        print("PHASE 1: Planning")
        print(f"{'='*60}")
        self.plan = self._generate_plan()

        if self.debug:
            with open(os.path.join(self.output_dir, "plan.txt"), "w", encoding="utf-8") as f:
                f.write(self.plan)
            print(f"[DEBUG] Plan saved to {self.output_dir}/plan.txt")

        # Phase 2: Initial code generation
        print(f"\n{'='*60}")
        print("PHASE 2: Initial Code Generation")
        print(f"{'='*60}")
        code = self._generate_code(self.plan)

        if self.debug:
            with open(os.path.join(self.output_dir, "initial_code.py"), "w", encoding="utf-8") as f:
                f.write(code)
            print(f"[DEBUG] Initial code saved to {self.output_dir}/initial_code.py")

        # Phase 3: Execute-Review-Refine loop
        final_success = False
        for round_num in range(1, self.max_refine_rounds + 1):
            print(f"\n{'='*60}")
            print(f"ROUND {round_num}/{self.max_refine_rounds}: Execute → Review → Refine")
            print(f"{'='*60}")

            round_dir = os.path.join(self.output_dir, f"round_{round_num}")
            os.makedirs(round_dir, exist_ok=True)

            # Save current code
            if self.debug:
                with open(os.path.join(round_dir, "code.py"), "w", encoding="utf-8") as f:
                    f.write(code)

            # 3a: Reset environment
            self._reset_environment()

            # 3b: Execute code
            print(f"\n--- Executing code (round {round_num}) ---")
            checkpoints = self.executor.execute(code)
            print(f"Execution complete: {len(checkpoints)} checkpoints captured")

            # 3c: Save checkpoint images
            if self.debug:
                self._save_checkpoints(checkpoints, round_dir)

            # 3d: VLM review
            print(f"\n--- VLM Review (round {round_num}) ---")
            review = self._vlm_review(checkpoints)

            if self.debug:
                with open(os.path.join(round_dir, "review.json"), "w", encoding="utf-8") as f:
                    json.dump(review, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
                print(f"[DEBUG] Review saved to {round_dir}/review.json")

            # Print review summary
            print(f"\nReview result: {'SUCCESS' if review.get('success') else 'NEEDS IMPROVEMENT'}")
            print(f"Assessment: {review.get('overall_assessment', 'N/A')}")
            if review.get("suggestions"):
                print("Suggestions:")
                for s in review["suggestions"]:
                    print(f"  - {s}")

            # 3e: Check success
            if review.get("success"):
                final_success = True
                print(f"\nTask completed successfully on round {round_num}!")
                if self.debug:
                    with open(os.path.join(self.output_dir, "final_success_code.py"), "w", encoding="utf-8") as f:
                        f.write(code)
                break

            # 3f: Record history
            self.refine_history.append({
                "round": round_num,
                "failed_at": review.get("failed_at_checkpoint"),
                "reason": review.get("failure_reason"),
            })

            # 3g: Check if last round
            if round_num == self.max_refine_rounds:
                print(f"\nMax refine rounds ({self.max_refine_rounds}) reached.")
                break

            # 3h: Refine code
            print(f"\n--- Refining code (round {round_num} → {round_num + 1}) ---")
            code = self._refine_code(code, review)

            if self.debug:
                with open(os.path.join(round_dir, "refined_code.py"), "w", encoding="utf-8") as f:
                    f.write(code)

        # Save execution summary
        elapsed = time.time() - start_time
        summary = {
            "task": self.task_config.task_name,
            "model": self.model,
            "success": final_success,
            "total_rounds": round_num,
            "max_rounds": self.max_refine_rounds,
            "elapsed_seconds": elapsed,
            "refine_history": self.refine_history,
        }
        with open(os.path.join(self.output_dir, "execution_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"\n{'='*60}")
        print(f"Code Agent Workflow Complete")
        print(f"{'='*60}")
        print(f"Task: {self.task_config.task_name}")
        print(f"Result: {'SUCCESS' if final_success else 'FAILED'}")
        print(f"Rounds: {round_num}/{self.max_refine_rounds}")
        print(f"Time: {elapsed:.1f}s")
        print(f"Output: {self.output_dir}/")

    # =========================================================================
    # Phase 1: Planning
    # =========================================================================

    def _generate_plan(self) -> str:
        """Generate a structured plan by analyzing the scene."""
        robot_states = self.robot.get_all_robot_states()
        object_states = self.robot.get_all_object_states()

        # Capture scene images for the planning prompt
        center = self._compute_camera_center()
        scene_images = []
        for view_name, yaw, pitch in [
            ("front", 0.0, 0.6),
            ("top", 0.0, 1.2),
            ("side", 1.57, 0.6),
        ]:
            img = self.camera.orbit(yaw=yaw, pitch=pitch, center=center)
            scene_images.append({"label": view_name, "image": img})
            if self.debug:
                save_debug_image(img, os.path.join(self.output_dir, f"scene_{view_name}.png"))

        # Build planning prompt
        prompt = build_planning_prompt(self.task_config, robot_states, object_states)

        # Build message with images
        content = []
        for si in scene_images:
            b64 = encode_image_base64(si["image"], max_size=1024)
            content.append({
                "type": "text",
                "text": f"[Scene view: {si['label']}]",
            })
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": b64,
                },
            })
        content.append({"type": "text", "text": prompt})

        # Call LLM
        response = self._call_llm(content=content)
        plan = response

        # Extract plan section if wrapped in <plan> tags
        if "<plan>" in plan:
            plan = plan.split("<plan>")[1].split("</plan>")[0].strip()

        print(f"Plan generated ({len(plan)} chars)")
        return plan

    # =========================================================================
    # Phase 2: Code Generation
    # =========================================================================

    def _generate_code(self, plan: str, feedback: str = None, previous_code: str = None) -> str:
        """Generate executable Python code from the plan."""
        robot_states = self.robot.get_all_robot_states()
        object_states = self.robot.get_all_object_states()

        prompt = build_code_generation_prompt(
            plan=plan,
            task_config=self.task_config,
            robot_states=robot_states,
            object_states=object_states,
            feedback=feedback,
            previous_code=previous_code,
        )

        response = self._call_llm(content=prompt)
        code = self._extract_code(response)

        print(f"Code generated ({len(code.splitlines())} lines)")
        return code

    # =========================================================================
    # Phase 3: VLM Review
    # =========================================================================

    def _vlm_review(self, checkpoints: List[CheckpointData]) -> Dict[str, Any]:
        """VLM reviews all checkpoint images and returns structured feedback."""
        if not checkpoints:
            return {
                "success": False,
                "checkpoint_reviews": [],
                "overall_assessment": "No checkpoints captured - code may have failed immediately",
                "failed_at_checkpoint": None,
                "failure_reason": "No checkpoints captured",
                "suggestions": ["Ensure the code includes checkpoint() calls and runs without errors"],
            }

        # Build message content with images interleaved with checkpoint descriptions
        content = []
        checkpoints_info = []

        for i, cp in enumerate(checkpoints):
            # Add images for this checkpoint
            image_count = 0
            for label, img in cp.images.items():
                b64 = encode_image_base64(img, max_size=1024)
                content.append({
                    "type": "text",
                    "text": f"[Checkpoint \"{cp.name}\" - {label} view]",
                })
                content.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": b64,
                    },
                })
                image_count += 1

            # Format state for this checkpoint
            robot_text, obj_text = format_states_for_review(
                cp.robot_states, cp.object_states, self.task_config,
            )

            checkpoints_info.append({
                "name": cp.name,
                "checkpoint_type": cp.checkpoint_type,
                "notes": cp.notes,
                "robot_states_text": robot_text,
                "object_states_text": obj_text,
                "image_count": image_count,
            })

        # Add the review prompt text
        review_prompt = build_vlm_review_prompt(
            checkpoints_info=checkpoints_info,
            task_config=self.task_config,
            plan=self.plan or "",
        )
        content.append({"type": "text", "text": review_prompt})

        # Call VLM
        response = self._call_llm(content=content)

        # Parse JSON response
        review = self._extract_json(response)
        if review is None:
            review = {
                "success": False,
                "checkpoint_reviews": [],
                "overall_assessment": response[:500],
                "failed_at_checkpoint": None,
                "failure_reason": "Could not parse VLM review response as JSON",
                "suggestions": ["VLM review response was not valid JSON"],
            }

        return review

    # =========================================================================
    # Phase 4: Code Refinement
    # =========================================================================

    def _refine_code(self, code: str, review: Dict[str, Any]) -> str:
        """Refine code based on VLM review feedback."""
        robot_states = self.robot.get_all_robot_states()
        object_states = self.robot.get_all_object_states()

        prompt = build_refine_prompt(
            original_code=code,
            review_feedback=review,
            plan=self.plan or "",
            task_config=self.task_config,
            robot_states=robot_states,
            object_states=object_states,
            history=self.refine_history if self.refine_history else None,
        )

        response = self._call_llm(content=prompt)
        refined_code = self._extract_code(response)

        print(f"Code refined ({len(refined_code.splitlines())} lines)")
        return refined_code

    # =========================================================================
    # Environment management
    # =========================================================================

    def _reset_environment(self):
        """Reset environment to initial state for a new execution attempt."""
        print("Resetting environment...")
        obs, info = self.env.reset(seed=0)

        # Reinitialize robot controller (solver caches need fresh state)
        self.robot = MultiArmRobotController(
            self.env, self.task_config, visualize=self.visualize,
        )

        # Update executor references
        self.executor.robot = self.robot

        if self.visualize:
            try:
                self.env.render_human()
            except Exception:
                pass

        print("Environment reset complete")

    def _compute_camera_center(self) -> list:
        """Compute camera center from object positions."""
        positions = []
        for obj_config in self.task_config.objects:
            state = self.robot.get_object_state(obj_config.attr_name)
            if state:
                positions.append(state["position"])
        if positions:
            return np.mean(positions, axis=0).tolist()
        return [0.3, 0.3, 0.1]

    # =========================================================================
    # LLM API calls
    # =========================================================================

    def _call_llm(self, content, max_retries: int = 3) -> str:
        """Call Claude API with retry logic.

        Parameters
        ----------
        content : str or list
            Text string or list of content blocks (text + images)
        max_retries : int
            Number of retries on failure

        Returns
        -------
        str
            Model response text
        """
        # Normalize content to list format
        if isinstance(content, str):
            messages_content = [{"type": "text", "text": content}]
        else:
            messages_content = content

        for attempt in range(1, max_retries + 1):
            try:
                print(f"  Calling Claude API... (attempt {attempt}/{max_retries})")
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=8192,
                    messages=[
                        {"role": "user", "content": messages_content},
                    ],
                )

                if response.content:
                    text = response.content[0].text
                    print(f"  Response received ({len(text)} chars)")
                    return text
                else:
                    print(f"  Empty response on attempt {attempt}")

            except Exception as e:
                print(f"  API error on attempt {attempt}: {e}")
                if attempt < max_retries:
                    time.sleep(2 ** attempt)

        return ""

    # =========================================================================
    # Parsing helpers
    # =========================================================================

    def _extract_code(self, response: str) -> str:
        """Extract Python code from LLM response."""
        # Try ```python ... ``` blocks
        if "```python" in response:
            parts = response.split("```python")
            if len(parts) > 1:
                code = parts[1].split("```")[0]
                return code.strip()

        # Try ``` ... ``` blocks
        if "```" in response:
            parts = response.split("```")
            if len(parts) > 1:
                code = parts[1].split("```")[0]
                # Remove language identifier if present
                lines = code.split("\n")
                if lines and lines[0].strip() in ("python", "py", ""):
                    lines = lines[1:]
                return "\n".join(lines).strip()

        # Fallback: assume entire response is code
        return response.strip()

    def _extract_json(self, response: str) -> Optional[Dict]:
        """Extract JSON from LLM response."""
        # Try ```json ... ``` blocks
        if "```json" in response:
            parts = response.split("```json")
            if len(parts) > 1:
                json_str = parts[1].split("```")[0].strip()
                try:
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    pass

        # Try to find JSON object in response
        try:
            # Find first { and last }
            start = response.index("{")
            end = response.rindex("}") + 1
            json_str = response[start:end]
            return json.loads(json_str)
        except (ValueError, json.JSONDecodeError):
            pass

        return None

    # =========================================================================
    # Debug output
    # =========================================================================

    def _save_checkpoints(self, checkpoints: List[CheckpointData], round_dir: str):
        """Save checkpoint images to disk."""
        for cp in checkpoints:
            for label, img in cp.images.items():
                filename = f"checkpoint_{cp.name}_{label}.png"
                save_debug_image(img, os.path.join(round_dir, filename))
        print(f"[DEBUG] Checkpoint images saved to {round_dir}/")

    # =========================================================================
    # Cleanup
    # =========================================================================

    def close(self):
        """Close environment."""
        self.env.close()
        print("\nEnvironment closed")


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Code Agent Workflow for Multi-Arm Tasks")
    parser.add_argument(
        "--task", type=str, required=True,
        choices=list_available_tasks(),
        help="Task to run",
    )
    parser.add_argument("--api-key", type=str, default=None, help="Anthropic API key (or set ANTHROPIC_API_KEY env var)")
    parser.add_argument("--model", type=str, default="claude-sonnet-4-20250514", help="Claude model to use")
    parser.add_argument("--max-refine-rounds", type=int, default=5, help="Maximum refinement rounds")
    parser.add_argument("--debug", action="store_true", default=True, help="Enable debug output")
    parser.add_argument("--visualize", action="store_true", help="Enable real-time visualization")
    parser.add_argument("--output-dir", type=str, default="code_agent_debug", help="Output directory")
    parser.add_argument("--list-tasks", action="store_true", help="List available tasks and exit")

    args = parser.parse_args()

    if args.list_tasks:
        print("Available tasks:")
        for task_name in list_available_tasks():
            config = TASK_CONFIGS[task_name]
            print(f"  - {task_name}: {len(config.robots)} robots, {config.env_id}")
        return

    # API key
    api_key = args.api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: Anthropic API key required. Set --api-key or ANTHROPIC_API_KEY env var.")
        return

    task_config = get_task_config(args.task)

    print("=" * 60)
    print("Code Agent Workflow for Multi-Arm Robot Control")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Task: {args.task}")
    print(f"Environment: {task_config.env_id}")
    print(f"Robots: {len(task_config.robots)}")
    for r in task_config.robots:
        print(f"  - {r.name} ({r.robot_type})")
    print(f"Max refine rounds: {args.max_refine_rounds}")
    print("=" * 60)

    workflow = CodeAgentWorkflow(
        api_key=api_key,
        model=args.model,
        task_config=task_config,
        max_refine_rounds=args.max_refine_rounds,
        debug=args.debug,
        visualize=args.visualize,
        output_dir=args.output_dir,
    )

    try:
        workflow.run()
    finally:
        workflow.close()


if __name__ == "__main__":
    main()
