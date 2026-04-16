#!/usr/bin/env python3
"""
Generate perturbed config files for all tasks.

Position perturbation: ±2cm (uniform) on X and Y, Z unchanged.
Orientation perturbation (brush / chicken1 / chicken2 only):
    Random Z-axis rotation of ±10-15 degrees applied to the original quaternion.

For primitives (cubes), both `params.initial_pose.p` and `pos.ppos.p` are updated.

Usage:
    python configs/generate_rand_configs.py
"""

import copy
import math
import os
import sys

import numpy as np
import yaml

# Fixed seed for reproducibility
SEED = 42
rng = np.random.default_rng(SEED)

# ── helpers ──────────────────────────────────────────────────────────────────

def perturb_position_xy(pos_list, delta=0.02):
    """Add uniform ±delta perturbation to X and Y, keep Z unchanged."""
    p = list(pos_list)
    p[0] += float(rng.uniform(-delta, delta))
    p[1] += float(rng.uniform(-delta, delta))
    return p


def quat_from_z_angle(angle_rad):
    """Return quaternion [w, x, y, z] for a rotation of *angle_rad* about Z."""
    half = angle_rad / 2.0
    return [math.cos(half), 0.0, 0.0, math.sin(half)]


def quat_multiply(q1, q2):
    """Hamilton product q1 * q2.  Convention: [w, x, y, z]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return [
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ]


def perturb_orientation_z(qpos_list, min_deg=10, max_deg=15):
    """Apply a random Z-axis rotation of ±[min_deg, max_deg] to *qpos_list*."""
    sign = rng.choice([-1, 1])
    angle_deg = float(rng.uniform(min_deg, max_deg)) * sign
    angle_rad = math.radians(angle_deg)
    q_delta = quat_from_z_angle(angle_rad)
    q_new = quat_multiply(q_delta, list(qpos_list))
    # normalise
    norm = math.sqrt(sum(c*c for c in q_new))
    return [c / norm for c in q_new]


# ── per-task perturbation specs ──────────────────────────────────────────────

# Each entry: (src_yaml, dst_yaml, perturbation_spec)
# perturbation_spec is a list of dicts with:
#   - "type": "object" | "primitive"
#   - "name": object/primitive name
#   - "pos_xy": True/False  (perturb XY position)
#   - "orient_z": True/False (perturb Z-axis orientation)

CONFIGS_DIR = os.path.dirname(os.path.abspath(__file__))
TABLE_DIR = os.path.join(CONFIGS_DIR, "table")

TASKS = [
    {
        "src": "dual_franka_grasp_ball.yaml",
        "dst": "dual_franka_grasp_ball_rand.yaml",
        "perturb": [
            {"type": "object", "name": "ball", "pos_xy": True, "orient_z": False},
        ],
    },
    {
        "src": "dual_franka_pass_cylinder.yaml",
        "dst": "dual_franka_pass_cylinder_rand.yaml",
        "perturb": [
            {"type": "object", "name": "cylinder", "pos_xy": True, "orient_z": False},
        ],
    },
    {
        "src": "dual_franka_stack_cubes.yaml",
        "dst": "dual_franka_stack_cubes_rand.yaml",
        "perturb": [
            {"type": "primitive", "name": "cubeA", "pos_xy": True, "orient_z": False},
            {"type": "primitive", "name": "cubeB", "pos_xy": True, "orient_z": False},
        ],
    },
    {
        "src": "clean_box_new_pos.yaml",
        "dst": "clean_box_new_pos_rand.yaml",
        "perturb": [
            {"type": "object", "name": "long_box", "pos_xy": True, "orient_z": False},
            {"type": "object", "name": "brush", "pos_xy": True, "orient_z": True},
        ],
    },
    {
        "src": "place_chicken_in_pot_multi_small_new_pos.yaml",
        "dst": "place_chicken_in_pot_multi_small_new_pos_rand.yaml",
        "perturb": [
            {"type": "object", "name": "pot", "pos_xy": True, "orient_z": False},
            {"type": "object", "name": "chicken1", "pos_xy": True, "orient_z": True},
            {"type": "object", "name": "chicken2", "pos_xy": True, "orient_z": True},
        ],
    },
]


# ── main logic ───────────────────────────────────────────────────────────────

def apply_perturbations(cfg, perturb_specs):
    """Mutate *cfg* (deep-copied YAML dict) according to *perturb_specs*."""
    for spec in perturb_specs:
        name = spec["name"]

        if spec["type"] == "object":
            obj = _find_by_name(cfg.get("objects", []), name)
            if obj is None:
                raise ValueError(f"Object '{name}' not found in config")
            if spec["pos_xy"]:
                obj["pos"]["ppos"]["p"] = perturb_position_xy(obj["pos"]["ppos"]["p"])
            if spec["orient_z"]:
                obj["pos"]["qpos"] = perturb_orientation_z(obj["pos"]["qpos"])

        elif spec["type"] == "primitive":
            prim = _find_by_name(cfg["scene"].get("primitives", []), name)
            if prim is None:
                raise ValueError(f"Primitive '{name}' not found in config")
            if spec["pos_xy"]:
                new_p = perturb_position_xy(prim["pos"]["ppos"]["p"])
                prim["pos"]["ppos"]["p"] = new_p
                # Also update params.initial_pose.p to match
                if "params" in prim and "initial_pose" in prim["params"]:
                    prim["params"]["initial_pose"]["p"] = list(new_p)
            if spec["orient_z"]:
                prim["pos"]["qpos"] = perturb_orientation_z(prim["pos"]["qpos"])


def _find_by_name(items, name):
    for item in items:
        if item.get("name") == name:
            return item
    return None


def _float_representer(dumper, value):
    """Represent floats without unnecessary precision but keep enough digits."""
    if value != value:  # NaN
        return dumper.represent_scalar("tag:yaml.org,2002:float", ".nan")
    if value == float("inf"):
        return dumper.represent_scalar("tag:yaml.org,2002:float", ".inf")
    if value == float("-inf"):
        return dumper.represent_scalar("tag:yaml.org,2002:float", "-.inf")
    # Use enough precision to preserve the original values (e.g. 1.5707963268)
    s = f"{value:.12g}"
    # Ensure it looks like a float (has a dot or e)
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return dumper.represent_scalar("tag:yaml.org,2002:float", s)


def main():
    # Register custom float representer for cleaner output
    yaml.add_representer(float, _float_representer, Dumper=yaml.Dumper)

    for task in TASKS:
        src_path = os.path.join(TABLE_DIR, task["src"])
        dst_path = os.path.join(TABLE_DIR, task["dst"])

        with open(src_path, "r") as f:
            cfg = yaml.safe_load(f)

        cfg = copy.deepcopy(cfg)
        apply_perturbations(cfg, task["perturb"])

        with open(dst_path, "w") as f:
            yaml.dump(cfg, f, Dumper=yaml.Dumper, default_flow_style=False, sort_keys=False, allow_unicode=True)

        print(f"Generated: {dst_path}")

        # Print perturbation summary
        for spec in task["perturb"]:
            name = spec["name"]
            if spec["type"] == "object":
                obj = _find_by_name(cfg.get("objects", []), name)
                p = obj["pos"]["ppos"]["p"]
                q = obj["pos"]["qpos"]
                print(f"  {name}: pos={[round(x, 6) for x in p]}, quat={[round(x, 6) for x in q]}")
            elif spec["type"] == "primitive":
                prim = _find_by_name(cfg["scene"]["primitives"], name)
                p = prim["pos"]["ppos"]["p"]
                q = prim["pos"]["qpos"]
                print(f"  {name}: pos={[round(x, 6) for x in p]}, quat={[round(x, 6) for x in q]}")


if __name__ == "__main__":
    main()
