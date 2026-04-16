"""
Tools package for VLM-driven robot manipulation

Provides modular tools for:
- Camera control and scene observation
- Robot action execution and state queries
- Image processing and encoding
- Task configurations for multi-arm tasks
"""

from .camera_tools import CameraController, CAMERA_TOOL_DEFINITIONS, CAMERA_TOOL_NAMES
from .robot_tools import RobotController, MultiArmRobotController, ROBOT_TOOL_DEFINITIONS, ROBOT_TOOL_NAMES
from .image_tools import (
    get_scene_image,
    encode_image_base64,
    save_debug_image,
    create_image_message,
)
from .task_configs import (
    TaskConfig,
    RobotConfig,
    ObjectConfig,
    TASK_CONFIGS,
    get_task_config,
    list_available_tasks,
)

__all__ = [
    # Camera
    "CameraController",
    "CAMERA_TOOL_DEFINITIONS",
    "CAMERA_TOOL_NAMES",
    # Robot
    "RobotController",
    "MultiArmRobotController",
    "ROBOT_TOOL_DEFINITIONS",
    "ROBOT_TOOL_NAMES",
    # Image
    "get_scene_image",
    "encode_image_base64",
    "save_debug_image",
    "create_image_message",
    # Task Configs
    "TaskConfig",
    "RobotConfig",
    "ObjectConfig",
    "TASK_CONFIGS",
    "get_task_config",
    "list_available_tasks",
]
