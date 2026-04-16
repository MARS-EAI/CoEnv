"""
Camera Tools for VLM Observation

Provides CameraController for creating temporary SAPIEN cameras to capture
scene images from arbitrary viewpoints (orbit / zoom). Decoupled from the
main VLM control framework so it can be reused in different scripts.
"""

import numpy as np
import sapien
from typing import List

from mani_skill.utils import sapien_utils


# ------------------------------------------------------------------
# Color-space helpers
# ------------------------------------------------------------------

def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Convert linear-space RGB float values to sRGB float values.

    Uses the official sRGB piecewise transfer function.
    Input/output are both in [0, 1] range (values outside are clipped).
    """
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * np.power(linear, 1.0 / 2.4) - 0.055,
    )


def robust_color_pipeline(rgba: np.ndarray, debug: bool = False) -> np.ndarray:
    """Convert raw SAPIEN Color buffer to uint8 RGB, handling various formats.

    Depending on the SAPIEN version / shader configuration, ``get_picture("Color")``
    may return:
      - **uint8** in [0, 255] (already sRGB) – no conversion needed
      - **float32** in [0, 1] linear space (typical PBR)
      - **float32** with HDR values > 1.0 (bright lights, emissive surfaces)

    This function detects the data characteristics and applies the
    appropriate conversion.

    Parameters
    ----------
    rgba : np.ndarray – (H, W, 4) raw data from ``get_picture("Color")``
    debug : bool      – if True, print diagnostic info

    Returns
    -------
    np.ndarray – (H, W, 3) uint8 sRGB image
    """
    if debug:
        print(f"  [COLOR DEBUG] dtype={rgba.dtype}, shape={rgba.shape}, "
              f"min={rgba.min()}, max={rgba.max()}, "
              f"mean={float(rgba.mean()):.4f}")
        h, w = rgba.shape[:2]
        samples = [(h // 4, w // 4), (h // 2, w // 2), (3 * h // 4, 3 * w // 4)]
        for (r, c) in samples:
            px = rgba[r, c, :3]
            print(f"    pixel[{r},{c}] = R={px[0]} G={px[1]} B={px[2]}")

    # ------ uint8: already processed by SAPIEN, just strip alpha ------
    if rgba.dtype == np.uint8:
        if debug:
            print("  [COLOR DEBUG] uint8 input – using directly (strip alpha)")
        return rgba[:, :, :3].copy()

    # ------ float path (float16 / float32 / float64) ------------------
    rgb = rgba[:, :, :3].astype(np.float64)
    max_val = float(rgb.max())

    if max_val <= 0.0:
        if debug:
            print("  [COLOR DEBUG] All zeros – returning black image")
        return np.zeros(rgb.shape[:2] + (3,), dtype=np.uint8)

    if max_val > 2.0:
        # HDR data; Reinhard tone mapping then sRGB gamma
        if debug:
            print(f"  [COLOR DEBUG] HDR detected (max={max_val:.2f}), "
                  f"Reinhard + sRGB")
        rgb = np.clip(rgb, 0.0, None)
        rgb = rgb / (1.0 + rgb)
        rgb_out = linear_to_srgb(rgb)
    elif max_val > 1.05:
        # Slightly over 1.0 – clamp then sRGB
        if debug:
            print(f"  [COLOR DEBUG] Slightly over-range (max={max_val:.2f}), "
                  f"clamp + sRGB")
        rgb = np.clip(rgb, 0.0, 1.0)
        rgb_out = linear_to_srgb(rgb)
    else:
        # Standard linear [0, 1] – apply sRGB gamma
        if debug:
            print(f"  [COLOR DEBUG] Standard linear (max={max_val:.4f}), sRGB gamma")
        rgb = np.clip(rgb, 0.0, 1.0)
        rgb_out = linear_to_srgb(rgb)

    result = (rgb_out * 255.0).clip(0, 255).astype(np.uint8)

    if debug:
        print(f"  [COLOR DEBUG] Output: min={result.min()}, max={result.max()}, "
              f"mean={result.mean():.1f}")

    return result


# ------------------------------------------------------------------
# OpenAI function-calling tool definitions (schema only)
# ------------------------------------------------------------------

CAMERA_TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "CAMERA_ORBIT",
            "description": (
                "Rotate virtual camera around a center point to observe the scene. "
                "Does NOT affect robot state."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "yaw": {
                        "type": "number",
                        "description": (
                            "Horizontal angle (rad). "
                            "0=front, pi/2=left, pi=back, -pi/2=right"
                        ),
                    },
                    "pitch": {
                        "type": "number",
                        "description": (
                            "Pitch angle (rad). "
                            "0.3=near level, 0.8=medium, 1.2=top-down"
                        ),
                    },
                },
                "required": ["yaw", "pitch"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "CAMERA_ZOOM",
            "description": (
                "Zoom virtual camera in/out. Does NOT affect robot state."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "factor": {
                        "type": "number",
                        "description": (
                            "Zoom factor. >1 zoom in (e.g. 2.0), "
                            "<1 zoom out (e.g. 0.5)"
                        ),
                    },
                },
                "required": ["factor"],
            },
        },
    },
]

CAMERA_TOOL_NAMES = {"CAMERA_ORBIT", "CAMERA_ZOOM"}


# ------------------------------------------------------------------
# CameraController
# ------------------------------------------------------------------

class CameraController:
    """Virtual camera controller for VLM scene observation.

    Creates a temporary SAPIEN camera at the requested viewpoint,
    takes a snapshot, then destroys the camera entity.

    Parameters
    ----------
    env : gymnasium.Env
        The ManiSkill environment (wrapped by ``gym.make``).
    width, height : int
        Output image resolution.
    fov : float
        Vertical field of view (radians).
    initial_radius : float
        Initial orbit radius in metres.
    debug : bool
        If True, print colour-pipeline diagnostics for every snapshot.
    """

    def __init__(
        self,
        env,
        width: int = 640,
        height: int = 480,
        fov: float = 1.0,
        initial_radius: float = 0.4,
        debug: bool = False,
    ):
        self.env = env
        self.sub_scene = env.unwrapped.scene.sub_scenes[0]
        self.width = width
        self.height = height
        self.fov = fov
        self._radius = initial_radius
        self.debug = debug

    # ---- public API ------------------------------------------------

    # def capture_default(self, camera_name: str = "render_camera") -> np.ndarray:
    #     """Capture an image using the environment's built-in render camera.

    #     This is the simplest way to get a scene image — equivalent to
    #     ``env.render()`` / ``render_rgb_array()`` — but wrapped here so
    #     callers don't need to handle tensor→numpy conversion themselves.

    #     Parameters
    #     ----------
    #     camera_name : str
    #         Name of the human render camera registered in the environment.
    #         Defaults to ``"render_camera"``.

    #     Returns
    #     -------
    #     np.ndarray – (H, W, 3) uint8 sRGB image
    #     """
    #     image = self.env.unwrapped.render_rgb_array(camera_name=camera_name)
    #     if image is None:
    #         # fallback: use env.render() if render_mode is "rgb_array"
    #         image = self.env.render()
    #     if image is None:
    #         return np.zeros((self.height, self.width, 3), dtype=np.uint8)
    #     if hasattr(image, "cpu"):
    #         image = image[0].cpu().numpy()
    #     if image.dtype != np.uint8:
    #         image = (image * 255).clip(0, 255).astype(np.uint8)
    #     return image

    def orbit(
        self,
        yaw: float,
        pitch: float,
        center: List[float],
    ) -> np.ndarray:
        """Orbit the camera around *center* and return an RGB image.

        Parameters
        ----------
        yaw : float   – horizontal angle (rad)
        pitch : float – elevation angle (rad), clamped to [0.1, 1.4]
        center : list – [x, y, z] world coordinates to look at

        Returns
        -------
        np.ndarray – (H, W, 3) uint8 sRGB image
        """
        pitch = float(np.clip(pitch, 0.1, 1.4))
        r = self._radius
        eye = [
            center[0] + r * np.cos(pitch) * np.cos(yaw),
            center[1] + r * np.cos(pitch) * np.sin(yaw),
            center[2] + r * np.sin(pitch),
        ]
        return self._snapshot(eye, center)

    def zoom(
        self,
        factor: float,
        center: List[float],
        yaw: float = 0.0,
        pitch: float = 0.6,
    ) -> np.ndarray:
        """Zoom by adjusting the orbit radius temporarily, then take a snapshot.

        This is a ONE-TIME operation that does NOT persist. The next orbit() call
        will use the original radius.

        Parameters
        ----------
        factor : float – >1 zooms in, <1 zooms out
        center : list  – look-at point
        yaw, pitch     – current orbit angles

        Returns
        -------
        np.ndarray – (H, W, 3) uint8 sRGB image
        """
        # Temporarily compute zoomed radius without modifying self._radius
        temp_radius = float(np.clip(self._radius / factor, 0.12, 2.0))

        # Manually compute eye position with temporary radius
        pitch = float(np.clip(pitch, 0.1, 1.4))
        eye = [
            center[0] + temp_radius * np.cos(pitch) * np.cos(yaw),
            center[1] + temp_radius * np.cos(pitch) * np.sin(yaw),
            center[2] + temp_radius * np.sin(pitch),
        ]
        return self._snapshot(eye, center)

    @property
    def radius(self) -> float:
        """Current orbit radius (read-only convenience)."""
        return self._radius

    @radius.setter
    def radius(self, value: float):
        self._radius = float(np.clip(value, 0.12, 2.0))

    # ---- internals -------------------------------------------------

    def _snapshot(self, eye: List[float], target: List[float]) -> np.ndarray:
        """Create a temporary SAPIEN camera, render, and return uint8 RGB."""
        from sapien.render import RenderCameraComponent

        # Make hidden objects visible for the snapshot
        for obj in self.env.unwrapped._hidden_objects:
            obj.show_visual()

        entity = None
        try:
            cam_pose = sapien_utils.look_at(eye, target)

            cam = RenderCameraComponent(self.width, self.height)
            cam.set_fovy(self.fov, compute_x=True)
            cam.near = 0.01
            cam.far = 10.0

            entity = sapien.Entity()
            entity.add_component(cam)
            entity.name = "_vlm_tmp_cam"
            self.sub_scene.add_entity(entity)

            if hasattr(cam_pose, "sp"):
                cam.local_pose = cam_pose.sp
            else:
                cam.local_pose = cam_pose

            self.sub_scene.update_render()
            cam.take_picture()

            # ---- colour pipeline (robust) ----
            rgba = cam.get_picture("Color")  # (H, W, 4)
            return robust_color_pipeline(rgba, debug=self.debug)

        except Exception as e:
            print(f"[CameraController] snapshot failed: {e}")
            import traceback
            traceback.print_exc()
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)

        finally:
            if entity is not None:
                try:
                    self.sub_scene.remove_entity(entity)
                except Exception:
                    pass
            for obj in self.env.unwrapped._hidden_objects:
                obj.hide_visual()
