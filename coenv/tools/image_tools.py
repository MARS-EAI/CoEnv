"""
Image Processing Tools for VLM Integration

Provides utilities for capturing, encoding, and processing images for VLM APIs.
"""

import numpy as np
from PIL import Image
import base64
import io
from typing import Optional


def get_scene_image(env) -> np.ndarray:
    """获取当前场景的渲染图像
    
    Parameters
    ----------
    env : gymnasium.Env
        The ManiSkill environment
    
    Returns
    -------
    np.ndarray
        RGB image array (H, W, 3) uint8
    """
    image = env.render()
    if image is None:
        print("[Warning] env.render() 返回 None")
        image = np.zeros((512, 512, 3), dtype=np.uint8)
    elif hasattr(image, 'cpu'):
        # 如果是torch tensor
        image = image[0].cpu().numpy()
    return image


def encode_image_base64(image: np.ndarray, max_size: int = 1024, format: str = "PNG") -> str:
    """将numpy图像编码为base64字符串
    
    Parameters
    ----------
    image : np.ndarray
        Input image array
    max_size : int
        Maximum dimension (width or height) to resize to
    format : str
        Image format (PNG, JPEG, etc.)
    
    Returns
    -------
    str
        Base64 encoded image string
    """
    pil_image = Image.fromarray(image.astype(np.uint8))
    
    # 缩小图像以加快API响应
    w, h = pil_image.size
    if max(w, h) > max_size:
        ratio = max_size / max(w, h)
        new_size = (int(w * ratio), int(h * ratio))
        pil_image = pil_image.resize(new_size, Image.LANCZOS)
    
    buffer = io.BytesIO()
    pil_image.save(buffer, format=format)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')


def save_debug_image(image: np.ndarray, filepath: str):
    """保存调试图像
    
    Parameters
    ----------
    image : np.ndarray
        Input image array
    filepath : str
        Path to save the image
    """
    import os
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    pil_image = Image.fromarray(image.astype(np.uint8))
    pil_image.save(filepath)


def create_image_message(image_base64: str, format: str = "png") -> dict:
    """创建OpenAI API格式的图像消息
    
    Parameters
    ----------
    image_base64 : str
        Base64 encoded image
    format : str
        Image format (png, jpeg, etc.)
    
    Returns
    -------
    dict
        OpenAI API image message dict
    """
    return {
        "type": "image_url",
        "image_url": {
            "url": f"data:image/{format};base64,{image_base64}"
        }
    }
