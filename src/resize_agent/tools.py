"""
Resizing tools: padding operations and utilities
"""
import cv2
import numpy as np
from PIL import Image
from typing import Tuple, Optional


def naive_resize(image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """
    暴力resize：直接拉伸到目标尺寸
    
    Args:
        image: 输入图像 (H, W, C)
        target_size: 目标尺寸 (width, height)
    
    Returns:
        resize后的图像
    """
    target_w, target_h = target_size
    resized = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    return resized


def calculate_aspect_ratio(size: Tuple[int, int]) -> float:
    """计算宽高比"""
    width, height = size
    return width / height


def calculate_padding_for_aspect_ratio(
    original_size: Tuple[int, int],
    target_aspect_ratio: float,
    placement: str = "center"
) -> Tuple[int, int, int, int]:
    """
    计算padding值以达到目标宽高比
    
    Args:
        original_size: 原始尺寸 (width, height)
        target_aspect_ratio: 目标宽高比
        placement: 原图放置位置
    
    Returns:
        (top, bottom, left, right) padding像素值
    """
    orig_w, orig_h = original_size
    orig_ratio = orig_w / orig_h
    
    if orig_ratio > target_aspect_ratio:
        # 原图更宽，需要上下padding
        new_h = int(orig_w / target_aspect_ratio)
        total_padding = new_h - orig_h
        
        if placement == "center":
            top = total_padding // 2
            bottom = total_padding - top
            left = right = 0
        elif placement == "top":
            top = 0
            bottom = total_padding
            left = right = 0
        elif placement == "bottom":
            top = total_padding
            bottom = 0
            left = right = 0
        else:
            top = bottom = total_padding // 2
            left = right = 0
    else:
        # 原图更高，需要左右padding
        new_w = int(orig_h * target_aspect_ratio)
        total_padding = new_w - orig_w
        
        if placement == "center":
            left = total_padding // 2
            right = total_padding - left
            top = bottom = 0
        elif placement == "left":
            left = 0
            right = total_padding
            top = bottom = 0
        elif placement == "right":
            left = total_padding
            right = 0
            top = bottom = 0
        else:
            left = right = total_padding // 2
            top = bottom = 0
    
    return (top, bottom, left, right)


def apply_padding(
    image: np.ndarray,
    padding: Tuple[int, int, int, int],
    padding_color: str = "black"
) -> np.ndarray:
    """
    对图像应用padding
    
    Args:
        image: 输入图像
        padding: (top, bottom, left, right)
        padding_color: 'black', 'white', 'mirror', 'blur'
    
    Returns:
        padding后的图像
    """
    top, bottom, left, right = padding
    
    if padding_color == "black":
        padded = cv2.copyMakeBorder(image, top, bottom, left, right, 
                                   cv2.BORDER_CONSTANT, value=[0, 0, 0])
    elif padding_color == "white":
        padded = cv2.copyMakeBorder(image, top, bottom, left, right,
                                   cv2.BORDER_CONSTANT, value=[255, 255, 255])
    elif padding_color == "mirror":
        padded = cv2.copyMakeBorder(image, top, bottom, left, right,
                                   cv2.BORDER_REFLECT_101)
    elif padding_color == "blur":
        # 使用复制边缘后高斯模糊
        padded = cv2.copyMakeBorder(image, top, bottom, left, right,
                                   cv2.BORDER_REPLICATE)
        # 只模糊padding区域
        h, w = image.shape[:2]
        if top > 0:
            padded[:top, :] = cv2.GaussianBlur(padded[:top, :], (51, 51), 0)
        if bottom > 0:
            padded[top+h:, :] = cv2.GaussianBlur(padded[top+h:, :], (51, 51), 0)
        if left > 0:
            padded[:, :left] = cv2.GaussianBlur(padded[:, :left], (51, 51), 0)
        if right > 0:
            padded[:, left+w:] = cv2.GaussianBlur(padded[:, left+w:], (51, 51), 0)
    else:
        # 默认黑色
        padded = cv2.copyMakeBorder(image, top, bottom, left, right,
                                   cv2.BORDER_CONSTANT, value=[0, 0, 0])
    
    return padded


def resize_with_padding(
    image: np.ndarray,
    target_size: Tuple[int, int],
    padding_strategy: dict
) -> np.ndarray:
    """
    使用padding策略resize图像到目标尺寸
    
    Args:
        image: 输入图像
        target_size: 目标尺寸 (width, height)
        padding_strategy: 包含padding_values, padding_color, original_placement的字典
    
    Returns:
        处理后的图像
    """
    padding_values = padding_strategy['padding_values']
    padding_color = padding_strategy.get('padding_color', 'black')
    
    # 1. 先应用padding
    padded = apply_padding(image, padding_values, padding_color)
    
    # 2. 然后resize到目标尺寸
    target_w, target_h = target_size
    result = cv2.resize(padded, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    
    return result


def save_image(image: np.ndarray, path: str):
    """保存图像"""
    if image.dtype != np.uint8:
        image = (image * 255).astype(np.uint8) if image.max() <= 1 else image.astype(np.uint8)
    
    # OpenCV uses BGR, convert to RGB for PIL
    if len(image.shape) == 3 and image.shape[2] == 3:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        image_rgb = image
    
    pil_image = Image.fromarray(image_rgb)
    pil_image.save(path)


def load_image(path: str) -> np.ndarray:
    """加载图像"""
    image = cv2.imread(path)
    if image is None:
        raise ValueError(f"Failed to load image from {path}")
    return image
