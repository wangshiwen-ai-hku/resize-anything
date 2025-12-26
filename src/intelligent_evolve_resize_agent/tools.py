"""
Resizing tools: padding operations and utilities
"""
import cv2
import numpy as np
from PIL import Image
from typing import Tuple, Optional
from google import genai
from google.genai import types
from google.genai.types import HttpOptions, Part, FinishReason
import os
from dotenv import load_dotenv
load_dotenv()
from src.utils.colored_logger import log_success, log_error, log_info
from typing import List
import io
from google import genai
from google.genai.types import (
    RawReferenceImage,
    MaskReferenceImage,
    MaskReferenceConfig,
    EditImageConfig,
)

global genai_client

try:
    if os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "False") == "True":
        genai_client = genai.Client(http_options=HttpOptions(api_version="v1"))
    else:
        genai_client = genai.Client()
except Exception as e:
    raise RuntimeError("Failed to initialize Google GenAI client") from e


class GeminiGenerationTool:

    def __init__(self, model: str = "gemini-3-pro-image-preview"):
        self.client = genai_client
        self.model = model
        self.valid_ratio  = {
            "1:1": 1.0, "3:2": 1.5, "2:3": 2/3, "3:4": 0.75, "4:3": 4/3,
            "4:5": 0.8, "5:4": 1.25, "9:16": 9/16, "16:9": 16/9, "21:9": 21/9
        }
        
    def find_nearest_ratio(self, target_ratio: float) -> str:
        """
        Find the nearest supported ratio string for the model.
        """
        best_ratio_str = "1:1"
        min_diff = float('inf')
        
        for ratio_str, ratio_val in self.valid_ratio.items():
            diff = abs(ratio_val - target_ratio)
            if diff < min_diff:
                min_diff = diff
                best_ratio_str = ratio_str
        
        return best_ratio_str

    def _save_bytes_to_png(self, image_bytes: bytes):
        """Return a PIL.Image created from raw image bytes. Do not leave temp files behind."""
        try:
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            return img
        except Exception:
            # as a last resort, try to load via PIL's alternative
            from PIL import Image as PILImage
            img = PILImage.open(io.BytesIO(image_bytes)).convert("RGB")
            return img
        
    def generate_image(self, text_prompt: str, image_paths: List[str], target_ratio: str = "1:1", temperature: float = 0.7, model=None) -> Image.Image:
        """
        generation image with prompt and target ratio string (e.g. "1:1").
        """
        content = []
        if  model is None:
            model = self.model
        for p in image_paths:
            with open(p, "rb") as f:
                image_bytes = f.read()
            mime_type = 'image/png' if str(p).lower().endswith('.png') else 'image/jpeg'
            content.append(
                Part.from_bytes(data=image_bytes, mime_type=mime_type))
        content.append(text_prompt)
        log_info(f"Generating image with prompt: {text_prompt} and target ratio: {target_ratio}, reference_image paths {image_paths}")
        response = self.client.models.generate_content(
            model=model,
            contents=content,
            config=types.GenerateContentConfig(
                        candidate_count=1,
                        temperature=temperature,
                        image_config=types.ImageConfig(
                            aspect_ratio=target_ratio,
                        ),
                    ),
                )
        generated_image_data = None
        for part in response.candidates[0].content.parts:
            if getattr(part, 'inline_data', None):
                generated_image_data = part.inline_data.data
                break

        if generated_image_data:
            img = self._save_bytes_to_png(generated_image_data)
            log_success(f"Gemini image returned as PIL.Image size={getattr(img, 'size', None)}")
            return img
        else:
            log_error('No image data found in Gemini response')
            raise RuntimeError('No image data found in Gemini response')
        
    def outpaint_image(self, text_prompt: str, image_paths: List[str], target_ratio: str = "1:1", temperature: float = 0.0, model="imagen-3.0-capability-001") -> Image.Image:
        """
        generation image with imagegen4
        """
        raw_ref_image = RawReferenceImage(
        reference_image=Image.open(image_paths[0]), reference_id=0
        )
        mask_ref_image = MaskReferenceImage(
        reference_id=1,
        reference_image=Image.open(image_paths[1]),
        config=MaskReferenceConfig(
            mask_mode="MASK_MODE_USER_PROVIDED",
            mask_dilation=0.03,
        ),
    )

        prompt = text_prompt
        edited_image = self.client.models.edit_image(
            model=model,
            prompt=prompt,
            reference_images=[raw_ref_image, mask_ref_image],
            config=EditImageConfig(
                edit_mode="EDIT_MODE_OUTPAINT",
                number_of_images=1,
                safety_filter_level="BLOCK_MEDIUM_AND_ABOVE",
                person_generation="ALLOW_ADULT",
            ),
        )

        return edited_image




        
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


def calculate_aspect_ratio(size: Tuple[int, int] | str) -> float:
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
