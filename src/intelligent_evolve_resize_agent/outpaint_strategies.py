"""
Outpainting strategies: 不同的outpainting实现方法
"""
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Tuple, List
from .tools import save_image, load_image, GeminiGenerationTool
from src.utils.colored_logger import log_info, log_warning, log_success, log_save
from datetime import datetime
from .schema import IntelligentOutpainting
from src.utils.multi_modal_utils import create_multimodal_message
from pydantic import BaseModel

def alpha_blend_strips(strip1: np.ndarray, strip2: np.ndarray, blend_width: int, direction: str) -> np.ndarray:
    """
    使用alpha blending混合两个条带的重叠区域
    
    Args:
        strip1: 第一个条带（已有内容）
        strip2: 第二个条带（新生成内容）
        blend_width: 混合区域宽度
        direction: 混合方向 ('horizontal' 或 'vertical')
    
    Returns:
        混合后的条带
    """
    if direction == 'horizontal':
        # 水平混合（左右拼接）
        h = strip1.shape[0]
        alpha = np.linspace(0, 1, blend_width).reshape(1, -1, 1)
        alpha = np.repeat(alpha, h, axis=0)
        
        overlap1 = strip1[:, -blend_width:].astype(float)
        overlap2 = strip2[:, :blend_width].astype(float)
        
        blended = (overlap1 * (1 - alpha) + overlap2 * alpha).astype(np.uint8)
        
        result = np.hstack([
            strip1[:, :-blend_width],
            blended,
            strip2[:, blend_width:]
        ])
    else:
        # 垂直混合（上下拼接）
        w = strip1.shape[1]
        alpha = np.linspace(0, 1, blend_width).reshape(-1, 1, 1)
        alpha = np.repeat(alpha, w, axis=1)
        
        overlap1 = strip1[-blend_width:, :].astype(float)
        overlap2 = strip2[:blend_width, :].astype(float)
        
        blended = (overlap1 * (1 - alpha) + overlap2 * alpha).astype(np.uint8)
        
        result = np.vstack([
            strip1[:-blend_width, :],
            blended,
            strip2[blend_width:, :]
        ])
    
    return result


def calculate_optimal_piece_size(
    current_size: Tuple[int, int],
    remaining_extension: int,
    direction: str,
    min_context_ratio: float = 0.5
) -> Tuple[int, int]:
    """
    计算渐进式outpainting的最优piece尺寸
    
    Args:
        current_size: 当前图像尺寸 (w, h)
        remaining_extension: 剩余需要扩展的像素
        direction: 扩展方向 ('left', 'right', 'top', 'bottom')
        min_context_ratio: 最小上下文占比（原始内容应占piece的比例）
    
    Returns:
        piece的尺寸 (piece_w, piece_h)
    """
    w, h = current_size
    
    if direction in ['left', 'right']:
        # 横向扩展
        # piece高度 = 原图高度
        piece_h = h
        
        # piece宽度：原图宽度 + 本次扩展宽度
        # 要求：原图宽度 / piece宽度 >= min_context_ratio
        # 即：w / (w + extension) >= 0.5
        # 解得：extension <= w
        max_extension = int(w / min_context_ratio - w)
        
        # 同时考虑生成区域尽量接近正方形
        # 理想情况：piece_w ≈ piece_h
        ideal_extension = max(0, h - w)
        
        # 取较小值，但至少扩展一些
        extension = min(remaining_extension, max_extension, max(ideal_extension, w))
        extension = max(extension, min(remaining_extension, 100))  # 至少100px
        
        piece_w = w + extension
        
        return (piece_w, piece_h)
    
    else:
        # 纵向扩展
        piece_w = w
        
        max_extension = int(h / min_context_ratio - h)
        ideal_extension = max(0, w - h)
        
        extension = min(remaining_extension, max_extension, max(ideal_extension, h))
        extension = max(extension, min(remaining_extension, 100))
        
        piece_h = h + extension
        
        return (piece_w, piece_h)


async def progressive_outpaint_single_direction(
    prompt: str,
    image: np.ndarray,
    target_extension: int,
    direction: str,
    generation_tool: GeminiGenerationTool,
    output_dir: Path,
    model: str = "gemini-2.5-flash-image",
    overlap_ratio: float = 0.0,
    llm=None,
) -> np.ndarray:
    """
    单方向渐进式outpainting（支持大范围扩展）
    
    Args:
        image: 当前图像
        target_extension: 目标扩展像素数
        direction: 扩展方向 ('left', 'right', 'top', 'bottom')
        outpaint_prompt: 生成提示词
        generation_tool: 图像生成工具
        output_dir: 输出目录
        model: 模型名称
        overlap_ratio: 重叠区域占原图的比例（用于提供上下文）
    
    Returns:
        扩展后的图像
    """
    current_img = image.copy()
    h, w = current_img.shape[:2]
    remaining = target_extension
    step = 0
    
    log_info(f"🔄 [PROGRESSIVE] Direction: {direction}, Target extension: {target_extension}px")
    
    while remaining > 0:
        step += 1
        h_curr, w_curr = current_img.shape[:2]
        
        # 计算overlap大小（至少包含原图的30%作为上下文）
        if direction in ['left', 'right']:
            overlap_size = max(int(w_curr * overlap_ratio), 200)
            overlap_size = min(overlap_size, w_curr - 50)  # 不能太大
        else:
            overlap_size = max(int(h_curr * overlap_ratio), 200)
            overlap_size = min(overlap_size, h_curr - 50)
        
        # 计算本次扩展大小
        if direction in ['left', 'right']:
            max_extension_this_step = int(w_curr * 0.8)  # 最多扩展80%
        else:
            max_extension_this_step = int(h_curr * 0.8)
        
        extension_this_step = min(remaining, max_extension_this_step)
        
        log_info(f"📍 [STEP {step}] Extending {extension_this_step}px (remaining: {remaining}px, overlap: {overlap_size}px)")
        
        # 提取用于生成的区域
        if direction == 'right':
            # 右侧扩展：取原图右侧overlap + 新区域
            context = current_img[:, -overlap_size:]
            piece_w = overlap_size + extension_this_step
            piece_h = h_curr
            
            piece_input = np.zeros((piece_h, piece_w, 3), dtype=np.uint8)
            piece_input[:, :overlap_size] = context
            piece_input[:, overlap_size:] = 0  # 灰色待生成区域
            
            direction_desc = "right side"
            context_desc = "The LEFT part is the existing image"
            
        elif direction == 'left':
            context = current_img[:, :overlap_size]
            piece_w = extension_this_step + overlap_size
            piece_h = h_curr
            
            piece_input = np.zeros((piece_h, piece_w, 3), dtype=np.uint8)
            piece_input[:, -overlap_size:] = context
            piece_input[:, :-overlap_size] = 0
            
            direction_desc = "left side"
            context_desc = "The RIGHT part is the existing image"
            
        elif direction == 'bottom':
            context = current_img[-overlap_size:, :]
            piece_h = overlap_size + extension_this_step
            piece_w = w_curr
            
            piece_input = np.zeros((piece_h, piece_w, 3), dtype=np.uint8)
            piece_input[:overlap_size, :] = context
            piece_input[overlap_size:, :] = 0
            
            direction_desc = "bottom"
            context_desc = "The TOP part is the existing image"
            
        else:  # top
            context = current_img[:overlap_size, :]
            piece_h = extension_this_step + overlap_size
            piece_w = w_curr
            
            piece_input = np.zeros((piece_h, piece_w, 3), dtype=np.uint8)
            piece_input[-overlap_size:, :] = context
            piece_input[:-overlap_size, :] = 0
            
            direction_desc = "top"
            context_desc = "The BOTTOM part is the existing image"
        
        # 保存piece用于生成
        timestamp = datetime.now().strftime("%H%M%S%f")
        temp_path = output_dir / f"temp_{direction}_step{step}_{timestamp}.jpg"
        save_image(piece_input, str(temp_path))
        log_save(f"💾 [PIECE INPUT] {temp_path}")
        
        # 构造prompt（强调保持原始内容不变）
        piece_prompt = f"""OUTPAINT TASK: Extend the image on the {direction_desc}.

CONTENT INSTRUCTION:
{prompt}

CONTEXT:
{context_desc} - this is the ORIGINAL content that MUST remain COMPLETELY UNCHANGED.
The black area needs to be filled with new content.

CRITICAL RULES:
1. DO NOT modify, move, or alter the existing image content in ANY way
2. Generate ONLY in the black area
3. Ensure seamless transition and style consistency
4. Match lighting, perspective, and artistic style of the original
5. The new content should naturally extend from the existing edge

FORBIDDEN:
- Changing colors, objects, or details in the existing part
- Moving or distorting the original content
- Creating discontinuities at the boundary"""
        
        log_info(f"📝 [PROMPT] {piece_prompt[:200]}...")
        
        # 生成
        ratio_str = generation_tool.find_nearest_ratio(piece_w / piece_h)
        log_info(f"🎨 [GENERATE] Piece size: {piece_w}x{piece_h}, Model ratio: {ratio_str}")
        
        generated_pil = generation_tool.generate_image(
            text_prompt=piece_prompt,
            image_paths=[str(temp_path)],
            target_ratio=ratio_str,
            temperature=0.7,
            model=model
        )
        
        # 调整到目标尺寸
        generated_pil = generated_pil.resize((piece_w, piece_h))
        generated_np = np.array(generated_pil)
        
        # 保存生成结果
        result_path = output_dir / f"generated_{direction}_step{step}_{timestamp}.jpg"
        save_image(generated_np, str(result_path))
        log_save(f"✅ [GENERATED] {result_path}")
        
        # 拼接：使用alpha blending
        blend_width = min(overlap_size // 2, 50)  # 混合区域宽度
        
        if direction == 'right':
            # 提取新生成的部分（去掉overlap）
            new_content = generated_np[:, overlap_size-blend_width:]
            # Alpha blend
            current_img = alpha_blend_strips(current_img, new_content, blend_width, 'horizontal')
            
        elif direction == 'left':
            new_content = generated_np[:, :extension_this_step+blend_width]
            current_img = alpha_blend_strips(new_content, current_img, blend_width, 'horizontal')
            
        elif direction == 'bottom':
            new_content = generated_np[overlap_size-blend_width:, :]
            current_img = alpha_blend_strips(current_img, new_content, blend_width, 'vertical')
            
        else:  # top
            new_content = generated_np[:extension_this_step+blend_width, :]
            current_img = alpha_blend_strips(new_content, current_img, blend_width, 'vertical')
        
        remaining -= extension_this_step
        log_success(f"✅ [STEP {step}] Stitched, new size: {current_img.shape[1]}x{current_img.shape[0]}")
    
    log_success(f"🎉 [PROGRESSIVE DONE] Final size: {current_img.shape[1]}x{current_img.shape[0]}")
    return current_img


async def outpaint_separate_and_stitch(
    outpaint_plan: IntelligentOutpainting,
    image: np.ndarray,
    padding: Tuple[int, int, int, int],
    placement: str,
    outpaint_prompt: str,
    generation_tool: GeminiGenerationTool,
    output_dir: Path,
    model: str = "gemini-2.5-flash-image",
    llm=None
) -> np.ndarray:
    """
    改进的分离生成+拼接策略：
    - 自动检测是否需要渐进式生成（大扩展）
    - 使用更大的overlap提供充足上下文
    - 使用alpha blending平滑拼接
    
    Args:
        image: 原始图像
        padding: (top, bottom, left, right) 需要扩展的像素
        placement: 原图放置位置
        outpaint_prompt: 生成提示词
        generation_tool: 图像生成工具
        output_dir: 输出目录
        model: 模型名称
    
    Returns:
        拼接后的完整图像
    """
    h, w = image.shape[:2]
    top, bottom, left, right = padding
    
    log_info(f"🔪 [SEPARATE] Using improved separate generation strategy")
    log_info(f"📐 [PADDING] top={top}, bottom={bottom}, left={left}, right={right}")
    
    current_img = image.copy()
    
    # 按顺序处理：top -> bottom -> left -> right
    directions = [
        ('top', top),
        ('bottom', bottom),
        ('left', left),
        ('right', right)
    ]
    
    for direction, extension in directions:
        if extension == 0:
            continue
        
        h_curr, w_curr = current_img.shape[:2]
        
        # 判断是否需要渐进式
        if direction in ['left', 'right'] and extension > h_curr * 0.5:
            # 使用渐进式
            current_img = await progressive_outpaint_single_direction(
                prompt=outpaint_plan.outpainting_prompt,
                image=current_img,
                target_extension=extension,
                direction=direction,
                outpaint_prompt=outpaint_prompt,
                generation_tool=generation_tool,
                output_dir=output_dir,
                model=model,
                overlap_ratio=0.0,
                llm=llm,
            )
        elif direction in ['top', 'bottom'] and extension > w_curr * 0.5:
            # 使用渐进式
            current_img = await progressive_outpaint_single_direction(
                prompt=outpaint_plan.outpainting_prompt,
                image=current_img,
                target_extension=extension,
                direction=direction,
                outpaint_prompt=outpaint_prompt,
                generation_tool=generation_tool,
                output_dir=output_dir,
                model=model,
                overlap_ratio=0.0,
                llm=llm,
            )
        else:
            # 使用单次生成（改进版：更大overlap）
            current_img = await _single_pass_outpaint(
                prompt=outpaint_plan.outpainting_prompt,
                image=current_img,
                extension=extension,
                direction=direction,
                # outpaint_prompt=outpaint_prompt,
                generation_tool=generation_tool,
                output_dir=output_dir,
                model=model,
                overlap_ratio=0.0,
                llm=llm,
            )
    
    return current_img


async def _single_pass_outpaint(
    prompt: str,
    image: np.ndarray,
    extension: int,
    direction: str,
    generation_tool: GeminiGenerationTool,
    output_dir: Path,
    model: str,
    overlap_ratio: float = 0.0,
    llm=None,
) -> np.ndarray:
    """
    单次生成outpainting（改进版：更大overlap + alpha blending）
    """
    h, w = image.shape[:2]

    # 得到方形的待outpaint区域

    if direction in ['left', 'right']:
        piece_h = h 
        piece_w = piece_h
    elif direction in ['top', 'bottom']:
        piece_w = w
        piece_h = piece_w
    padding_size = int(piece_w * overlap_ratio)
    log_info(f"⚡ [SINGLE-PASS] Direction: {direction}, Extension: {extension}px, Overlap: {padding_size}px, pieces {piece_w}x{piece_h}")
    
    # 创建生成区域 - Improved with Reflection Padding
    if direction == 'top':
        content_size = piece_h - extension
        context = image[:content_size, :]
        piece_input = np.zeros((piece_h, piece_w, 3), dtype=np.uint8)
        piece_input[-content_size:, :] = context
        piece_input[:extension, :] = 128
        piece_mask = np.zeros((piece_h, piece_w, 3), dtype=np.uint8)
        piece_mask[-content_size:, :] = 0
        piece_mask[:extension, :] = 255
        
    elif direction == 'bottom':
        content_size = piece_h - extension
        context = image[-content_size:, :]
        piece_input = np.zeros((piece_h, piece_w, 3), dtype=np.uint8)
        piece_input[:content_size, :] = context
        piece_input[content_size:, :] = 128
        
        piece_mask = np.zeros((piece_h, piece_w, 3), dtype=np.uint8)
        piece_mask[:content_size, :] = 0
        piece_mask[content_size:, :] = 255

        
    elif direction == 'left':
        content_size = piece_w - extension
        context = image[:, :content_size]
        piece_input = np.zeros((piece_h, piece_w, 3), dtype=np.uint8)
        piece_input[:, -content_size:] = context
        piece_input[:, :extension] = 128

        piece_mask = np.zeros((piece_h, piece_w, 3), dtype=np.uint8)
        piece_mask[:, -content_size:] = 0
        piece_mask[:, :extension] = 255
        
    
    elif direction == 'right':
        content_size = piece_w - extension
        context = image[:, -content_size:]
        piece_input = np.zeros((piece_h, piece_w, 3), dtype=np.uint8)
        piece_input[:, :content_size] = context
        piece_input[:, content_size:] = 128

        piece_mask = np.zeros((piece_h, piece_w, 3), dtype=np.uint8)
        piece_mask[:, :content_size] = 0
        piece_mask[:, content_size:] = 255
        
    padding_size = 0
    if overlap_ratio > 0.0:
        padding_size = int(piece_w * overlap_ratio)
        temp_piece = piece_input
        piece_input = np.zeros((piece_h + 2 * padding_size, piece_w + 2 * padding_size, 3), dtype=np.uint8) 
        piece_input[padding_size:-padding_size, padding_size:-padding_size] = temp_piece
        temp_mask = piece_mask
        piece_mask = np.ones((piece_h + 2 * padding_size, piece_w + 2 * padding_size, 3), dtype=np.uint8) * 255
        piece_mask[padding_size:-padding_size, padding_size:-padding_size] = temp_mask

    # 保存
    timestamp = datetime.now().strftime("%H%M%S%f")
    temp_path = output_dir / f"temp_{direction}_{timestamp}.jpg"
    save_image(piece_input, str(temp_path))
    log_save(f"save temp piece input to {temp_path}")
    temp_mask_path = output_dir / f"temp_mask_{direction}_{timestamp}.jpg"
    save_image(piece_mask, str(temp_mask_path))
    log_save(f"save temp piece mask to {temp_mask_path}")
    
  
    # generate outpaint prompt
    piece_prompt = f"""You are performing an outpainting task, Please analyze the image content, generate detail instruction to fill the gray area. Ensure the original content and the seamessly integration. 
    
    Generation the outpainting prompt only, be detail ."""

    msgs = create_multimodal_message(
        text=piece_prompt,
        image_data=[str(temp_path)]
    )
    
    outpaint_prompt = await llm.ainvoke([msgs])
    outpaint_prompt = outpaint_prompt.text
    # log_info(f"🎨 [OUTPAINT PROMPT] {outpaint_prompt}")
    # prompt = f"Image 1 is the image to be outpainted, image 2 is the masked area{outpaint_prompt}, please outpaint the image 1 in the masked area."
    # default 1:1 
    generated_pil = generation_tool.generate_image(
        text_prompt=f"{outpaint_prompt}",
        image_paths=[str(temp_path)],
        model=model,
        temperature=0.7
    )
    temp_edited_path = output_dir / f"outpainted_{direction}_{timestamp}.jpg"

    generated_pil = generated_pil.resize((piece_w + 2*padding_size, piece_h + 2*padding_size))
    generated_pil.save(str(temp_edited_path))
    log_save(f"save tmp generated image to {temp_edited_path}")
    generated_np = np.array(generated_pil)
    generated_np = cv2.cvtColor(generated_np, cv2.COLOR_RGB2BGR)
    
    # 拼接（使用alpha blending）
    blend_width = min(max(extension // 3, 20), 50)
    
    if direction == 'top':
        # new_content contains extension area + blend_width context
        new_content = generated_np[padding_size : padding_size + extension + blend_width, padding_size : padding_size + piece_w]
        result = alpha_blend_strips(new_content, image, blend_width, 'vertical')
    elif direction == 'bottom':
        content_size = piece_h - extension
        new_content = generated_np[padding_size + content_size - blend_width : padding_size + piece_h, padding_size : padding_size + piece_w]
        result = alpha_blend_strips(image, new_content, blend_width, 'vertical')
    elif direction == 'left':
        new_content = generated_np[padding_size : padding_size + piece_h, padding_size : padding_size + extension + blend_width]
        result = alpha_blend_strips(new_content, image, blend_width, 'horizontal')
    else:  # right
        content_size = piece_w - extension
        new_content = generated_np[padding_size : padding_size + piece_h, padding_size + content_size - blend_width : padding_size + piece_w]
        result = alpha_blend_strips(image, new_content, blend_width, 'horizontal')
    
    log_success(f"✅ [SINGLE-PASS] New size: {result.shape[1]}x{result.shape[0]}")
    return result
