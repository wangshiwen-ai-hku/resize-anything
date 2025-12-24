from langgraph.graph import StateGraph, END
from .schema import (
    State, CompositionAnalysis, ResizeDefectAnalysis, 
    PaddingStrategy, GenerationPrompt, ResizePlan
)
from .tools import (
    naive_resize, calculate_aspect_ratio, 
    calculate_padding_for_aspect_ratio, apply_padding,
    resize_with_padding, save_image, load_image
)
from src.config.manager import ConfigManager
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage
import cv2
import numpy as np
from pathlib import Path
from dataclasses import asdict
from dotenv import load_dotenv

from src.utils.colored_logger import init_default_logger, log_info, log_error, log_warning, log_success
from src.utils.multi_modal_utils import create_multimodal_message
from src.utils.image_generation import image_generation_tool
from typing import Tuple
# Initialize
init_default_logger(__name__)
config_path = Path(__file__).parent / "config.yaml"
config = ConfigManager(config_path)
load_dotenv()

graph = StateGraph(State)

def calculate_target_size(original_size: Tuple[int, int], target_ratio: str) -> Tuple[int, int]:
    """计算目标尺寸
    target_ratio = "x:y"
    """
    width, height = original_size
    x, y = target_ratio.split(":")
    x = int(x)
    y = int(y)
    target_ratio = x / y
    original_ratio = width / height
    if original_ratio > target_ratio:
        target_size = (width, int(width / target_ratio))
    else:
        target_size = (int(height * target_ratio), height)
    return target_size

def init_node(state: State):
    """初始化节点：加载图像，计算基础信息"""
    image_path = state["input_image_path"]
    target_ratio = state["target_ratio"]
    
    log_info(f"Loading image: {image_path}")
    image = load_image(image_path)
    
    h, w = image.shape[:2]
    original_size = (w, h)
    target_size = calculate_target_size(original_size, target_ratio)
    
    log_info(f"Original size: {original_size}, Target size: {target_size}")
    # 保存初始状态到JSON
    import json
    from datetime import datetime
    
    state_json = {
        "timestamp": datetime.now().isoformat(),
        "input_image_path": image_path,
        "original_size": list(original_size),
        "target_size": target_size,
    }
    
    json_path = Path(state["output_dir"]) / "state_init.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(state_json, f, indent=2)
    
    return {
        "input_image": image,
        "original_size": original_size,
        "target_size": target_size,
        # "padding_values": padding_values,
    }


async def analyze_composition_node(state: State):
    """分析原图构图"""
    log_info("Analyzing image composition...")
    
    agent_config = config.get_agent_config("composition_analyzer", "core")
    agent = init_chat_model(**asdict(agent_config.model))
    structured_agent = agent.with_structured_output(CompositionAnalysis)
    
    image_path = state["input_image_path"]
    
    msgs = [
        SystemMessage(content=agent_config.prompt),
        create_multimodal_message(
            text="Analyze this image's composition:",
            image_data=[image_path]
        )
    ]
    
    composition: CompositionAnalysis = await structured_agent.ainvoke(msgs)
    log_info(f"Composition: {composition.main_subject} at {composition.subject_position}")
    
    # 保存composition分析到JSON
    import json
    json_path = Path(state["output_dir"]) / "state_composition.json"
    with open(json_path, "w") as f:
        json.dump(composition.model_dump(), f, indent=2)
    
    return {"composition_analysis": composition}


async def analyze_defects_node(state: State):
    """分析暴力resize的缺陷"""
    log_info("Analyzing naive resize defects...")
    
    # 生成暴力resize结果
    image = state["input_image"]
    target_size = state["target_size"]
    naive_resized = naive_resize(image, target_size)
    
    # 保存临时文件用于分析
    temp_dir = Path(state["output_dir"]) / "temp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    naive_path = temp_dir / "naive_resize.jpg"
    save_image(naive_resized, str(naive_path))
    
    # 使用agent分析
    agent_config = config.get_agent_config("defect_analyzer", "core")
    agent = init_chat_model(**asdict(agent_config.model))
    structured_agent = agent.with_structured_output(ResizeDefectAnalysis)
    
    original_size = state["original_size"]
    
    prompt_text = agent_config.prompt.format(
        original_size=f"{original_size[0]}x{original_size[1]}",
        target_size=f"{target_size[0]}x{target_size[1]}"
    )
    
    msgs = [
        SystemMessage(content=prompt_text),
        create_multimodal_message(
            text="Original image vs Naive resize:",
            image_data=[state["input_image_path"], str(naive_path)]
        )
    ]
    
    defect_analysis: ResizeDefectAnalysis = await structured_agent.ainvoke(msgs)
    log_warning(f"Defects: {defect_analysis.distortion_type} (severity: {defect_analysis.distortion_severity})")
    
    # 保存defect分析到JSON
    import json
    json_path = Path(state["output_dir"]) / "state_defect_analysis.json"
    with open(json_path, "w") as f:
        json.dump(defect_analysis.model_dump(), f, indent=2)
    
    return {
        "naive_resize_image": naive_resized,
        "defect_analysis": defect_analysis
    }


async def plan_resize_node(state: State):
    """规划resize方案"""
    log_info("Planning resize strategy...")
    
    agent_config = config.get_agent_config("resize_planner", "core")
    agent = init_chat_model(**asdict(agent_config.model))
    structured_agent = agent.with_structured_output(ResizePlan)
    
    original_size = state["original_size"]
    target_size = state["target_size"]


    composition = state["composition_analysis"]
    defect_analysis = state["defect_analysis"]
    
    original_ratio = calculate_aspect_ratio(original_size)
    target_ratio = calculate_aspect_ratio(target_size)
    
    prompt_text = agent_config.prompt.format(
        original_size=f"{original_size[0]}x{original_size[1]}",
        target_size=f"{target_size[0]}x{target_size[1]}",
        original_ratio=original_ratio,
        target_ratio=target_ratio,
        composition_analysis=composition.model_dump_json(indent=2),
        defect_analysis=defect_analysis.model_dump_json(indent=2)
    )
    
    msgs = [
        SystemMessage(content=prompt_text),
        HumanMessage(content="Create the resize plan.")
    ]
    
    plan: ResizePlan = await structured_agent.ainvoke(msgs)
    
    log_success(f"Plan created: {plan.padding_strategy.original_placement} placement")
    log_info(f"Padding: {plan.padding_strategy.padding_values}")
    log_info(f"Confidence: {plan.confidence}")
    
    # 保存plan到JSON
    import json
    json_path = Path(state["output_dir"]) / "state_resize_plan.json"
    with open(json_path, "w") as f:
        json.dump(plan.model_dump(), f, indent=2)
    
    return {"resize_plan": plan}


async def execute_padding_node(state: State):
    """执行padding操作 - 使用白色padding并添加边框"""
    log_info("Executing padding strategy with white padding...")
    
    image = state["input_image"]
    # plan = state["resize_plan"]
    target_size = state["target_size"]
    original_size = state["original_size"]
    # 强制使用白色padding
    padding_strategy_dict = {
        'padding_values': state.get("padding_values"),
        'padding_color': 'white'  # 强制白色
    }
    
    padded_image = resize_with_padding(image, target_size, padding_strategy_dict)
    
    # 创建带边框版本 - 在原图内容区域添加边框
    padded_with_border = padded_image.copy()
    
    # 计算原图在padded图中的位置
    top, bottom, left, right = padding_strategy_dict['padding_values']
    
    # 计算缩放后的尺寸
    h_padded, w_padded = padded_image.shape[:2]
    orig_w, orig_h = original_size
    
    # 原图在padding后的位置（未resize前）
    padded_before_resize_w = orig_w + left + right
    padded_before_resize_h = orig_h + top + bottom
    
    # 计算缩放比例
    scale = min(target_size[0] / padded_before_resize_w, 
                target_size[1] / padded_before_resize_h)
    
    # 计算原图区域在最终图像中的位置
    scaled_orig_w = int(orig_w * scale)
    scaled_orig_h = int(orig_h * scale)
    scaled_left = int(left * scale)
    scaled_top = int(top * scale)
    
    # 画边框（红色，3像素粗）
    border_thickness = 3
    cv2.rectangle(padded_with_border, 
                 (scaled_left, scaled_top),
                 (scaled_left + scaled_orig_w, scaled_top + scaled_orig_h),
                 (0, 0, 255), border_thickness)
    
    # 保存图像
    output_dir = Path(state["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    padded_path = output_dir / "padded_image.jpg"
    padded_with_border_path = output_dir / "padded_image_with_border.jpg"
    
    save_image(padded_image, str(padded_path))
    save_image(padded_with_border, str(padded_with_border_path))
    
    log_success(f"Padded image saved: {padded_path}")
    log_success(f"Padded image with border saved: {padded_with_border_path}")
    
    # 保存padding信息到JSON
    import json
    padding_info = {
        "padding_values": padding_strategy_dict['padding_values'],
        "padding_color": "white",
        "original_size": list(original_size),
        "padded_size_before_resize": [padded_before_resize_w, padded_before_resize_h],
        "final_size": list(target_size),
        "original_region_in_final": {
            "x": scaled_left,
            "y": scaled_top,
            "width": scaled_orig_w,
            "height": scaled_orig_h
        }
    }
    json_path = output_dir / "state_padding_info.json"
    with open(json_path, "w") as f:
        json.dump(padding_info, f, indent=2)
    
    return {
        "padded_image": padded_image,
        "padded_image_path": str(padded_path)
    }


async def generate_final_node(state: State):
    """使用image generation tool生成最终结果"""
    log_info("Generating final image with AI...")
    
    plan = state["resize_plan"]
    padded_path = state["padded_image_path"]
    target_size = state["target_size"]
    original_size = state["original_size"]
    
    # 构建强调白色区域填充的generation prompt
    generation_prompt = plan.generation_prompt
    
    full_prompt = f"""
Intelligent fill the white regions and remove the red border based on original content GUIDANCE:
{generation_prompt.guidance}

"""
    try:
        key_constraints = generation_prompt.key_constraints
        full_prompt += f"""
CONSTRAINTS:
{', '.join(key_constraints)}
"""
    except:
        log_warning("No key constraints found")
    
    log_info(f"Generation prompt: {full_prompt[:300]}...")
    
    try:
        # 调用image generation tool
        target_ratio = calculate_aspect_ratio(target_size)
        result_pil = image_generation_tool(
            text_prompt=full_prompt,
            image_paths=[padded_path],
            target_ratio=target_ratio
        )
        
        # 转换为numpy array
        result_np = np.array(result_pil)
        result_bgr = cv2.cvtColor(result_np, cv2.COLOR_RGB2BGR)
        
        # 保存最终结果
        output_path = Path(state["output_dir"]) / "final_result.jpg"
        save_image(result_bgr, str(output_path))
        
        log_success(f"Final result saved: {output_path}")
        
        # 保存最终状态到JSON
        import json
        final_state = {
            "success": True,
            "output_path": str(output_path),
            "generation_prompt": full_prompt,
            "final_size": list(target_size)
        }
        json_path = Path(state["output_dir"]) / "state_final.json"
        with open(json_path, "w") as f:
            json.dump(final_state, f, indent=2)
        
        return {
            "final_result": result_bgr,
            "output_path": str(output_path)
        }
        
    except Exception as e:
        log_error(f"Generation failed: {e}")
        # Fallback: 使用padded图像作为结果
        output_path = Path(state["output_dir"]) / "final_result.jpg"
        padded_image = state["padded_image"]
        save_image(padded_image, str(output_path))
        
        # 保存失败状态到JSON
        import json
        final_state = {
            "success": False,
            "error": str(e),
            "output_path": str(output_path),
            "fallback": "Used padded image"
        }
        json_path = Path(state["output_dir"]) / "state_final.json"
        with open(json_path, "w") as f:
            json.dump(final_state, f, indent=2)
        
        return {
            "final_result": padded_image,
            "output_path": str(output_path)
        }

async def naive_generate_final_node(state: State):
    """使用image generation tool生成最终结果"""
    log_info("Generating final image with AI...")
    
    # plan = state["resize_plan"]
    padded_path = state["padded_image_path"]
    target_size = state["target_size"]
    original_size = state["original_size"]
    
    # 构建强调白色区域填充的generation prompt
    # generation_prompt = plan.generation_prompt
    target_ratio = state.get("target_ratio")
    full_prompt = f"""
分析这个图的构图和主要物体，并设计将这个图智能缩放到{target_ratio} 有什么策略。"""
    
    try:
        # 调用image generation tool
        target_ratio = calculate_aspect_ratio(target_size)
        result_pil = image_generation_tool(
            text_prompt=full_prompt,
            image_paths=[state["input_image_path"]],
            target_ratio=target_ratio
        )
        
        output_path = Path(state["output_dir"]) / "final_result_raw.png"
        result_pil.save(output_path)

        result_pil_resized = result_pil.resize(target_size)
        output_path = Path(state["output_dir"]) / "final_result_resized.png"
        result_pil_resized.save(output_path)
        
        json_path = Path(state["output_dir"]) / "state_final.json"
        with open(json_path, "w") as f:
            json.dump(final_state, f, indent=2)

        return {
            "final_result": result_pil_resized,
            "output_path": str(output_path)
        }
        
    except Exception as e:
        log_error(f"Generation failed: {e}")
      
        # 保存失败状态到JSON
        import json
        final_state = {
            "success": False,
            "error": str(e),
            "output_path": "",
            "fallback": "Failed to generate final result"
        }
        json_path = Path(state["output_dir"]) / "state_final.json"
        with open(json_path, "w") as f:
            json.dump(final_state, f, indent=2)
        
        return {
            "final_result": None,
            "output_path": ""
        }


# 构建图
graph.add_node("init", init_node)
# graph.add_node("analyze_composition", analyze_composition_node)
# graph.add_node("analyze_defects", analyze_defects_node)
# graph.add_node("plan_resize", plan_resize_node)
# graph.add_node("execute_padding", execute_padding_node)
# graph.add_node("generate_final", generate_final_node)
graph.add_node("naive_generate_final", naive_generate_final_node)

graph.set_entry_point("init")
graph.add_edge("init", "naive_generate_final")
graph.add_edge("naive_generate_final", END)

app = graph.compile()
