from .schema import *
from langgraph.graph import StateGraph, END
from .tools import (
    naive_resize, calculate_aspect_ratio, 
    calculate_padding_for_aspect_ratio, apply_padding,
    resize_with_padding, save_image, load_image,
    GeminiGenerationTool
)
from src.config.manager import ConfigManager
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage
import cv2
import json
from datetime import datetime
import numpy as np
from pathlib import Path
from dataclasses import asdict
from dotenv import load_dotenv

from src.utils.colored_logger import init_default_logger, log_info, log_error, log_warning, log_success
from src.utils.multi_modal_utils import create_multimodal_message

# Initialize
init_default_logger(__name__)
config_path = Path(__file__).parent / "config.yaml"
config = ConfigManager(config_path)
load_dotenv()

image_generation_tool = GeminiGenerationTool(model='gemini-2.5-flash-image')

graph = StateGraph(State)

def calculate_ratio(size: Tuple[int, int]| str | float) -> float:
    if isinstance(size, (float, int)):
        return float(size)
    if isinstance(size, str):
        if ":" in size:
            x, y = size.split(":")
            return int(x) / int(y)
        return float(size)
    else:
        return size[0] / size[1]

def calculate_target_size_from_ratio(original_size: Tuple[int, int], target_ratio: float) -> Tuple[int, int]:
    """Calculate target dimensions based on ratio, expanding the smaller dimension"""
    width, height = original_size
    original_ratio = width / height
    
    if original_ratio > target_ratio:
        # Image is too wide, need to increase height (pad top/bottom) for outpainting
        # OR reduce width for editing.
        # For a general target size calculation, we often preserve the largest dimension to avoid upscaling blur
        # But for outpainting, we want to contain the original.
        new_height = int(width / target_ratio)
        return (width, new_height)
    else:
        # Image is too tall, need to increase width
        new_width = int(height * target_ratio)
        return (new_width, height)

def init_node(state: State):
    """Prepare the target size and initial state."""
    image_path = state["input_image_path"]
    target_ratio_input = state["target_ratio"]
    
    log_info(f"Initializing process for: {image_path}")
    image = load_image(image_path)
    h, w = image.shape[:2]
    original_size = (w, h)
    original_ratio = calculate_ratio(original_size)
    target_ratio = calculate_ratio(target_ratio_input)
    
    target_size = calculate_target_size_from_ratio(original_size, target_ratio)

    # Initialize JSON state
    state_json = {
        "timestamp": datetime.now().isoformat(),
        "input_image_path": image_path,
        "original_ratio": original_ratio,
        "target_ratio": target_ratio,
        "target_size": target_size
    }
    
    output_dir = Path(state["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    json_path = output_dir / "state_init.json"
    with open(json_path, "w") as f:
        json.dump(state_json, f, indent=2)
    
    return {
        "input_image": image,
        "original_size": original_size,
        "original_ratio": original_ratio,
        "target_ratio": target_ratio,
        "target_size": target_size,
        "current_ratio": [original_ratio],
        "current_image_path": [str(image_path)],
        "plans": []
    }

async def edit_node(state: State):
    """
    Intelligent Edit: Analyze image and potentially remove/compress content using GenAI.
    """
    log_info("--- Step: Intelligent Edit Analysis ---")
    current_image_path = state["current_image_path"][-1]
    current_ratio = state["current_ratio"][-1]
    
    # 1. Plan
    agent_config = config.get_agent_config("edit_planner", "core")
    llm = init_chat_model(**asdict(agent_config.model))
    structured_llm = llm.with_structured_output(IntelligentEdit)

    prompt = agent_config.prompt.format(
        current_ratio=current_ratio,
        target_ratio=state["target_ratio"]
    )
    
    msg = create_multimodal_message(
        text=prompt,
        image_data=[current_image_path]
    )
    
    plan: IntelligentEdit = await structured_llm.ainvoke([
        SystemMessage(content=agent_config.system_prompt),
        msg
    ])
    
    log_info(f"Edit Plan: {plan.action.value} - {plan.edit_prompt}")
    
    # 2. Execute
    new_image_path = current_image_path
    new_ratio = current_ratio
    
    if plan.action != EditAction.NO_OP:
        log_info("Executing Edit Plan...")
        
        # We assume the user wants to move closer to the target ratio.
        # Ideally, we pass the target ratio to the generator.
        # But if the edit is "partial" (step by step), we might use an intermediate ratio.
        # Here we attempt to reach the target directly or find a nearest valid ratio for the model.
        
        # Find a valid ratio string for the model that is closer to target
        model_ratio_str = image_generation_tool.find_nearest_ratio(state["target_ratio"])
        
        generated_pil = image_generation_tool.generate_image(
            text_prompt=f"Edit this image: {plan.edit_prompt}. Maintain high quality.",
            image_paths=[current_image_path],
            target_ratio=model_ratio_str ,
            model=state.get("model", "gemini-2.5-flash-image")
        )
        
        # Save result
        timestamp = datetime.now().strftime("%H%M%S")
        output_path = Path(state["output_dir"]) / f"step_edit_{timestamp}.jpg"
        generated_pil.save(output_path)
        
        new_image_path = str(output_path)
        w, h = generated_pil.size
        new_ratio = w / h
        plan.executed = True
        log_success(f"Edit complete. New ratio: {new_ratio:.2f}")
    else:
        log_info("No edit operation recommended.")

    return {
        "plans": state["plans"] + [plan],
        "current_image_path": state["current_image_path"] + [new_image_path],
        "current_ratio": state["current_ratio"] + [new_ratio]
    }

async def outpainting_node(state: State):
    """
    Outpainting: Pad the image based on strategy and fill using GenAI.
    """
    log_info("--- Step: Outpainting Analysis ---")
    current_image_path = state["current_image_path"][-1]
    current_ratio = state["current_ratio"][-1]
    target_ratio = state["target_ratio"]
    
    # 1. Plan
    agent_config = config.get_agent_config("outpainting_planner", "core")
    llm = init_chat_model(**asdict(agent_config.model))
    structured_llm = llm.with_structured_output(IntelligentOutpainting)

    prompt = agent_config.prompt.format(
        current_ratio=current_ratio,
        target_ratio=target_ratio
    )
    
    msg = create_multimodal_message(
        text=prompt,
        image_data=[current_image_path]
    )
    
    plan: IntelligentOutpainting = await structured_llm.ainvoke([
        SystemMessage(content=agent_config.system_prompt),
        msg
    ])
    
    log_info(f"Outpainting Plan: {plan.placement.value} - {plan.outpainting_prompt}")

    # 2. Execute: Pad -> Generate
    current_img = load_image(current_image_path)
    h, w = current_img.shape[:2]
    
    # --- 第一次 Padding: 到达 target_ratio (用户最终想要的比例) ---
    padding_target = calculate_padding_for_aspect_ratio(
        (w, h), 
        target_ratio, 
        placement=plan.placement.value
    )
    target_padded_img = apply_padding(current_img, padding_target, padding_color="white")
    h1, w1 = target_padded_img.shape[:2]
    
    # --- 第二次 Padding: 到达模型支持的 model_ratio ---
    model_ratio_str = image_generation_tool.find_nearest_ratio(target_ratio)
    model_ratio_val = calculate_ratio(model_ratio_str)
    
    # 计算从 target_ratio 到 model_ratio 的额外 padding (采用中心填充)
    padding_model = calculate_padding_for_aspect_ratio(
        (w1, h1),
        model_ratio_val,
        placement="center"
    )
    model_padded_img = apply_padding(target_padded_img, padding_model, padding_color="black")
    h2, w2 = model_padded_img.shape[:2]
    top_crop, bottom_crop, left_crop, right_crop = padding_model

    # 保存临时文件用于生成
    temp_padded_path = Path(state["output_dir"]) / "temp_padded_for_gen.jpg"
    save_image(model_padded_img, str(temp_padded_path))
    log_info(f"Temp padded image saved: {temp_padded_path}")

    log_info(f"Generating outpainting with model ratio: {model_ratio_str}")
    
    # 3. 构造智能 Prompt
    placement_desc = {
        "left": "on the left side",
        "right": "on the right side",
        "top": "at the top",
        "bottom": "at the bottom",
        "center": "around the edges",
        "horizontal": "on the left and right sides",
        "vertical": "at the top and bottom"
    }.get(plan.placement.value, "in the white areas")

    full_prompt = (
        f"OUTPAINT the white area. The image has been padded with white borders {placement_desc}. "
        f"{plan.outpainting_prompt}. "
        "Please seamlessly extend the original content into these white regions, "
        "maintaining the same style, lighting, and perspective."
    )
    
    # 4. Generate
    generated_pil = image_generation_tool.generate_image(
        text_prompt=full_prompt,
        image_paths=[str(temp_padded_path)],
        temperature=0.7,
        target_ratio=model_ratio_str,
        model=state.get("model", "gemini-2.5-flash-image")
    )
    
    # 5. 后处理：裁剪回 target_size
    generated_pil.save(str(Path(state["output_dir"]) / "step_outpaint_generated_raw.png"))
    generated_pil = generated_pil.resize((w2, h2))
    gen_img_np = np.array(generated_pil)
    # 只有当第二次 padding 存在时才需要裁剪
    if any(p > 0 for p in padding_model):
        log_info(f"Cropping from model size {w2}x{h2} back to target size {w1}x{h1}")
        # padding_model 格式是 (top, bottom, left, right)
        y_start = top_crop
        y_end = h2 - bottom_crop
        x_start = left_crop
        x_end = w2 - right_crop
        gen_img_np = gen_img_np[y_start:y_end, x_start:x_end]
    
    # 6. 保存并返回
    timestamp = datetime.now().strftime("%H%M%S")
    output_path = Path(state["output_dir"]) / f"step_outpaint_{timestamp}.jpg"
    
    from PIL import Image
    final_pil = Image.fromarray(gen_img_np)
    final_pil.save(output_path)
    
    new_image_path = str(output_path)
    w_final, h_final = final_pil.size
    new_ratio = w_final / h_final
    plan.executed = True

    return {
        "plans": state["plans"] + [plan],
        "current_image_path": state["current_image_path"] + [new_image_path],
        "current_ratio": state["current_ratio"] + [new_ratio],
        "final_result": gen_img_np
    }

def router_logic(state: State):
    """
    Decide next step.
    """
    current_ratio = state["current_ratio"][-1]
    target_ratio = state["target_ratio"]
    plans = state["plans"]
    
    # 1. Success Check (tolerance 0.05)
    if abs(current_ratio - target_ratio) < 0.05:
        log_success("Target ratio reached!")
        return END
    
    # 2. Safety Break (Prevent infinite loops)
    if len(plans) >= 3:
        log_warning("Max steps reached. Stopping.")
        return END

    # 3. Decision Logic
    # If we haven't done any edit yet, try edit first.
    has_edited = any(isinstance(p, IntelligentEdit) and p.executed for p in plans)
    has_outpainted = any(isinstance(p, IntelligentOutpainting) and p.executed for p in plans)
    
    if not has_edited:
        return "edit"
    
    # If we edited but still off, or if edit was skipped (NO_OP), go to outpainting
    if not has_outpainted:
        return "outpainting"
        
    return END


# Build Graph
graph.add_node("init", init_node)
graph.add_node("router", lambda x: x)
graph.add_node("edit", edit_node)
graph.add_node("outpainting", outpainting_node)

graph.set_entry_point("init")
graph.add_edge("init", "router")

graph.add_conditional_edges("router", router_logic, {
    "edit": "edit",
    "outpainting": "outpainting",
    END: END
})

graph.add_edge("edit", "router")
graph.add_edge("outpainting", "router")

# app = graph.compile()
