from .schema import *
from langgraph.graph import StateGraph, END
from .tools import (
    naive_resize, calculate_aspect_ratio, 
    calculate_padding_for_aspect_ratio, apply_padding,
    resize_with_padding, save_image, load_image,
    GeminiGenerationTool
)
from .outpaint_strategies import outpaint_separate_and_stitch
from .experience_manager import ExperienceManager, ExperienceRecord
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

from src.utils.colored_logger import init_default_logger, log_info, log_error, log_warning, log_success, log_save
from src.utils.multi_modal_utils import create_multimodal_message

# Initialize
init_default_logger(__name__)
config_path = Path(__file__).parent / "config.yaml"
config = ConfigManager(config_path)
load_dotenv()

image_generation_tool = GeminiGenerationTool(model='gemini-2.5-flash-image')

# Initialize Experience Manager
experience_dir = Path(__file__).parent.parent.parent / "experience"
experience_manager = ExperienceManager(experience_dir)

# Outpainting strategy: "unified" or "separate"
OUTPAINT_STRATEGY = "separate"  # 使用分离生成策略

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
    
    log_info(f"🎯 [INIT] Starting process for: {image_path}")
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
    
    log_success(f"✅ [INIT] Original: {w}x{h} ({original_ratio:.2f}) → Target: {target_ratio:.2f}")
    
    return {
        "input_image": image,
        "original_size": original_size,
        "original_ratio": original_ratio,
        "target_ratio": target_ratio,
        "target_size": target_size,
        "current_ratio": [original_ratio],
        "current_image_path": [str(image_path)],
        "plans": [],
        "image_scenario": None,
        "current_revision_count": 0,
        "need_revision": False,
        "last_feedback": None,
        # 从state中获取配置，如果没有则使用默认值
        "ask_for_critic": state.get("ask_for_critic", True),
        "critic_role": state.get("critic_role", "agent"),
        "max_revision_rounds": state.get("max_revision_rounds", 2)
    }

async def classify_scenario_node(state: State):
    """场景分类节点"""
    log_info("🔍 [CLASSIFY] Analyzing image scenario...")
    
    current_image_path = state["current_image_path"][-1]
    
    agent_config = config.get_agent_config("scenario_classifier", "core")
    llm = init_chat_model(**asdict(agent_config.model))
    
    msg = create_multimodal_message(
        text=agent_config.prompt,
        image_data=[current_image_path]
    )
    
    response = await llm.ainvoke([
        SystemMessage(content=agent_config.system_prompt),
        msg
    ])
    
    # print(response.content)
    if isinstance(response.content, str):
        scenario_str = response.content.strip().lower()
    elif isinstance(response.content, list):
        content = response.content[0]
        scenario_str = content[content['type']].strip().lower()
    
    # 映射到枚举
    scenario_mapping = {
        "repeated_objects": ImageScenario.REPEATED_OBJECTS,
        "landscape": ImageScenario.LANDSCAPE,
        "portrait": ImageScenario.PORTRAIT,
        "architecture": ImageScenario.ARCHITECTURE,
        "abstract": ImageScenario.ABSTRACT,
        "mixed": ImageScenario.MIXED
    }
    
    scenario = scenario_mapping.get(scenario_str, ImageScenario.MIXED)
    
    log_success(f"✅ [CLASSIFY] Scenario: {scenario.value}")
    
    return {"image_scenario": scenario}

async def edit_node(state: State):
    """
    Intelligent Edit: Analyze image and potentially remove/compress content using GenAI.
    """
    log_info("✏️  [EDIT] Starting intelligent edit analysis...")
    current_image_path = state["current_image_path"][-1]
    current_ratio = state["current_ratio"][-1]
    scenario = state["image_scenario"].value if state["image_scenario"] else "mixed"
    if not state.get("cur_target_ratio", None):
        state['cur_target_ratio'] = state["target_ratio"]

    target_ratio = state['cur_target_ratio']
    # 1. Load experience rules
    human_guidance = experience_manager.load_human_guidance()
    scenario_rules = experience_manager.load_rules_for_scenario("edit", scenario)
    
    # 2. Plan
    agent_config = config.get_agent_config("edit_planner", "core")
    llm = init_chat_model(**asdict(agent_config.model))
    structured_llm = llm.with_structured_output(IntelligentEdit)

    # 注入经验规则到系统提示词
    system_prompt = agent_config.system_prompt.format(
        human_guidance=human_guidance,
        scenario_rules=scenario_rules
    )
    
    prompt = agent_config.prompt.format(
        current_ratio=current_ratio,
        target_ratio=target_ratio,
        scenario=scenario
    )
    
    msg = create_multimodal_message(
        text=prompt,
        image_data=[current_image_path]
    )
    
    plan: IntelligentEdit = await structured_llm.ainvoke([
        SystemMessage(content=system_prompt),
        msg
    ])
    
    # log_info(f"📋 [EDIT PLAN] Action: {plan.action.value}, Confidence: {plan.confidence:.2f}")
    # log_info(f"📝 [EDIT PROMPT] {plan.edit_prompt}")
    # log_info(f"💭 [REASONING] {plan.reasoning}")
    for key, value in plan.model_dump().items():
        if isinstance(value, BaseModel):
            for sub_key, sub_value in value.model_dump().items():
                log_info(f"📋 [EDIT PLAN] {sub_key}: {sub_value}\n")
        log_info(f"📋 [EDIT PLAN] {key}: {value}\n")
    
    # 3. Execute
    new_image_path = current_image_path
    new_ratio = current_ratio
    
    if plan.action != EditAction.NO_OP:
        log_info("⚙️  [EXECUTE] Generating edited image...")
        
        model_ratio_str = image_generation_tool.find_nearest_ratio(target_ratio)
        
        generated_pil = image_generation_tool.generate_image(
            text_prompt=f"Edit this image: {plan.edit_prompt}. Maintain high quality.",
            image_paths=[current_image_path],
            target_ratio=model_ratio_str,
            temperature=0.4,
            model=state.get("model", "gemini-2.5-flash-image")
        )
        
        # Save result
        timestamp = datetime.now().strftime("%H%M%S")
        output_path = Path(state["output_dir"]) / f"step_edit_{timestamp}.jpg"
        generated_pil.save(output_path)
        log_save(f"Save as picture {output_path}")
        
        new_image_path = str(output_path)
        w, h = generated_pil.size
        new_ratio = w / h
        plan.executed = True
        log_success(f"✅ [EDIT DONE] New ratio: {new_ratio:.2f}")
    else:
        log_info("⏭️  [EDIT SKIP] No edit operation recommended")

    return {
        "plans": state["plans"] + [plan],
        "current_image_path": state["current_image_path"] + [new_image_path],
        "current_ratio": state["current_ratio"] + [new_ratio]
    }

async def ask_for_critic(state:State):
    """
    TODO
    After perform an image generation task with a prompt, ask human or the critic agent for 
    acceptable: y/n
    suggestion: xxx

    And decide whether to revise the prompt and generate again.
    After each round of ACCEPTABLE action, summarize and record this full round as "experience/skill/memory" prompt evolution to some persistent memory file (loaded and fitted in ./config.yaml). 
    The persistent memory/experience/prompt perferrence and task perferrence will be loaded in system prompt in config.yaml for the prompt generation agent.
    It must be editable during my debug period
    
    The critic will be "human" at first, to get the task perference for critic agent.
    After performing rounds, it can be taken over by critic agent with the "accumulated task perference".

    After the prompt generation (Edit, outpainting) agent be trained well to generate the prompt. The "ask for critic" node can be skipped.
    
    MOTIVATION for evlove agent:
    The initial rules for the edit node are just change the number of repeated things/remove the same repeated things, reduce the numbers, compress the distance while HOLD OTHERS UNCHANGED! It is very important to let the agent generate suitable edit prompt to change just the visual composition but hold the content.
    BUT now the edited results sometimes lost original aspect or is edited too much that are not suitable. This task is mainly for visual retargeting while hold the visual perception by human, so I must take over the initial rules construction.

    The initial rules for the outpainting node are just outpainting the **first padded** black area with harmonious content but keep original content unchanged in their exact position. But now the outpainting node sometimes generated the changed content of original content or not outpainting at all. I am figuring out an efficient way to write prompt for outpainting task.

    So I tend to let the agent to generate experience by itself in MARKDOWN file that can be loaded and edited by me also.
    """
    if state.get("ask_for_critic", True):
        role = state.get("critic_role", "human")
    else:
        log_info("No critic needed, perform next edit")

    if role == "agent":
        critic_agent_config = config.get_agent_config('critic', "core")

async def update_experience_node(state:State):
    """
    TODO
    After each round of successful edit/outpainting, record the experience in the memory file.
    """
    pass

async def outpainting_node(state: State):
    """
    Outpainting: Pad the image based on strategy and fill using GenAI.
    """
    log_info("🎨 [OUTPAINT] Starting outpainting analysis...")
    current_image_path = state["current_image_path"][-1]
    current_ratio = state["current_ratio"][-1]
    target_ratio = state["target_ratio"]
    scenario = state["image_scenario"].value if state["image_scenario"] else "mixed"
    
    # 1. Load experience rules
    human_guidance = experience_manager.load_human_guidance()
    scenario_rules = experience_manager.load_rules_for_scenario("outpainting", scenario)
    
    # 2. Plan
    agent_config = config.get_agent_config("outpainting_planner", "core")
    llm = init_chat_model(**asdict(agent_config.model))
    structured_llm = llm.with_structured_output(IntelligentOutpainting)

    # 注入经验规则
    system_prompt = agent_config.system_prompt.format(
        human_guidance=human_guidance,
        scenario_rules=scenario_rules
    )
    
    prompt = agent_config.prompt.format(
        current_ratio=current_ratio,
        target_ratio=target_ratio,
        scenario=scenario
    )
    
    msg = create_multimodal_message(
        text=prompt,
        image_data=[current_image_path]
    )
    
    plan: IntelligentOutpainting = await structured_llm.ainvoke([
        SystemMessage(content=system_prompt),
        msg
    ])
    # if current_ratio > target_ratio:
    #     placement = PaddingStrategy.TOP
    # else:
    #     placement = PaddingStrategy.BOTTOM
    
    # plan = IntelligentOutpainting(
    #     placement=placement,
    #     outpainting_prompt=f"Please outpaint the black area in the image. Be sure to integrate seamessly with the original content.",
    #     target_ratio=target_ratio,
    #     confidence=0.5,
    #     reasoning="I am outpainting the image to the target ratio.",
    #     executed=False
    # )
    
    log_info(f"📋 [OUTPAINT PLAN] Placement: {plan.placement.value}, Confidence: {plan.confidence:.2f}")
    log_info(f"📝 [OUTPAINT PROMPT] {plan.outpainting_prompt}")
    log_info(f"💭 [REASONING] {plan.reasoning}")

    # 3. Execute: 根据策略选择不同的实现
    current_img = load_image(current_image_path)
    h, w = current_img.shape[:2]
    
    log_info(f"🎯 [STRATEGY] Using '{OUTPAINT_STRATEGY}' outpainting strategy")
    
    if OUTPAINT_STRATEGY == "separate":
        # === 策略A: 分离生成+拼接 ===
        log_info(f"🔪 [SEPARATE] Generating strips separately and stitching")
        
        # 计算padding
        padding_target = calculate_padding_for_aspect_ratio(
            (w, h), 
            target_ratio, 
            placement=plan.placement.value
        )
        
        # 使用分离生成策略
        result_img = await outpaint_separate_and_stitch(
            outpaint_plan=plan,
            image=current_img,
            padding=padding_target,
            placement=plan.placement.value,
            outpaint_prompt=plan.outpainting_prompt,
            generation_tool=image_generation_tool,
            output_dir=Path(state["output_dir"]),
            model=state.get("model", "gemini-2.5-flash-image"),
            llm=llm,
        )
        
        # 保存结果
        timestamp = datetime.now().strftime("%H%M%S")
        output_path = Path(state["output_dir"]) / f"step_outpaint_{timestamp}.jpg"
        save_image(result_img, str(output_path))
        log_save(f"Save as picture {output_path}")
        
        new_image_path = str(output_path)
        h_final, w_final = result_img.shape[:2]
        new_ratio = w_final / h_final
        
    else:
        # === 策略B: 统一生成（原方案，使用模糊边缘） ===
        log_info(f"🎨 [UNIFIED] Generating with unified approach")
        
        # --- 第一次 Padding: 到达 target_ratio (用户最终想要的比例) ---
        # 使用模糊边缘，给模型提供延伸方向的提示
        padding_target = calculate_padding_for_aspect_ratio(
            (w, h), 
            target_ratio, 
            placement=plan.placement.value
        )
        log_info(f"🎨 [PADDING 1] Target ratio padding: {padding_target} (using BLUR)")
        target_padded_img = apply_padding(current_img, padding_target, padding_color="blur")
        h1, w1 = target_padded_img.shape[:2]
        
        # 保存第一次padding的结果用于调试
        debug_path_1 = Path(state["output_dir"]) / "debug_padding_1_blur.jpg"
        save_image(target_padded_img, str(debug_path_1))
        log_info(f"🔍 [DEBUG] First padding (blur) saved: {debug_path_1}")
        
        # --- 第二次 Padding: 到达模型支持的 model_ratio ---
        model_ratio_str = image_generation_tool.find_nearest_ratio(target_ratio)
        model_ratio_val = calculate_ratio(model_ratio_str)
        
        # 计算从 target_ratio 到 model_ratio 的额外 padding (采用中心填充)
        padding_model = calculate_padding_for_aspect_ratio(
            (w1, h1),
            model_ratio_val,
            placement="center"
        )
        log_info(f"🎨 [PADDING 2] Model ratio padding: {padding_model} (using WHITE)")
        model_padded_img = apply_padding(target_padded_img, padding_model, padding_color="white")
        h2, w2 = model_padded_img.shape[:2]
        top_crop, bottom_crop, left_crop, right_crop = padding_model

        # 保存临时文件用于生成
        temp_padded_path = Path(state["output_dir"]) / "temp_padded_for_gen.jpg"
        save_image(model_padded_img, str(temp_padded_path))
        log_info(f"💾 [SAVE] Temp padded image: {temp_padded_path}")
        log_info(f"📐 [SIZE] Original: {w}x{h} → Target padded: {w1}x{h1} → Model padded: {w2}x{h2}")

        log_info(f"⚙️  [GENERATE] Using model ratio: {model_ratio_str}")
        
        # 3. 构造智能 Prompt - 明确说明模糊区域需要outpaint
        placement_desc = {
            "left": "on the left side",
            "right": "on the right side",
            "top": "at the top",
            "bottom": "at the bottom",
            "center": "around the edges",
            "horizontal": "on the left and right sides",
            "vertical": "at the top and bottom"
        }.get(plan.placement.value, "in the padded areas")

        full_prompt = (
            f"OUTPAINT and EXTEND the blurred areas {placement_desc}. "
            f"The blurred regions indicate where new content should be generated. "
            f"{plan.outpainting_prompt}. "
            f"Generate clear, detailed content to replace the blurred areas. "
            f"The white borders are just padding for aspect ratio, ignore them. "
            f"CRITICAL: Keep the original sharp content in EXACT position and appearance unchanged."
        )
        
        log_info(f"� [FAINAL PROMPT] {full_prompt}")
        
        # 4. Generate
        log_info(f"🚀 [GENERATING] Calling image generation model...")
        generated_pil = image_generation_tool.generate_image(
            text_prompt=full_prompt,
            image_paths=[str(temp_padded_path)],
            temperature=0.7,
            target_ratio=model_ratio_str,
            model=state.get("model", "gemini-2.5-flash-image")
        )
        
        # 5. 后处理：裁剪回 target_size
        output_path = str(Path(state["output_dir"]) / "step_outpaint_generated_raw.png")
        generated_pil.save(output_path)
        log_save(f"Save as picture {output_path}")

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
        log_save(f"Save as picture {output_path}")
        
        new_image_path = str(output_path)
        w_final, h_final = final_pil.size
        new_ratio = w_final / h_final
        new_image_path = str(output_path)
        w_final, h_final = final_pil.size
        new_ratio = w_final / h_final
    
    # 标记执行完成
    plan.executed = True
    log_success(f"✅ [OUTPAINT DONE] New ratio: {new_ratio:.2f}")

    return {
        "plans": state["plans"] + [plan],
        "current_image_path": state["current_image_path"] + [new_image_path],
        "current_ratio": state["current_ratio"] + [new_ratio],
        "final_result": result_img if OUTPAINT_STRATEGY == "separate" else gen_img_np
    }

async def critic_node(state: State):
    """评估生成结果"""
    if not state.get("ask_for_critic", True):
        log_info("⏭️  [CRITIC SKIP] Critic disabled")
        return {"last_feedback": None, "need_revision": False}
    
    plan = state["plans"][-1]
    current_image_path = state["current_image_path"][-1]
    previous_image_path = state["current_image_path"][-2]
    
    task_type = "edit" if isinstance(plan, IntelligentEdit) else "outpainting"
    action = plan.action.value if hasattr(plan, 'action') else plan.placement.value
    prompt_used = plan.edit_prompt if hasattr(plan, 'edit_prompt') else plan.outpainting_prompt
    
    log_info(f"👁️  [CRITIC] Evaluating {task_type} result...")
    
    critic_role = state.get("critic_role", "agent")
    
    if critic_role == "human":
        # Human critic
        print(f"\n{'='*60}")
        print(f"📸 Original: {previous_image_path}")
        print(f"📸 Result: {current_image_path}")
        print(f"🎯 Task: {task_type} - {action}")
        print(f"📝 Prompt: {prompt_used}")
        print(f"{'='*60}\n")
        
        acceptable_input = input("✅ Is this result acceptable? (y/n): ").strip().lower()
        acceptable = acceptable_input == 'y'
        feedback_detail = input("💬 Feedback (what's good/bad): ").strip()
        score_input = input("⭐ Score (0-1, default 0.5): ").strip()
        score = float(score_input) if score_input else (0.8 if acceptable else 0.3)
        suggestions = ""
        
        if not acceptable:
            suggestions = input("💡 Suggestions for improvement: ").strip()
        
        feedback = CriticFeedback(
            acceptable=acceptable,
            feedback_detail=feedback_detail,
            suggestions=suggestions,
            score=score
        )
    else:
        # Agent critic
        agent_config = config.get_agent_config("critic", "core")
        llm = init_chat_model(**asdict(agent_config.model))
        structured_llm = llm.with_structured_output(CriticFeedback)
        
        prompt = agent_config.prompt.format(
            task_type=task_type,
            action=action,
            prompt_used=prompt_used,
            original_ratio=state["current_ratio"][-2],
            target_ratio=state["cur_target_ratio"],
            result_ratio=state["current_ratio"][-1]
        )
        
        msg = create_multimodal_message(
            text=prompt,
            image_data=[previous_image_path, current_image_path]
        )
        
        feedback = await structured_llm.ainvoke([
            SystemMessage(content=agent_config.system_prompt),
            msg
        ])
    
    log_info(f"📊 [CRITIC] Acceptable: {feedback.acceptable}, Score: {feedback.score:.2f}")
    log_info(f"💬 [FEEDBACK] {feedback.feedback_detail}")
    
    # 决定是否需要revision
    need_revision = not feedback.acceptable and state["current_revision_count"] < state["max_revision_rounds"]
    
    if need_revision:
        log_warning(f"🔄 [REVISION NEEDED] Round {state['current_revision_count'] + 1}/{state['max_revision_rounds']}")
    
    return {
        "last_feedback": feedback,
        "need_revision": need_revision
    }

async def revision_node(state: State):
    """根据反馈修订prompt并重新生成"""
    log_info("🔄 [REVISE] Revising prompt based on feedback...")
    
    feedback = state["last_feedback"]
    plan = state["plans"][-1]
    task_type = "edit" if isinstance(plan, IntelligentEdit) else "outpainting"
    
    # 使用LLM改进prompt
    agent_config = config.get_agent_config("prompt_reviser", "core")
    llm = init_chat_model(**asdict(agent_config.model))
    
    original_prompt = plan.edit_prompt if hasattr(plan, 'edit_prompt') else plan.outpainting_prompt
    
    revision_prompt = agent_config.prompt.format(
        original_prompt=original_prompt,
        feedback_detail=feedback.feedback_detail,
        suggestions=feedback.suggestions or "No specific suggestions"
    )
    # 重新执行生成（简化版，直接重新生成）
    current_image_path = state["current_image_path"][-2]
    rejected_image_path = state["current_image_path"][-1]

    msg = create_multimodal_message(revision_prompt, image_data=[current_image_path, rejected_image_path], mm_hint="Here includes the original image, the failed image, regenerate the edit prompt for it.")
    
    response = await llm.ainvoke([
        SystemMessage(content=agent_config.system_prompt),
        msg,
    ])
    
    revised_prompt = response.content.strip()
    
    log_info(f"📝 [REVISED PROMPT] {revised_prompt}")
    
    # 更新plan
    if hasattr(plan, 'edit_prompt'):
        plan.edit_prompt = revised_prompt
    else:
        plan.outpainting_prompt = revised_prompt
    
    if task_type == "edit":
        model_ratio_str = image_generation_tool.find_nearest_ratio(state.get("cur_target_ratio", state["target_ratio"]))
        generated_pil = image_generation_tool.generate_image(
            text_prompt=f"Edit this image: {revised_prompt}. Maintain high quality.",
            image_paths=[current_image_path],
            target_ratio=model_ratio_str,
            model=state.get("model", "gemini-2.5-flash-image")
        )
    else:
        # Outpainting - 简化版，重用原有逻辑
        log_warning("⚠️  [REVISE] Outpainting revision not fully implemented, using simplified version")
        model_ratio_str = image_generation_tool.find_nearest_ratio(state["cur_target_ratio"])
        generated_pil = image_generation_tool.generate_image(
            text_prompt=revised_prompt,
            image_paths=[current_image_path],
            target_ratio=model_ratio_str,
            model=state.get("model", "gemini-2.5-flash-image")
        )
    
    # 保存修订后的结果
    timestamp = datetime.now().strftime("%H%M%S")
    output_path = Path(state["output_dir"]) / f"step_{task_type}_revised_{timestamp}.jpg"
    generated_pil.save(output_path)
    log_save(f"Save as picture {output_path}")
    
    new_image_path = str(output_path)
    w, h = generated_pil.size
    new_ratio = w / h
    
    log_success(f"✅ [REVISE DONE] New ratio: {new_ratio:.2f}")
    
    # 更新state，替换最后一个结果
    return {
        "plans": state["plans"][:-1] + [plan],
        "current_image_path": state["current_image_path"][:-1] + [new_image_path],
        "current_ratio": state["current_ratio"][:-1] + [new_ratio],
        "current_revision_count": state["current_revision_count"] + 1,
        "need_revision": False
    }

async def record_experience_node(state: State):
    """记录经验到持久化存储"""
    if not state.get("last_feedback"):
        log_info("⏭️  [RECORD SKIP] No feedback to record")
        return {}
    
    plan = state["plans"][-1]
    feedback = state["last_feedback"]
    scenario = state["image_scenario"].value if state["image_scenario"] else "mixed"
    
    task_type = "edit" if isinstance(plan, IntelligentEdit) else "outpainting"
    action = plan.action.value if hasattr(plan, 'action') else plan.placement.value
    prompt_used = plan.edit_prompt if hasattr(plan, 'edit_prompt') else plan.outpainting_prompt
    
    record = ExperienceRecord(
        timestamp=datetime.now().isoformat(),
        task_type=task_type,
        scenario=scenario,
        action=action,
        prompt=prompt_used,
        image_path=state["current_image_path"][-2],
        result_path=state["current_image_path"][-1],
        feedback="success" if feedback.acceptable else "failed",
        feedback_detail=feedback.feedback_detail,
        feedback_score=feedback.score,
        confidence=plan.confidence,
        original_ratio=state["current_ratio"][-2],
        target_ratio=state["target_ratio"],
        result_ratio=state["current_ratio"][-1]
    )
    
    experience_manager.record_experience(record)
    
    log_success(f"✨ [RECORD] Experience saved: {task_type}/{scenario} - {record.feedback}")
    
    # 定期触发自动提炼（每10条记录检查一次）
    summary = experience_manager.summarize_recent_experience(limit=10)
    if summary["success"] >= 5:
        log_info("🧠 [AUTO-DISTILL] Triggering experience distillation...")
        try:
            await experience_manager.auto_distill_experience(task_type, scenario, min_success=3)
        except Exception as e:
            log_error(f"❌ [AUTO-DISTILL FAILED] {e}")
    
    return {}

async def router_node(state: State):
    """
    Decide next step.
    """
    current_ratio = state["current_ratio"][-1]
    target_ratio = state["target_ratio"]
    plans = state["plans"]
    
    # 0. Check if revision is needed
    if state.get("need_revision", False):
        log_info("🔄 [ROUTER] → revision")
        state['next'] = 'revision'
        return state
    
    # 1. Success Check (tolerance 0.05)
    if abs(current_ratio - target_ratio) < 0.05:
        log_success("🎉 [ROUTER] Target ratio reached!")
        state['next'] = 'end'
        return state
    
    # 2. Safety Break (Prevent infinite loops)
    if len(plans) >= 3:
        log_warning("⚠️  [ROUTER] Max steps reached. Stopping.")
        state['next'] = 'end'
        return state

    # 3. Decision Logic
    # If we haven't done any edit yet, try edit first.
    # has_edited = any(isinstance(p, IntelligentEdit) and p.executed for p in plans)
    # has_outpainted = any(isinstance(p, IntelligentOutpainting) and p.executed for p in plans)
    if (current_ratio - 1.0) * (target_ratio - 1.0) < 0:
        state['cur_target_ratio'] = 1.0 # squalize first
        # if not has_edited:
        log_info("✏️  [ROUTER] → edit with cur target ratio 1.0")
        state['next'] = 'edit'
        return state
    elif (current_ratio - 1.0) * (target_ratio - 1.0) == 0:
        state['cur_target_ratio'] = target_ratio
        state['next'] = 'edit'
        return state
    else:
        # If we edited but still off, or if edit was skipped (NO_OP), go to outpainting
        # if not has_outpainted:
        if current_ratio >= target_ratio * 2 or current_ratio <= target_ratio / 2 or not any(isinstance(p, IntelligentEdit) and p.executed for p in plans):
            log_info("🎨 [ROUTER] → edit")
            state['next'] = 'edit'
            return state
        else:
            log_info("🎨 [ROUTER] → outpainting")
            state['next'] = 'outpainting'
            return state
    
    # log_info("🏁 [ROUTER] → END")
    # return END

def router_logic(state: State):
    """
    Decide next step.
    """
    return state['next']



# Build Graph
graph.add_node("init", init_node)
graph.add_node("classify_scenario", classify_scenario_node)
graph.add_node("router", router_node)
graph.add_node("edit", edit_node)
graph.add_node("outpainting", outpainting_node)
graph.add_node("critic", critic_node)
graph.add_node("revision", revision_node)
graph.add_node("record_experience", record_experience_node)

graph.set_entry_point("init")
graph.add_edge("init", "classify_scenario")
graph.add_edge("classify_scenario", "router")

graph.add_conditional_edges("router", router_logic, {
    "edit": "edit",
    "outpainting": "outpainting",
    "revision": "revision",
    "end": END
})

graph.add_edge("edit", "critic")
graph.add_edge("outpainting", "critic")
graph.add_edge("critic", "record_experience")
graph.add_edge("record_experience", "router")
graph.add_edge("revision", "critic")

# app = graph.compile()
