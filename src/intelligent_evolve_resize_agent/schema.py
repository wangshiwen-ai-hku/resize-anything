from typing import Tuple, TypedDict, Optional, List, Union
from pathlib import Path
from pydantic import BaseModel, Field
from enum import Enum
import numpy as np

class ImageScenario(Enum):
    """图像场景分类"""
    REPEATED_OBJECTS = "repeated_objects"  # 重复物体（格子、鱼群、建筑群）
    LANDSCAPE = "landscape"  # 风景（天空、地面、自然景观）
    PORTRAIT = "portrait"  # 人像
    ARCHITECTURE = "architecture"  # 单体建筑
    ABSTRACT = "abstract"  # 抽象图案
    MIXED = "mixed"  # 混合场景

class Direction(Enum):
    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"
    ANY = "any"

class BaseType(Enum):
    DISTANCE = "distance"
    NUMBER = "number"
    PATTERN = "pattern"
    OBJECT = "object"
    BACKGROUND = "background"
    ANY = "any"

class PossibleCompression(BaseModel):
    """
    Possible compression along the direction
    """
    type: BaseType
    compress_action: str = Field(description="How to compress the object/number/pattern/background along the direction")
    compress_constraits: str = Field(description="Constraints for the compression action, such as the aspect ratio, the exact number, or the integrety")

class PossibleExpansion(BaseModel):
    """
    Possible expansion along the direction
    """
    type: BaseType
    expand_action: str = Field(description="How to expand the object/number/pattern/background along the direction")
    expand_constraits: str = Field(description="Constraints for the expansion action, such as the aspect ratio, the exact number, or the integrety")

class Forbidden(Enum):
    CUT_MAIN_OBJECT = "cut_main_object"
    CHANGE_ASPECT_RATIO = "change_aspect_ratio"
    ADD_WHITE_SPACE = "add_white_space"
    OTHER = "other"

class ForbiddenAction(BaseModel):
    """
    Forbidden action
    """
    forbidden: Forbidden
    explanation: str = Field(description="Explanation for the forbidden action")
    importance_score: int = Field(description="Priority of the forbidden action, 0-100, score")

class CompositionAnalysis(BaseModel):
    """
    composition along one direction
    """
    direction: str = Field(description="horizontal/vertical, any direction along the image")
    sequential_composition_analysis_along_this_direction: str = Field(description="sequential object composition along the direction, their number, distance, size, etc.")
    possible_compression: List[PossibleCompression] = Field(description="Is there any distance can be compressed along the direction without harm the aspect ratio and visual integrety? Be detail and specific.")
    possible_expansion: List[PossibleExpansion] = Field(description="Is there any distance can be expanded along the direction? Be detail and specific")
    forbidden_actions: List[ForbiddenAction] = Field(description="Forbidden actions, such as cutting the main object, changing the aspect ratio, adding white space, etc.")
    
class EditAction(Enum):
    SHRINK_HORIZONTAL = "shrink_horizontal"
    SHRINK_VERTICAL = "shrink_vertical"
    EXPAND_HORIZONTAL = "expand_horizontal"
    EXPAND_VERTICAL = "expand_vertical"
    NO_OP = "no_operation"

class IntelligentEdit(BaseModel):
    """
    Intelligent squarlization plan
    """
    action: EditAction
    target_ratio: float
    composition_analysis: CompositionAnalysis = Field(description="Composition analysis along the direction")
    confidence: float = Field(default=0.5, description="Confidence score 0-1 for this plan")
    edit_prompt: str = Field(description="Prompt for the generative model to perform the edit (e.g., 'remove white space between columns')")
    # reasoning: str = Field(default="", description="Why this action and prompt are chosen")
    executed: bool = False

class PaddingStrategy(Enum):
    CENTER = "center"
    TOP = "top"
    BOTTOM = "bottom"
    LEFT = "left"
    RIGHT = "right"
    TOP_LEFT = "top_left"
    TOP_RIGHT = "top_right"
    BOTTOM_LEFT = "bottom_left"
    BOTTOM_RIGHT = "bottom_right"

class IntelligentOutpainting(BaseModel):
    """
    Intelligent outpainting and padding plan
    """
    placement: PaddingStrategy = Field(description="Position of the original image in the new canvas")
    outpainting_prompt: str = Field(description="Prompt describing what to fill in the padded area")
    target_ratio: float
    confidence: float = Field(default=0.5, description="Confidence score 0-1 for this plan")
    reasoning: str = Field(default="", description="Why this placement and prompt are chosen")
    executed: bool = False

class CriticFeedback(BaseModel):
    """Critic feedback for a generation result"""
    acceptable: bool = Field(description="Whether the result is acceptable")
    feedback_detail: str = Field(description="Detailed feedback on what's good or what needs improvement")
    suggestions: Optional[str] = Field(default=None, description="Suggestions for prompt improvement if not acceptable")
    score: float = Field(default=0.5, description="Quality score 0-1")

class State(TypedDict):
    """Agent State"""
    # Input
    input_image_path: str
    input_image: Optional[np.ndarray]

    original_size: Tuple[int, int]  # (width, height)
    original_ratio: float
    
    cur_target_ratio: float
    target_ratio: float # Changed from str | float to float for consistency
    target_size: Tuple[int, int]

    # Process History
    current_ratio: List[float]
    current_image_path: List[str] # Tracks the path of the image at each step
    
    plans: List[Union[IntelligentOutpainting, IntelligentEdit]]

    final_result: Optional[np.ndarray]
    output_dir: Path
    model: str = "gemini-2.5-flash-image"
    
    # Evolution features
    image_scenario: Optional[ImageScenario]  # 图像场景分类
    ask_for_critic: bool  # 是否需要critic评估
    critic_role: str  # "human" or "agent"
    max_revision_rounds: int  # 最大修订轮次
    current_revision_count: int  # 当前修订次数
    last_feedback: Optional[CriticFeedback]  # 最近的反馈
    need_revision: bool  # 是否需要修订

    next: str
