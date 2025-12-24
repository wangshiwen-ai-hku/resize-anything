from typing import Tuple, TypedDict, Optional, List
from pathlib import Path
from pydantic import BaseModel, Field
import numpy as np

class CompositionAnalysis(BaseModel):
    """原图构图分析"""
    main_subject: str = Field(description="主体对象描述（人物、物体等）")
    subject_position: str = Field(description="主体位置（center/left/right/top/bottom）")
    background_style: str = Field(description="背景风格描述")
    visual_focus: str = Field(description="视觉重心描述")
    important_regions: List[str] = Field(description="需要保留的重要区域")

class ResizeDefectAnalysis(BaseModel):
    """暴力resize的缺陷分析"""
    distortion_type: str = Field(description="变形类型（stretched/squashed/cropped）")
    distortion_severity: float = Field(description="变形严重程度 0-1")
    lost_content: List[str] = Field(description="丢失或被裁剪的内容")
    visual_issues: List[str] = Field(description="视觉问题列表")

class PaddingStrategy(BaseModel):
    """Padding策略"""
    padding_values: Tuple[int, int, int, int] = Field(description="(top, bottom, left, right) padding像素值")
    padding_color: str = Field(description="padding颜色策略（black/white/mirror/blur）")
    original_placement: str = Field(description="原图在结果中的位置（center/top-left等）")
    reasoning: str = Field(description="选择该padding策略的原因")

class GenerationPrompt(BaseModel):
    """生成提示词"""
    # generation_prompt: str = Field(description="正向提示词，指导如何智能扩展区域")
    # negative_prompt: str = Field(description="负向提示词，避免的内容")
    guidance: str = Field(description="给模型的详细指导，如何将原图内容智能布局到目标区域")
    # key_constraints: List[str] = Field(description="关键约束条件")

class ResizePlan(BaseModel):
    """完整的resize方案"""
    padding_strategy: PaddingStrategy
    generation_prompt: GenerationPrompt
    expected_outcome: str = Field(description="预期结果描述")
    confidence: float = Field(description="方案置信度 0-1")

class State(TypedDict):
    """Agent状态"""
    # 输入
    input_image_path: str
    input_image: Optional[np.ndarray]
    original_size: Tuple[int, int]  # (width, height)
    target_ratio: str
    
    target_size: Tuple[int, int]
    # 分析阶段
    composition_analysis: Optional[CompositionAnalysis]
    naive_resize_image: Optional[np.ndarray]  # 暴力resize结果
    defect_analysis: Optional[ResizeDefectAnalysis]
    
    # 规划阶段
    resize_plan: Optional[ResizePlan]
    
    # 执行阶段
    padded_image: Optional[np.ndarray]  # padding后的图像
    padded_image_path: Optional[str]
    final_result: Optional[np.ndarray]  # 最终生成结果
    
    # 输出
    output_dir: Path
    output_path: Optional[str]
