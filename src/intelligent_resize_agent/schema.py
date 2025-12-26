from typing import Tuple, TypedDict, Optional, List, Union
from pathlib import Path
from pydantic import BaseModel, Field
from enum import Enum
import numpy as np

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
    edit_prompt: str = Field(description="Prompt for the generative model to perform the edit (e.g., 'remove white space between columns')")
    target_ratio: float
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
    executed: bool = False

class State(TypedDict):
    """Agent State"""
    # Input
    input_image_path: str
    input_image: Optional[np.ndarray]

    original_size: Tuple[int, int]  # (width, height)
    original_ratio: float
    
    target_ratio: float # Changed from str | float to float for consistency
    target_size: Tuple[int, int]

    # Process History
    current_ratio: List[float]
    current_image_path: List[str] # Tracks the path of the image at each step
    
    plans: List[Union[IntelligentOutpainting, IntelligentEdit]]

    final_result: Optional[np.ndarray]
    output_dir: Path
    model: str = "gemini-2.5-flash-image"
