from dataclasses import dataclass
from typing import Optional, List
from PyQt6.QtWidgets import QWidget


@dataclass
class SharedState:

    current_window: Optional[QWidget] = None
    selected_folder: Optional[str] = None 
    index_status: Optional[str] = None
    total_images: Optional[int] = None
    indexed_images: Optional[int] = None
    # selected_folder: Optional[str] = None
    # index_mode: Optional[str] = None
    # index_mode_options: List[str] = ["scene", "object", "face", "metadata"]
    # index_mode_default: str = "scene"
    # index_mode_selected: str = field(default_factory=lambda: index_mode_default)
    # index_mode_selected_index: int = field(default_factory=lambda: index_mode_options.index(index_mode_selected))