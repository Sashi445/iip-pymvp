from PyQt6.QtWidgets import QWidget
from core.state.shared_state import SharedState

class FolderSelectionWindow(QWidget):
    def __init__(self, shared_state: SharedState):
        super().__init__()
        self.init_ui()
    
    def init_ui(self):
        pass    