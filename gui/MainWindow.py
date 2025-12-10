from PyQt6.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QStackedWidget
from gui.windows.index_progress import IndexProgressWindow
from gui.windows.folder_selection import FolderSelectionWindow
from gui.windows.index_list import IndexListWindow
from gui.windows.index_gallery import IndexGalleryWindow
from gui.windows.image_detail import ImageDetailWindow
from gui.windows.index_detail import IndexDetailWindow
from core.state.shared_state import SharedState
from gui.theme import get_dark_stylesheet

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.shared_state = SharedState()
        self.index_progress_window = None 
        self.gallery_window = None
        self.image_viewer_window = None
        self.folder_selection_window = None
        self.index_list_window = None
        self.index_detail_window = None
        self.stacked_widget = None

        self._init_ui()

    def _init_ui(self):
        self.setWindowTitle("Image Indexing Application")
        self.setMinimumSize(1024, 768)
        
        # Apply dark theme
        self.setStyleSheet(get_dark_stylesheet())
        
        self.stacked_widget = QStackedWidget()

        # Create all windows
        self.index_list_window = IndexListWindow(self.shared_state)        # 0 - START HERE
        self.index_progress_window = IndexProgressWindow(self.shared_state) # 1
        self.gallery_window = IndexGalleryWindow(self.shared_state)         # 2
        self.image_viewer_window = ImageDetailWindow(self.shared_state)     # 3
        self.folder_selection_window = FolderSelectionWindow(self.shared_state)
        self.index_detail_window = IndexDetailWindow(self.shared_state)
        
        # Add windows to stack in order
        self.stacked_widget.addWidget(self.index_list_window)       # 0
        self.stacked_widget.addWidget(self.index_progress_window)   # 1
        self.stacked_widget.addWidget(self.gallery_window)          # 2
        self.stacked_widget.addWidget(self.image_viewer_window)     # 3
        
        # Connect navigation signals
        self._connect_signals()
        
        # Start at Index List
        self.stacked_widget.setCurrentWidget(self.index_list_window)

        self.setCentralWidget(self.stacked_widget)
        self.show()
    
    def _connect_signals(self):
        """Connect all navigation signals between windows"""
        
        # Index List -> Index Progress (start new index)
        self.index_list_window.start_new_index.connect(
            lambda: self.stacked_widget.setCurrentWidget(self.index_progress_window)
        )
        
        # Index List -> Gallery (double-click session)
        self.index_list_window.view_session_gallery.connect(
            self.show_gallery
        )
        
        # Index Progress -> Index List (after indexing completes)
        self.index_progress_window.navigate_to_gallery.connect(
            lambda session_id: self.stacked_widget.setCurrentWidget(self.index_list_window)
        )
        
        # Gallery -> Index List (back button or breadcrumb)
        self.gallery_window.navigate_back.connect(
            lambda: self.stacked_widget.setCurrentWidget(self.index_list_window)
        )
        self.gallery_window.navigate_to_index_list.connect(
            lambda: self.stacked_widget.setCurrentWidget(self.index_list_window)
        )
        
        # Gallery -> Image Detail (click thumbnail)
        self.gallery_window.view_image_detail.connect(
            lambda image_path, session_id: self.show_image_detail(image_path, session_id, 'gallery')
        )
        
        # Image Detail -> Index List
        self.image_viewer_window.navigate_to_index_list.connect(
            lambda: self.stacked_widget.setCurrentWidget(self.index_list_window)
        )
        
        # Image Detail -> Gallery
        self.image_viewer_window.navigate_to_gallery.connect(
            self.show_gallery
        )
        
        # Image Detail -> Gallery (back button)
        self.image_viewer_window.navigate_back.connect(
            lambda: self.stacked_widget.setCurrentWidget(self.gallery_window)
        )
    
    def show_gallery(self, session_id: str):
        """Navigate to gallery and load session images"""
        self.gallery_window.load_session(session_id)
        self.stacked_widget.setCurrentWidget(self.gallery_window)
    
    def show_image_detail(self, image_path: str, session_id: str = None, previous_page: str = 'gallery'):
        """Navigate to image detail view
        
        Args:
            image_path: Path to the image
            session_id: Session ID if coming from gallery
            previous_page: 'gallery' or 'index_list' to track where we came from
        """
        self.image_viewer_window.load_image(image_path, session_id, previous_page)
        self.stacked_widget.setCurrentWidget(self.image_viewer_window)