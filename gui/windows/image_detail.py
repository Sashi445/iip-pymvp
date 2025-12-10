from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
    QPushButton, QScrollArea, QGroupBox, QGridLayout, QFrame,
    QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QTabWidget
)
from PyQt6.QtCore import Qt, pyqtSignal, QPointF, QRectF
from PyQt6.QtGui import QPixmap, QPainter, QColor, QPen, QFont, QWheelEvent, QKeyEvent, QShortcut, QKeySequence
from core.state.shared_state import SharedState
from data.models.knowledge_graph.node import KnowledgeGraphNode
from data.models.knowledge_graph.node_face_association import NodeFaceAssociation
from data.models.knowledge_graph.node_scene_association import NodeSceneAssociation
from data.models.knowledge_graph.node_object_association import NodeObjectAssociation
from data.models.face_index_item import FaceIndexItem
from data.models.scene_index_item import SceneIndexItem
from data.models.object_index_item import ObjectIndexItem
from core.knowledge_graph.node import KnowledgeGraphNodeDC
from core.knowledge_graph.network import KnowledgeGraph
from gui.components.breadcrumb_header import BreadcrumbHeader, BreadcrumbItem
import os
from gui.theme import get_dark_stylesheet, get_button_primary_style
import cv2
import numpy as np


class ZoomableImageView(QGraphicsView):
    """Zoomable image view with mouse wheel and pinch support"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setStyleSheet("background-color: #1e1e1e; border: 1px solid #404040; border-radius: 4px;")
        
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        
        self.pixmap_item = None
        self.zoom_factor = 1.0
        self.min_zoom = 0.1
        self.max_zoom = 10.0
        
        # Note: Pinch gesture support is not available in PyQt6
        # Zoom is available via mouse wheel (Ctrl+Wheel), buttons, and keyboard shortcuts
        
    def set_image(self, pixmap: QPixmap):
        """Set the image to display"""
        self.scene.clear()
        if not pixmap.isNull():
            self.pixmap_item = QGraphicsPixmapItem(pixmap)
            self.scene.addItem(self.pixmap_item)
            self.fit_in_view()
            self.zoom_factor = 1.0
    
    def fit_in_view(self):
        """Fit image to view"""
        if self.pixmap_item:
            self.fitInView(self.pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)
            # Calculate current zoom factor
            transform = self.transform()
            self.zoom_factor = transform.m11()
    
    def wheelEvent(self, event: QWheelEvent):
        """Handle mouse wheel zoom"""
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            # Zoom with Ctrl+Wheel
            zoom_in = event.angleDelta().y() > 0
            zoom_factor = 1.15 if zoom_in else 0.87
            
            new_zoom = self.zoom_factor * zoom_factor
            if self.min_zoom <= new_zoom <= self.max_zoom:
                self.zoom_factor = new_zoom
                self.scale(zoom_factor, zoom_factor)
        else:
            # Default scroll behavior
            super().wheelEvent(event)
    
    def zoom_in(self):
        """Zoom in"""
        zoom_factor = 1.2
        new_zoom = self.zoom_factor * zoom_factor
        if new_zoom <= self.max_zoom:
            self.zoom_factor = new_zoom
            self.scale(zoom_factor, zoom_factor)
    
    def zoom_out(self):
        """Zoom out"""
        zoom_factor = 0.83
        new_zoom = self.zoom_factor * zoom_factor
        if new_zoom >= self.min_zoom:
            self.zoom_factor = new_zoom
            self.scale(zoom_factor, zoom_factor)
    
    def reset_zoom(self):
        """Reset zoom to fit view"""
        self.fit_in_view()
    
    # Note: Pinch gesture support removed due to PyQt6 compatibility issues
    # Zoom is still available via:
    # - Mouse wheel with Ctrl key
    # - Zoom buttons
    # - Keyboard shortcuts (Ctrl+Plus, Ctrl+Minus, Ctrl+0)


class ImageDetailWindow(QWidget):
    # Signal to navigate back
    navigate_back = pyqtSignal()
    # Signal to navigate to index list
    navigate_to_index_list = pyqtSignal()
    # Signal to navigate to gallery
    navigate_to_gallery = pyqtSignal(str)  # session_id
    
    def __init__(self, shared_state: SharedState):
        super().__init__()
        self.shared_state = shared_state
        self.current_image_path = None
        self.current_node = None
        self.current_session_id = None
        self.previous_page = None  # Track where we came from: 'gallery' or 'index_list'
        self.session_images = []  # List of image paths in current session
        self.current_image_index = -1  # Index of current image in session
        self.current_node_id = None  # Current node ID for finding related images
        self.face_graph = None
        self.scene_graph = None
        self.object_graph = None
        self.init_ui()
    
    def init_ui(self):
        self.setStyleSheet(get_dark_stylesheet())
        
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(0)
        main_layout.setContentsMargins(0, 0, 0, 0)
        
        # Breadcrumb header
        self.breadcrumb_header = BreadcrumbHeader(self)
        self.breadcrumb_header.set_home_action(self.navigate_to_index_list.emit)
        main_layout.addWidget(self.breadcrumb_header)
        
        # Content area
        content_layout = QVBoxLayout()
        content_layout.setSpacing(16)
        content_layout.setContentsMargins(24, 24, 24, 24)
        
        # Title and back button row
        title_row = QHBoxLayout()
        title_row.setSpacing(12)
        
        # Back button
        self.back_button = QPushButton("← Back")
        self.back_button.setStyleSheet(get_button_primary_style())
        self.back_button.clicked.connect(self.on_back_clicked)
        title_row.addWidget(self.back_button)
        
        self.title_label = QLabel("Image Detail")
        self.title_label.setStyleSheet("font-size: 24px; font-weight: 600; color: #e0e0e0;")
        title_row.addWidget(self.title_label)
        title_row.addStretch()
        
        content_layout.addLayout(title_row)
        
        # Content area with scroll
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setStyleSheet("""
            QScrollArea {
                border: 1px solid #404040;
                border-radius: 4px;
                background-color: #1e1e1e;
            }
        """)
        
        content_widget = QWidget()
        scroll_content_layout = QHBoxLayout(content_widget)
        scroll_content_layout.setSpacing(24)
        scroll_content_layout.setContentsMargins(24, 24, 24, 24)
        
        # Left side: Image with zoom and navigation
        image_group = QGroupBox("Image")
        image_group.setStyleSheet("""
            QGroupBox {
                font-size: 16px;
                font-weight: 600;
                border: 1px solid #404040;
                border-radius: 4px;
                margin-top: 12px;
                padding-top: 16px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 8px;
            }
        """)
        image_layout = QVBoxLayout()
        image_layout.setSpacing(12)
        
        # Zoom controls
        zoom_controls = QHBoxLayout()
        zoom_controls.setSpacing(8)
        
        self.zoom_in_btn = QPushButton("+")
        self.zoom_in_btn.setStyleSheet(get_button_primary_style())
        self.zoom_in_btn.setFixedWidth(40)
        self.zoom_in_btn.setToolTip("Zoom In (Ctrl+Plus)")
        
        self.zoom_out_btn = QPushButton("−")
        self.zoom_out_btn.setStyleSheet(get_button_primary_style())
        self.zoom_out_btn.setFixedWidth(40)
        self.zoom_out_btn.setToolTip("Zoom Out (Ctrl+Minus)")
        
        self.reset_zoom_btn = QPushButton("Reset")
        self.reset_zoom_btn.setStyleSheet(get_button_primary_style())
        self.reset_zoom_btn.setToolTip("Reset Zoom (Ctrl+0)")
        
        zoom_controls.addWidget(self.zoom_in_btn)
        zoom_controls.addWidget(self.zoom_out_btn)
        zoom_controls.addWidget(self.reset_zoom_btn)
        zoom_controls.addStretch()
        
        # Image tabs: Clear Image and With Detections
        self.image_tabs = QTabWidget()
        self.image_tabs.setStyleSheet("""
            QTabWidget::pane {
                border: 1px solid #404040;
                border-radius: 4px;
                background-color: #1e1e1e;
            }
            QTabBar::tab {
                background-color: #2d2d2d;
                color: #a0a0a0;
                padding: 8px 16px;
                border: 1px solid #404040;
                border-bottom: none;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
            }
            QTabBar::tab:selected {
                background-color: #1e1e1e;
                color: #e0e0e0;
                border-bottom: 1px solid #1e1e1e;
            }
            QTabBar::tab:hover {
                background-color: #3d3d3d;
            }
        """)
        
        # Create two image views
        self.image_view_clear = ZoomableImageView()
        self.image_view_clear.setMinimumSize(600, 400)
        
        self.image_view_detections = ZoomableImageView()
        self.image_view_detections.setMinimumSize(600, 400)
        
        # Add tabs
        self.image_tabs.addTab(self.image_view_clear, "Clear Image")
        self.image_tabs.addTab(self.image_view_detections, "With Detections")
        
        # Image view container with navigation arrows
        image_container = QWidget()
        image_container_layout = QHBoxLayout(image_container)
        image_container_layout.setContentsMargins(0, 0, 0, 0)
        image_container_layout.setSpacing(0)
        
        # Left navigation arrow
        self.prev_image_btn = QPushButton("◀")
        self.prev_image_btn.setStyleSheet("""
            QPushButton {
                background-color: rgba(45, 45, 45, 200);
                color: #e0e0e0;
                border: none;
                font-size: 24px;
                padding: 10px;
                min-width: 50px;
            }
            QPushButton:hover {
                background-color: rgba(74, 158, 255, 200);
            }
            QPushButton:disabled {
                background-color: rgba(45, 45, 45, 100);
                color: #606060;
            }
        """)
        self.prev_image_btn.setToolTip("Previous Image (←)")
        self.prev_image_btn.setEnabled(False)
        self.prev_image_btn.clicked.connect(self.navigate_previous_image)
        
        # Right navigation arrow
        self.next_image_btn = QPushButton("▶")
        self.next_image_btn.setStyleSheet(self.prev_image_btn.styleSheet())
        self.next_image_btn.setToolTip("Next Image (→)")
        self.next_image_btn.setEnabled(False)
        self.next_image_btn.clicked.connect(self.navigate_next_image)
        
        image_container_layout.addWidget(self.prev_image_btn)
        image_container_layout.addWidget(self.image_tabs, 1)
        image_container_layout.addWidget(self.next_image_btn)
        
        image_layout.addLayout(zoom_controls)
        image_layout.addWidget(image_container, 1)
        image_group.setLayout(image_layout)
        
        # Connect zoom buttons to current active view
        self.image_tabs.currentChanged.connect(self.on_image_tab_changed)
        self.zoom_in_btn.clicked.connect(lambda: self.get_current_image_view().zoom_in())
        self.zoom_out_btn.clicked.connect(lambda: self.get_current_image_view().zoom_out())
        self.reset_zoom_btn.clicked.connect(lambda: self.get_current_image_view().reset_zoom())
        
        # Right side: Details
        details_group = QGroupBox("Details")
        details_group.setStyleSheet(image_group.styleSheet())
        details_layout = QVBoxLayout()
        details_layout.setSpacing(16)
        
        # Image path
        self.path_label = QLabel()
        self.path_label.setWordWrap(True)
        self.path_label.setStyleSheet("color: #a0a0a0; font-size: 12px;")
        details_layout.addWidget(QLabel("Path:"))
        details_layout.addWidget(self.path_label)
        
        # Statistics
        stats_layout = QGridLayout()
        stats_layout.setSpacing(12)
        
        self.faces_count_label = QLabel("Faces: -")
        self.scenes_count_label = QLabel("Scenes: -")
        self.objects_count_label = QLabel("Objects: -")
        
        for label in [self.faces_count_label, self.scenes_count_label, self.objects_count_label]:
            label.setStyleSheet("color: #e0e0e0; font-size: 14px;")
        
        stats_layout.addWidget(QLabel("Detections:"), 0, 0)
        stats_layout.addWidget(self.faces_count_label, 0, 1)
        stats_layout.addWidget(self.scenes_count_label, 1, 1)
        stats_layout.addWidget(self.objects_count_label, 2, 1)
        
        details_layout.addLayout(stats_layout)
        details_layout.addSpacing(16)
        
        # Faces section
        faces_group = QGroupBox("Faces")
        faces_group.setStyleSheet(image_group.styleSheet())
        faces_layout = QVBoxLayout()
        self.faces_list = QLabel("No faces detected")
        self.faces_list.setWordWrap(True)
        self.faces_list.setStyleSheet("color: #a0a0a0; font-size: 12px;")
        faces_layout.addWidget(self.faces_list)
        faces_group.setLayout(faces_layout)
        details_layout.addWidget(faces_group)
        
        # Scenes section
        scenes_group = QGroupBox("Scenes")
        scenes_group.setStyleSheet(image_group.styleSheet())
        scenes_layout = QVBoxLayout()
        self.scenes_list = QLabel("No scenes detected")
        self.scenes_list.setWordWrap(True)
        self.scenes_list.setStyleSheet("color: #a0a0a0; font-size: 12px;")
        scenes_layout.addWidget(self.scenes_list)
        scenes_group.setLayout(scenes_layout)
        details_layout.addWidget(scenes_group)
        
        # Objects section
        objects_group = QGroupBox("Objects")
        objects_group.setStyleSheet(image_group.styleSheet())
        objects_layout = QVBoxLayout()
        self.objects_list = QLabel("No objects detected")
        self.objects_list.setWordWrap(True)
        self.objects_list.setStyleSheet("color: #a0a0a0; font-size: 12px;")
        objects_layout.addWidget(self.objects_list)
        objects_group.setLayout(objects_layout)
        details_layout.addWidget(objects_group)
        
        details_layout.addStretch()
        details_group.setLayout(details_layout)
        
        # Related Images section
        related_images_group = QGroupBox("Related Images")
        related_images_group.setStyleSheet(image_group.styleSheet())
        related_images_layout = QVBoxLayout()
        related_images_layout.setSpacing(12)
        
        # Create tab widget for Person, Scene, Object
        self.related_tabs = QTabWidget()
        self.related_tabs.setStyleSheet("""
            QTabWidget::pane {
                border: 1px solid #404040;
                border-radius: 4px;
                background-color: #1e1e1e;
            }
            QTabBar::tab {
                background-color: #2d2d2d;
                color: #a0a0a0;
                padding: 8px 16px;
                border: 1px solid #404040;
                border-bottom: none;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
            }
            QTabBar::tab:selected {
                background-color: #1e1e1e;
                color: #e0e0e0;
                border-bottom: 1px solid #1e1e1e;
            }
            QTabBar::tab:hover {
                background-color: #3d3d3d;
            }
        """)
        
        # Create tabs for Person, Scene, Object
        self.person_tab = self.create_related_images_tab("person")
        self.scene_tab = self.create_related_images_tab("scene")
        self.object_tab = self.create_related_images_tab("object")
        
        self.related_tabs.addTab(self.person_tab, "Person")
        self.related_tabs.addTab(self.scene_tab, "Scene")
        self.related_tabs.addTab(self.object_tab, "Object")
        
        related_images_layout.addWidget(self.related_tabs)
        related_images_group.setLayout(related_images_layout)
        
        # Add to scroll content layout
        scroll_content_layout.addWidget(image_group, 2)  # Image takes 2/3 of space
        
        # Right side: Details and Related Images
        right_side_layout = QVBoxLayout()
        right_side_layout.setSpacing(16)
        right_side_layout.addWidget(details_group, 1)
        right_side_layout.addWidget(related_images_group, 1)
        
        right_side_widget = QWidget()
        right_side_widget.setLayout(right_side_layout)
        scroll_content_layout.addWidget(right_side_widget, 1)  # Right side takes 1/3
        
        scroll.setWidget(content_widget)
        content_layout.addWidget(scroll)
        
        main_layout.addLayout(content_layout)
        
        # Setup keyboard shortcuts
        self.setup_shortcuts()
    
    def get_current_image_view(self) -> ZoomableImageView:
        """Get the currently active image view based on selected tab"""
        current_index = self.image_tabs.currentIndex()
        if current_index == 0:
            return self.image_view_clear
        else:
            return self.image_view_detections
    
    def on_image_tab_changed(self, index: int):
        """Handle image tab change - update zoom button connections"""
        # Reconnect zoom buttons to the new active view
        current_view = self.get_current_image_view()
        # Disconnect old connections
        try:
            self.zoom_in_btn.clicked.disconnect()
            self.zoom_out_btn.clicked.disconnect()
            self.reset_zoom_btn.clicked.disconnect()
        except:
            pass
        # Connect to new view
        self.zoom_in_btn.clicked.connect(current_view.zoom_in)
        self.zoom_out_btn.clicked.connect(current_view.zoom_out)
        self.reset_zoom_btn.clicked.connect(current_view.reset_zoom)
    
    def create_related_images_tab(self, graph_type: str) -> QWidget:
        """Create a tab for displaying related images"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(8)
        layout.setContentsMargins(8, 8, 8, 8)
        
        # Scroll area for image grid
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setStyleSheet("""
            QScrollArea {
                border: 1px solid #404040;
                border-radius: 4px;
                background-color: #1e1e1e;
            }
        """)
        
        # Container for grid
        grid_container = QWidget()
        grid_container.setStyleSheet("background-color: #1e1e1e;")
        grid_layout = QGridLayout(grid_container)
        grid_layout.setSpacing(12)
        grid_layout.setContentsMargins(12, 12, 12, 12)
        scroll.setWidget(grid_container)
        
        # Store references for later use
        if graph_type == "person":
            self.person_grid_layout = grid_layout
            self.person_scroll = scroll
        elif graph_type == "scene":
            self.scene_grid_layout = grid_layout
            self.scene_scroll = scroll
        elif graph_type == "object":
            self.object_grid_layout = grid_layout
            self.object_scroll = scroll
        
        layout.addWidget(scroll)
        
        return tab
    
    def setup_shortcuts(self):
        """Setup keyboard shortcuts for zoom and navigation"""
        # Zoom shortcuts - connect to current view getter
        zoom_in_shortcut = QShortcut(QKeySequence("Ctrl++"), self)
        zoom_in_shortcut.activated.connect(lambda: self.get_current_image_view().zoom_in())
        
        zoom_in_shortcut2 = QShortcut(QKeySequence("Ctrl+="), self)
        zoom_in_shortcut2.activated.connect(lambda: self.get_current_image_view().zoom_in())
        
        zoom_out_shortcut = QShortcut(QKeySequence("Ctrl+-"), self)
        zoom_out_shortcut.activated.connect(lambda: self.get_current_image_view().zoom_out())
        
        reset_zoom_shortcut = QShortcut(QKeySequence("Ctrl+0"), self)
        reset_zoom_shortcut.activated.connect(lambda: self.get_current_image_view().reset_zoom())
        
        # Navigation shortcuts
        prev_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Left), self)
        prev_shortcut.activated.connect(self.navigate_previous_image)
        
        next_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Right), self)
        next_shortcut.activated.connect(self.navigate_next_image)
        
        # Make shortcuts work even when image view has focus
        self.image_view_clear.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.image_view_detections.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        # Set focus to current image view so keyboard shortcuts work immediately
        self.get_current_image_view().setFocus()
    
    def keyPressEvent(self, event: QKeyEvent):
        """Handle key press events"""
        current_view = self.get_current_image_view()
        if event.key() == Qt.Key.Key_Left:
            self.navigate_previous_image()
        elif event.key() == Qt.Key.Key_Right:
            self.navigate_next_image()
        elif event.key() == Qt.Key.Key_Plus or event.key() == Qt.Key.Key_Equal:
            if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                current_view.zoom_in()
        elif event.key() == Qt.Key.Key_Minus:
            if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                current_view.zoom_out()
        elif event.key() == Qt.Key.Key_0:
            if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                current_view.reset_zoom()
        else:
            super().keyPressEvent(event)
    
    def load_image(self, image_path: str, session_id: str = None, previous_page: str = None):
        """Load image and all associated data
        
        Args:
            image_path: Path to the image
            session_id: Session ID if coming from gallery
            previous_page: 'gallery' or 'index_list' to track where we came from
        """
        self.current_image_path = image_path
        self.current_session_id = session_id
        self.previous_page = previous_page or 'gallery'  # Default to gallery if not specified
        
        # Load session images list for navigation
        self.load_session_images()
        
        try:
            # Update title
            filename = os.path.basename(image_path)
            self.title_label.setText(f"Image Detail: {filename}")
            self.path_label.setText(image_path)
            
            # Update breadcrumbs
            breadcrumbs = [
                BreadcrumbItem("Index Sessions", self.navigate_to_index_list.emit),
            ]
            
            if session_id:
                try:
                    from data.models.index_session import IndexSession
                    session = IndexSession.get(IndexSession.session_id == session_id)
                    breadcrumbs.append(
                        BreadcrumbItem(
                            session.session_name or "Gallery",
                            lambda checked, sid=session_id: self.navigate_to_gallery.emit(sid)
                        )
                    )
                except:
                    pass
            
            breadcrumbs.append(BreadcrumbItem(filename))
            self.breadcrumb_header.set_breadcrumbs(breadcrumbs)
            
            # Load clear image first
            self.load_image_clear(image_path)
            
            # Update navigation buttons
            self.update_navigation_buttons()
            
            # Load node data first, then load image with detections
            try:
                node = KnowledgeGraphNode.get(KnowledgeGraphNode.image_path == image_path)
                self.current_node_id = node.node_id
                try:
                    self.current_node = KnowledgeGraphNodeDC.from_model(node)
                    # Now load image with detections after node is loaded
                    self.load_image_with_detections(image_path)
                    self.update_details()
                except Exception as e:
                    print(f"Error loading node data for {image_path}: {e}")
                    import traceback
                    traceback.print_exc()
                    # Still try to show the image even if node data fails
                    self.current_node = None
                    self.load_image_with_detections(image_path)  # Load without detections
                    self.update_details()
            except KnowledgeGraphNode.DoesNotExist:
                print(f"No node found for image: {image_path}")
                self.current_node = None
                self.current_node_id = None
                self.load_image_with_detections(image_path)  # Load without detections
                self.update_details()
            except Exception as e:
                print(f"Error loading node: {e}")
                import traceback
                traceback.print_exc()
                self.current_node = None
                self.current_node_id = None
                self.load_image_with_detections(image_path)  # Load without detections
                self.update_details()
            
            # Load knowledge graphs and show related images
            self.load_related_images()
                
        except Exception as e:
            print(f"Error loading image: {e}")
            import traceback
            traceback.print_exc()
            # Show error in both image views
            error_pixmap = QPixmap(600, 400)
            error_pixmap.fill(QColor("#1e1e1e"))
            painter = QPainter(error_pixmap)
            painter.setPen(QPen(QColor("#f44336")))
            painter.setFont(QFont("Arial", 16))
            painter.drawText(error_pixmap.rect(), Qt.AlignmentFlag.AlignCenter, f"Error: {str(e)}")
            painter.end()
            self.image_view_clear.set_image(error_pixmap)
            self.image_view_detections.set_image(error_pixmap)
    
    def load_session_images(self):
        """Load list of images in the current session for navigation"""
        self.session_images = []
        self.current_image_index = -1
        
        if not self.current_session_id:
            return
        
        try:
            from data.models.index_session import IndexSession
            session = IndexSession.get(IndexSession.session_id == self.current_session_id)
            
            # Get all nodes for this session
            nodes = list(KnowledgeGraphNode.select().where(
                KnowledgeGraphNode.session == session
            ))
            
            # Get image paths that exist
            self.session_images = [node.image_path for node in nodes if os.path.exists(node.image_path)]
            
            # Find current image index
            if self.current_image_path in self.session_images:
                self.current_image_index = self.session_images.index(self.current_image_path)
            
        except Exception as e:
            print(f"Error loading session images: {e}")
            self.session_images = []
            self.current_image_index = -1
    
    def update_navigation_buttons(self):
        """Update navigation arrow button states"""
        has_prev = self.current_image_index > 0
        has_next = self.current_image_index >= 0 and self.current_image_index < len(self.session_images) - 1
        
        self.prev_image_btn.setEnabled(has_prev)
        self.next_image_btn.setEnabled(has_next)
    
    def navigate_previous_image(self):
        """Navigate to previous image in session"""
        if self.current_image_index > 0:
            self.current_image_index -= 1
            new_image_path = self.session_images[self.current_image_index]
            self.load_image(new_image_path, self.current_session_id, self.previous_page)
    
    def navigate_next_image(self):
        """Navigate to next image in session"""
        if (self.current_image_index >= 0 and 
            self.current_image_index < len(self.session_images) - 1):
            self.current_image_index += 1
            new_image_path = self.session_images[self.current_image_index]
            self.load_image(new_image_path, self.current_session_id, self.previous_page)
    
    def load_image_clear(self, image_path: str):
        """Load image without any bounding boxes"""
        try:
            if not os.path.exists(image_path):
                error_pixmap = QPixmap(600, 400)
                error_pixmap.fill(QColor("#1e1e1e"))
                painter = QPainter(error_pixmap)
                painter.setPen(QPen(QColor("#f44336")))
                painter.setFont(QFont("Arial", 16))
                painter.drawText(error_pixmap.rect(), Qt.AlignmentFlag.AlignCenter, f"Image not found: {os.path.basename(image_path)}")
                painter.end()
                self.image_view_clear.set_image(error_pixmap)
                return
            
            # Load image with OpenCV
            img = cv2.imread(image_path)
            if img is None:
                error_pixmap = QPixmap(600, 400)
                error_pixmap.fill(QColor("#1e1e1e"))
                painter = QPainter(error_pixmap)
                painter.setPen(QPen(QColor("#f44336")))
                painter.setFont(QFont("Arial", 16))
                painter.drawText(error_pixmap.rect(), Qt.AlignmentFlag.AlignCenter, f"Could not load image")
                painter.end()
                self.image_view_clear.set_image(error_pixmap)
                return
            
            # Convert BGR to RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Convert to QPixmap
            from PyQt6.QtGui import QImage
            height, width, channel = img_rgb.shape
            bytes_per_line = 3 * width
            q_image = QImage(img_rgb.data, width, height, bytes_per_line, QImage.Format.Format_RGB888)
            pixmap = QPixmap.fromImage(q_image)
            
            # Set image in zoomable view
            self.image_view_clear.set_image(pixmap)
                
        except Exception as e:
            print(f"Error loading clear image: {e}")
            import traceback
            traceback.print_exc()
            # Show error in image view
            error_pixmap = QPixmap(600, 400)
            error_pixmap.fill(QColor("#1e1e1e"))
            painter = QPainter(error_pixmap)
            painter.setPen(QPen(QColor("#f44336")))
            painter.setFont(QFont("Arial", 16))
            painter.drawText(error_pixmap.rect(), Qt.AlignmentFlag.AlignCenter, f"Error: {str(e)}")
            painter.end()
            self.image_view_clear.set_image(error_pixmap)
    
    def load_image_with_detections(self, image_path: str):
        """Load image and draw bounding boxes for faces, objects"""
        try:
            if not os.path.exists(image_path):
                error_pixmap = QPixmap(600, 400)
                error_pixmap.fill(QColor("#1e1e1e"))
                painter = QPainter(error_pixmap)
                painter.setPen(QPen(QColor("#f44336")))
                painter.setFont(QFont("Arial", 16))
                painter.drawText(error_pixmap.rect(), Qt.AlignmentFlag.AlignCenter, f"Image not found: {os.path.basename(image_path)}")
                painter.end()
                self.image_view_detections.set_image(error_pixmap)
                return
            
            # Load image with OpenCV
            img = cv2.imread(image_path)
            if img is None:
                error_pixmap = QPixmap(600, 400)
                error_pixmap.fill(QColor("#1e1e1e"))
                painter = QPainter(error_pixmap)
                painter.setPen(QPen(QColor("#f44336")))
                painter.setFont(QFont("Arial", 16))
                painter.drawText(error_pixmap.rect(), Qt.AlignmentFlag.AlignCenter, f"Could not load image")
                painter.end()
                self.image_view_detections.set_image(error_pixmap)
                return
            
            # Convert BGR to RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            # Make a copy to avoid modifying the original array
            img_rgb = img_rgb.copy()
            h, w = img_rgb.shape[:2]
            
            # Draw bounding boxes if node exists
            if self.current_node:
                # Draw face bounding boxes
                for face in self.current_node.faces:
                    if face.bbox and len(face.bbox) >= 4:
                        # Face bbox is stored as [x, y, width, height] in absolute pixels
                        x, y, width, height = face.bbox[0], face.bbox[1], face.bbox[2], face.bbox[3]
                        x, y, width, height = int(x), int(y), int(width), int(height)
                        
                        # Ensure coordinates are within image bounds
                        x = max(0, min(x, w - 1))
                        y = max(0, min(y, h - 1))
                        width = min(width, w - x)
                        height = min(height, h - y)
                        
                        if width > 0 and height > 0:
                            cv2.rectangle(img_rgb, (x, y), (x + width, y + height), (0, 255, 0), 2)
                            # Add label
                            label = f"Face"
                            if face.person_id:
                                label = f"{face.person_id}"
                            if face.det_score:
                                label += f" ({face.det_score:.2f})"
                            cv2.putText(img_rgb, label, (x, max(y - 5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # Draw object bounding boxes
                for obj in self.current_node.objects:
                    # Objects bbox can be either [x1, y1, x2, y2] or [x, y, width, height]
                    bbox = None
                    if hasattr(obj, 'bbox') and obj.bbox is not None and len(obj.bbox) >= 4:
                        bbox = obj.bbox
                    
                    if bbox and len(bbox) >= 4:
                        # Check if bbox is in [x1, y1, x2, y2] format (YOLO format)
                        # If x2 > x1 and y2 > y1 and values are reasonable, assume it's [x1, y1, x2, y2]
                        x1, y1, val3, val4 = bbox[0], bbox[1], bbox[2], bbox[3]
                        
                        # Heuristic: if val3 > x1 and val4 > y1, it's likely [x1, y1, x2, y2]
                        # Otherwise, assume [x, y, width, height]
                        if val3 > x1 and val4 > y1 and val3 <= w and val4 <= h:
                            # Format: [x1, y1, x2, y2]
                            x1, y1, x2, y2 = int(x1), int(y1), int(val3), int(val4)
                            # Ensure coordinates are within image bounds
                            x1 = max(0, min(x1, w - 1))
                            y1 = max(0, min(y1, h - 1))
                            x2 = max(x1 + 1, min(x2, w))
                            y2 = max(y1 + 1, min(y2, h))
                        else:
                            # Format: [x, y, width, height]
                            x, y, width, height = int(x1), int(y1), int(val3), int(val4)
                            # Ensure coordinates are within image bounds
                            x = max(0, min(x, w - 1))
                            y = max(0, min(y, h - 1))
                            width = min(width, w - x)
                            height = min(height, h - y)
                            x1, y1, x2, y2 = x, y, x + width, y + height
                        
                        if x2 > x1 and y2 > y1:
                            color = (255, 0, 0)  # Red for objects
                            cv2.rectangle(img_rgb, (x1, y1), (x2, y2), color, 2)
                            # Add label
                            label = obj.class_name if obj.class_name else "Object"
                            if obj.confidence:
                                label += f" ({obj.confidence:.2f})"
                            cv2.putText(img_rgb, label, (x1, max(y1 - 5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            # Convert to QPixmap
            from PyQt6.QtGui import QImage
            height, width, channel = img_rgb.shape
            bytes_per_line = 3 * width
            q_image = QImage(img_rgb.data, width, height, bytes_per_line, QImage.Format.Format_RGB888)
            pixmap = QPixmap.fromImage(q_image)
            
            # Set image in zoomable view
            self.image_view_detections.set_image(pixmap)
                
        except Exception as e:
            print(f"Error loading image with detections: {e}")
            import traceback
            traceback.print_exc()
            # Show error in image view
            error_pixmap = QPixmap(600, 400)
            error_pixmap.fill(QColor("#1e1e1e"))
            painter = QPainter(error_pixmap)
            painter.setPen(QPen(QColor("#f44336")))
            painter.setFont(QFont("Arial", 16))
            painter.drawText(error_pixmap.rect(), Qt.AlignmentFlag.AlignCenter, f"Error: {str(e)}")
            painter.end()
            self.image_view_detections.set_image(error_pixmap)
    
    def update_details(self):
        """Update the details panel with node information"""
        if not self.current_node:
            self.faces_count_label.setText("Faces: -")
            self.scenes_count_label.setText("Scenes: -")
            self.objects_count_label.setText("Objects: -")
            self.faces_list.setText("No faces detected")
            self.scenes_list.setText("No scenes detected")
            self.objects_list.setText("No objects detected")
            return
        
        # Update counts
        num_faces = len(self.current_node.faces)
        num_scenes = len(self.current_node.scenes)
        num_objects = len(self.current_node.objects)
        
        self.faces_count_label.setText(f"Faces: {num_faces}")
        self.scenes_count_label.setText(f"Scenes: {num_scenes}")
        self.objects_count_label.setText(f"Objects: {num_objects}")
        
        # Update faces list
        if num_faces > 0:
            faces_text = []
            for i, face in enumerate(self.current_node.faces, 1):
                face_info = f"{i}. "
                if face.det_score:
                    face_info += f"Score: {face.det_score:.2f}, "
                if face.age:
                    face_info += f"Age: {face.age}, "
                if face.gender:
                    face_info += f"Gender: {face.gender}, "
                if face.person_id:
                    face_info += f"Person ID: {face.person_id}"
                faces_text.append(face_info.rstrip(", "))
            self.faces_list.setText("\n".join(faces_text) if faces_text else "No details available")
        else:
            self.faces_list.setText("No faces detected")
        
        # Update scenes list
        if num_scenes > 0:
            scenes_text = []
            for i, scene in enumerate(self.current_node.scenes, 1):
                scene_info = f"{i}. "
                if scene.scene_label:
                    scene_info += f"{scene.scene_label}, "
                if scene.confidence:
                    scene_info += f"Confidence: {scene.confidence:.2f}"
                scenes_text.append(scene_info.rstrip(", "))
            self.scenes_list.setText("\n".join(scenes_text) if scenes_text else "No details available")
        else:
            self.scenes_list.setText("No scenes detected")
        
        # Update objects list
        if num_objects > 0:
            objects_text = []
            for i, obj in enumerate(self.current_node.objects, 1):
                obj_info = f"{i}. "
                if obj.class_name:
                    obj_info += f"{obj.class_name}, "
                if obj.confidence:
                    obj_info += f"Confidence: {obj.confidence:.2f}"
                objects_text.append(obj_info.rstrip(", "))
            self.objects_list.setText("\n".join(objects_text) if objects_text else "No details available")
        else:
            self.objects_list.setText("No objects detected")
        
        # Reload both images with updated detections
        if self.current_image_path:
            self.load_image_clear(self.current_image_path)
            self.load_image_with_detections(self.current_image_path)
    
    def on_back_clicked(self):
        """Handle back button click - navigate to previous page"""
        if self.previous_page == 'gallery' and self.current_session_id:
            # Go back to gallery
            self.navigate_to_gallery.emit(self.current_session_id)
        else:
            # Default to index list
            self.navigate_to_index_list.emit()
    
    def load_related_images(self):
        """Load knowledge graphs and display related images"""
        if not self.current_session_id or not self.current_node_id:
            self.clear_related_images()
            return
        
        try:
            # Load knowledge graphs from pickle files
            knowledge_graphs_dir = os.path.join(".indexes", "knowledge_graphs", self.current_session_id)
            
            # Load face graph
            face_graph_path = os.path.join(knowledge_graphs_dir, "face_graph.pkl")
            if os.path.exists(face_graph_path):
                try:
                    self.face_graph = KnowledgeGraph.from_pickle(face_graph_path)
                except Exception as e:
                    print(f"Error loading face graph: {e}")
                    self.face_graph = None
            else:
                self.face_graph = None
            
            # Load scene graph
            scene_graph_path = os.path.join(knowledge_graphs_dir, "scene_graph.pkl")
            if os.path.exists(scene_graph_path):
                try:
                    self.scene_graph = KnowledgeGraph.from_pickle(scene_graph_path)
                except Exception as e:
                    print(f"Error loading scene graph: {e}")
                    self.scene_graph = None
            else:
                self.scene_graph = None
            
            # Load object graph (if it exists)
            object_graph_path = os.path.join(knowledge_graphs_dir, "object_graph.pkl")
            if os.path.exists(object_graph_path):
                try:
                    self.object_graph = KnowledgeGraph.from_pickle(object_graph_path)
                except Exception as e:
                    print(f"Error loading object graph: {e}")
                    self.object_graph = None
            else:
                self.object_graph = None
            
            # Display related images for each graph
            self.display_related_images("person", self.face_graph, self.person_grid_layout)
            self.display_related_images("scene", self.scene_graph, self.scene_grid_layout)
            self.display_related_images("object", self.object_graph, self.object_grid_layout)
            
        except Exception as e:
            print(f"Error loading related images: {e}")
            import traceback
            traceback.print_exc()
            self.clear_related_images()
    
    def display_related_images(self, graph_type: str, graph: KnowledgeGraph, grid_layout: QGridLayout):
        """Display related images in the grid layout"""
        # Clear existing thumbnails
        for i in reversed(range(grid_layout.count())):
            item = grid_layout.itemAt(i)
            if item:
                widget = item.widget()
                if widget:
                    widget.setParent(None)
        
        if not graph or not self.current_node_id:
            no_images_label = QLabel("No related images found")
            no_images_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            no_images_label.setStyleSheet("""
                color: #a0a0a0; 
                font-size: 14px; 
                padding: 20px;
            """)
            grid_layout.addWidget(no_images_label, 0, 0, 1, 3)
            return
        
        # Get neighbors
        try:
            neighbor_ids = graph.get_neighbors(self.current_node_id)
        except Exception:
            neighbor_ids = []
        
        if not neighbor_ids:
            no_images_label = QLabel("No related images found")
            no_images_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            no_images_label.setStyleSheet("""
                color: #a0a0a0; 
                font-size: 14px; 
                padding: 20px;
            """)
            grid_layout.addWidget(no_images_label, 0, 0, 1, 3)
            return
        
        # Get neighbor nodes and their image paths
        related_images = []
        for neighbor_id in neighbor_ids:
            try:
                neighbor_node = graph.get_node(neighbor_id)
                if neighbor_node and neighbor_node.image_path and os.path.exists(neighbor_node.image_path):
                    # Get similarity score if available
                    similarity = graph.get_edge_similarity(self.current_node_id, neighbor_id)
                    related_images.append((neighbor_node.image_path, similarity))
            except Exception as e:
                print(f"Error getting neighbor node {neighbor_id}: {e}")
                continue
        
        # Sort by similarity (highest first) if available
        related_images.sort(key=lambda x: x[1] if x[1] is not None else 0.0, reverse=True)
        
        # Display thumbnails (3 columns)
        row, col = 0, 0
        max_cols = 3
        
        for image_path, similarity in related_images:
            thumbnail = self.create_related_image_thumbnail(image_path, similarity)
            thumbnail.clicked.connect(
                lambda path=image_path: self.load_image(path, self.current_session_id, self.previous_page)
            )
            
            grid_layout.addWidget(thumbnail, row, col)
            
            col += 1
            if col >= max_cols:
                col = 0
                row += 1
    
    def create_related_image_thumbnail(self, image_path: str, similarity: float = None) -> QFrame:
        """Create a thumbnail widget for related images"""
        class ClickableThumbnail(QFrame):
            clicked = pyqtSignal(str)
            
            def __init__(self, image_path: str, similarity: float = None):
                super().__init__()
                self.image_path = image_path
                self.similarity = similarity
                self.setFrameStyle(QFrame.Shape.Box)
                self.setLineWidth(1)
                self.setCursor(Qt.CursorShape.PointingHandCursor)
                self.setStyleSheet("""
                    QFrame {
                        background-color: #2d2d2d;
                        border: 1px solid #404040;
                        border-radius: 4px;
                    }
                """)
                
                layout = QVBoxLayout(self)
                layout.setContentsMargins(6, 6, 6, 6)
                layout.setSpacing(6)
                
                # Similarity label (if available)
                if self.similarity is not None:
                    similarity_label = QLabel(f"Similarity: {self.similarity:.2f}")
                    similarity_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    similarity_label.setStyleSheet("""
                        QLabel {
                            color: #4a9eff;
                            font-size: 9px;
                            padding: 2px;
                        }
                    """)
                    layout.addWidget(similarity_label)
                
                # Image label
                image_label = QLabel()
                image_label.setFixedSize(120, 120)
                image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                image_label.setScaledContents(False)
                image_label.setStyleSheet("""
                    QLabel {
                        background-color: #1e1e1e;
                        border: 1px solid #404040;
                        border-radius: 4px;
                    }
                """)
                
                # Load thumbnail
                if os.path.exists(image_path):
                    try:
                        pixmap = QPixmap(image_path)
                        if not pixmap.isNull():
                            scaled_pixmap = pixmap.scaled(
                                120, 120,
                                Qt.AspectRatioMode.KeepAspectRatio,
                                Qt.TransformationMode.SmoothTransformation
                            )
                            image_label.setPixmap(scaled_pixmap)
                        else:
                            image_label.setText("Invalid")
                    except Exception:
                        image_label.setText("Error")
                else:
                    image_label.setText("Not Found")
                
                # Filename label
                filename = os.path.basename(image_path)
                if len(filename) > 15:
                    filename = filename[:12] + "..."
                filename_label = QLabel(filename)
                filename_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                filename_label.setWordWrap(True)
                filename_label.setMaximumWidth(120)
                filename_label.setStyleSheet("""
                    QLabel {
                        color: #e0e0e0;
                        font-size: 10px;
                        padding: 2px;
                    }
                """)
                
                layout.addWidget(image_label)
                layout.addWidget(filename_label)
            
            def mousePressEvent(self, event):
                if event.button() == Qt.MouseButton.LeftButton:
                    self.clicked.emit(self.image_path)
                super().mousePressEvent(event)
            
            def enterEvent(self, event):
                self.setStyleSheet("""
                    QFrame {
                        background-color: #3d3d3d;
                        border: 1px solid #4a9eff;
                        border-radius: 4px;
                    }
                """)
                super().enterEvent(event)
            
            def leaveEvent(self, event):
                self.setStyleSheet("""
                    QFrame {
                        background-color: #2d2d2d;
                        border: 1px solid #404040;
                        border-radius: 4px;
                    }
                """)
                super().leaveEvent(event)
        
        thumbnail = ClickableThumbnail(image_path)
        return thumbnail
    
    def clear_related_images(self):
        """Clear all related images"""
        for grid_layout in [self.person_grid_layout, self.scene_grid_layout, self.object_grid_layout]:
            if grid_layout:
                for i in reversed(range(grid_layout.count())):
                    item = grid_layout.itemAt(i)
                    if item:
                        widget = item.widget()
                        if widget:
                            widget.setParent(None)
