from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QScrollArea, QFrame, QGroupBox, QComboBox, QTabWidget,
    QLineEdit, QApplication, QInputDialog, QCheckBox, QSplitter, QScrollBar
)
from PyQt6.QtCore import Qt, pyqtSignal, QSize, QTimer
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtGui import QPixmap, QColor, QImage
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import networkx as nx
from core.knowledge_graph.network import KnowledgeGraph
from types import SimpleNamespace
from core.state.shared_state import SharedState
from core.faiss_stores.stores import get_stores
from data.models.knowledge_graph.node import KnowledgeGraphNode
from data.models.index_session import IndexSession
from data.models.knowledge_graph.node_face_association import NodeFaceAssociation
from data.models.knowledge_graph.node_scene_association import NodeSceneAssociation
from data.models.knowledge_graph.node_object_association import NodeObjectAssociation
from data.models.face_index_item import FaceIndexItem
from data.models.scene_index_item import SceneIndexItem
from data.models.object_index_item import ObjectIndexItem
from core.face_indexer.index_item import FaceIndexItemDC
import cv2
import numpy as np
from gui.components.breadcrumb_header import BreadcrumbHeader, BreadcrumbItem
import os
from gui.theme import get_dark_stylesheet, get_button_primary_style, get_status_color


class ImageThumbnail(QFrame):
    """Clickable image thumbnail with hover effect"""
    clicked = pyqtSignal(str)  # Emits image_path
    
    def __init__(self, image_path: str, node_id: str = None):
        super().__init__()
        self.image_path = image_path
        self.node_id = node_id
        self.setFrameStyle(QFrame.Shape.Box)
        self.setLineWidth(1)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        
        # Dark theme styling
        self.setStyleSheet("""
            QFrame {
                background-color: #2d2d2d;
                border: 1px solid #404040;
                border-radius: 4px;
            }
        """)
        
        # Layout
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        
        # Image label
        self.image_label = QLabel()
        self.image_label.setFixedSize(220, 220)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setScaledContents(False)
        self.image_label.setStyleSheet("""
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
                        220, 220,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation
                    )
                    self.image_label.setPixmap(scaled_pixmap)
                else:
                    self.image_label.setText("Invalid\nImage")
                    self.image_label.setStyleSheet("""
                        QLabel {
                            background-color: #1e1e1e;
                            border: 1px solid #404040;
                            border-radius: 4px;
                            color: #a0a0a0;
                        }
                    """)
            except Exception as e:
                self.image_label.setText("Load\nError")
                self.image_label.setStyleSheet("""
                    QLabel {
                        background-color: #1e1e1e;
                        border: 1px solid #404040;
                        border-radius: 4px;
                        color: #a0a0a0;
                    }
                """)
        else:
            self.image_label.setText("Image\nNot Found")
            self.image_label.setStyleSheet("""
                QLabel {
                    background-color: #1e1e1e;
                    border: 1px solid #404040;
                    border-radius: 4px;
                    color: #a0a0a0;
                }
            """)
        
        # Filename label
        filename = os.path.basename(image_path)
        if len(filename) > 25:
            filename = filename[:22] + "..."
        self.filename_label = QLabel(filename)
        self.filename_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.filename_label.setWordWrap(True)
        self.filename_label.setMaximumWidth(220)
        self.filename_label.setStyleSheet("""
            QLabel {
                color: #e0e0e0;
                font-size: 12px;
                padding: 4px;
            }
        """)
        self.filename_label.setToolTip(os.path.basename(image_path))  # Full name on hover
        
        layout.addWidget(self.image_label)
        layout.addWidget(self.filename_label)
    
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


class FaceThumbnail(QFrame):
    """Clickable face thumbnail with hover effect"""
    face_clicked = pyqtSignal(object)        # Emits FaceIndexItemDC
    edit_requested = pyqtSignal(object)      # Emits FaceIndexItemDC
    
    def __init__(self, face_item: FaceIndexItemDC, cropped_face_pixmap: QPixmap):
        super().__init__()
        self.face_item = face_item
        self.image_path = face_item.image_path
        self.setFrameStyle(QFrame.Shape.Box)
        self.setLineWidth(1)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        
        # Dark theme styling
        self.setStyleSheet("""
            QFrame {
                background-color: #2d2d2d;
                border: 1px solid #404040;
                border-radius: 4px;
            }
        """)
        
        # Layout
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        
        # Face image label
        self.face_label = QLabel()
        self.face_label.setFixedSize(180, 180)
        self.face_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.face_label.setScaledContents(False)
        self.face_label.setStyleSheet("""
            QLabel {
                background-color: #1e1e1e;
                border: 1px solid #404040;
                border-radius: 4px;
            }
        """)
        
        # Set cropped face pixmap
        if not cropped_face_pixmap.isNull():
            scaled_pixmap = cropped_face_pixmap.scaled(
                180, 180,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            self.face_label.setPixmap(scaled_pixmap)
        else:
            self.face_label.setText("Face\nNot Found")
            self.face_label.setStyleSheet("""
                QLabel {
                    background-color: #1e1e1e;
                    border: 1px solid #404040;
                    border-radius: 4px;
                    color: #a0a0a0;
                }
            """)
        
        # Info label
        info_text = []
        if face_item.person_id:
            info_text.append(f"Person: {face_item.person_id}")
        if face_item.age:
            info_text.append(f"Age: {face_item.age}")
        if face_item.gender:
            info_text.append(f"Gender: {face_item.gender}")
        if face_item.det_score:
            info_text.append(f"Score: {face_item.det_score:.2f}")
        
        self.info_label = QLabel("\n".join(info_text) if info_text else "Face")
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.info_label.setWordWrap(True)
        self.info_label.setMaximumWidth(180)
        self.info_label.setStyleSheet("""
            QLabel {
                color: #e0e0e0;
                font-size: 11px;
                padding: 4px;
            }
        """)
        
        # Edit button
        self.edit_button = QPushButton("Edit person_id")
        self.edit_button.setStyleSheet(get_button_primary_style())
        self.edit_button.clicked.connect(self.on_edit_clicked)
        
        layout.addWidget(self.face_label)
        layout.addWidget(self.info_label)
        layout.addWidget(self.edit_button)
    
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.face_clicked.emit(self.face_item)
        super().mousePressEvent(event)
    
    def on_edit_clicked(self):
        self.edit_requested.emit(self.face_item)
    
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


class GraphVisualizationWidget(QWidget):
    """Widget for visualizing knowledge graphs with NetworkX and matplotlib"""
    node_clicked = pyqtSignal(str, str)  # Emits (image_path, session_id)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_graph = None
        self.session_id = None
        self.node_positions = {}
        self.node_data_map = {}  # node_id -> node_data for quick lookup
        self.zoom_factor = 1.0
        self.init_ui()
    
    def init_ui(self):
        """Initialize the UI with matplotlib canvas and controls"""
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # Controls bar
        controls = QHBoxLayout()
        controls.setSpacing(8)
        
        self.zoom_in_btn = QPushButton("Zoom In +")
        self.zoom_in_btn.setStyleSheet(get_button_primary_style())
        self.zoom_in_btn.clicked.connect(self.zoom_in)
        
        self.zoom_out_btn = QPushButton("Zoom Out -")
        self.zoom_out_btn.setStyleSheet(get_button_primary_style())
        self.zoom_out_btn.clicked.connect(self.zoom_out)
        
        self.reset_zoom_btn = QPushButton("Reset Zoom")
        self.reset_zoom_btn.setStyleSheet(get_button_primary_style())
        self.reset_zoom_btn.clicked.connect(self.reset_zoom)
        
        self.info_label = QLabel("No graph loaded")
        self.info_label.setStyleSheet("color: #a0a0a0; font-size: 12px;")
        
        controls.addWidget(self.zoom_in_btn)
        controls.addWidget(self.zoom_out_btn)
        controls.addWidget(self.reset_zoom_btn)
        controls.addStretch()
        controls.addWidget(self.info_label)
        
        layout.addLayout(controls)
        
        # Matplotlib figure
        self.figure = Figure(figsize=(12, 8), facecolor='#1e1e1e')
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet("background-color: #1e1e1e;")
        
        # Connect mouse events
        self.canvas.mpl_connect('button_press_event', self.on_click)
        
        layout.addWidget(self.canvas, 1)
        
        # Set dark theme for matplotlib
        plt.style.use('dark_background')
        
        # Add keyboard shortcuts for zoom
        zoom_in_shortcut = QShortcut(QKeySequence("Ctrl+="), self)
        zoom_in_shortcut.activated.connect(self.zoom_in)
        
        zoom_out_shortcut = QShortcut(QKeySequence("Ctrl+-"), self)
        zoom_out_shortcut.activated.connect(self.zoom_out)
        
        reset_zoom_shortcut = QShortcut(QKeySequence("Ctrl+0"), self)
        reset_zoom_shortcut.activated.connect(self.reset_zoom)
    
    def load_graph(self, graph: KnowledgeGraph, session_id: str):
        """Load and visualize a knowledge graph"""
        self.current_graph = graph
        self.session_id = session_id
        self.zoom_factor = 1.0
        self.node_data_map = {}
        self.draw_graph()
    
    def draw_graph(self):
        """Draw the graph using NetworkX and matplotlib"""
        if not self.current_graph or len(self.current_graph.nodes) == 0:
            self.show_empty_message("Graph is empty")
            return
        
        self.figure.clear()
        ax = self.figure.add_subplot(111, facecolor='#1e1e1e')
        ax.set_facecolor('#1e1e1e')
        
        nx_graph = self.current_graph.get_networkx_graph()
        
        if nx_graph.number_of_nodes() == 0:
            self.show_empty_message("No nodes in graph")
            return
        
        # Use spring layout for positioning
        self.node_positions = nx.spring_layout(nx_graph, k=1, iterations=50)
        
        # Store node data for click detection
        self.node_data_map = {}
        for node_id in nx_graph.nodes():
            node_data = nx_graph.nodes[node_id].get('node_data')
            if node_data:
                self.node_data_map[node_id] = node_data
        
        # Scale positions by zoom factor
        scaled_positions = {node: (pos[0] * self.zoom_factor, pos[1] * self.zoom_factor) 
                           for node, pos in self.node_positions.items()}
        
        # Draw edges
        edges = nx_graph.edges(data=True)
        edge_colors = []
        edge_widths = []
        for u, v, data in edges:
            similarity = data.get('similarity', data.get('weight', 0.0))
            edge_colors.append(plt.cm.viridis(similarity))
            edge_widths.append(max(0.5, similarity * 2))
        
        nx.draw_networkx_edges(nx_graph, scaled_positions, ax=ax, 
                              edge_color=edge_colors, width=edge_widths, 
                              alpha=0.6, arrows=False)
        
        # Draw nodes
        node_colors = ['#4a9eff' for _ in nx_graph.nodes()]
        nx.draw_networkx_nodes(nx_graph, scaled_positions, ax=ax,
                              node_color=node_colors, node_size=300,
                              alpha=0.8, edgecolors='#2d2d2d', linewidths=1)
        
        # Draw labels (shortened image names)
        labels = {}
        for node_id in nx_graph.nodes():
            node_data = nx_graph.nodes[node_id].get('node_data')
            if node_data:
                img_name = os.path.basename(node_data.image_path)
                # Truncate long names
                if len(img_name) > 15:
                    img_name = img_name[:12] + "..."
                labels[node_id] = img_name
        
        nx.draw_networkx_labels(nx_graph, scaled_positions, labels, ax=ax,
                               font_size=8, font_color='#e0e0e0')
        
        ax.axis('off')
        ax.set_aspect('equal')
        
        # Update info
        num_nodes = nx_graph.number_of_nodes()
        num_edges = nx_graph.number_of_edges()
        self.info_label.setText(f"Nodes: {num_nodes} | Edges: {num_edges} | Zoom: {self.zoom_factor:.1f}x")
        
        self.canvas.draw()
    
    def on_click(self, event):
        """Handle mouse click on graph"""
        if not self.current_graph or event.inaxes is None or event.button != 1:
            return
        
        # Find closest node
        min_dist = float('inf')
        clicked_node = None
        
        # Calculate click distance threshold based on zoom (nodes are ~0.05 units in radius)
        click_threshold = 0.15 / self.zoom_factor if self.zoom_factor > 0 else 0.15
        
        scaled_positions = {node: (pos[0] * self.zoom_factor, pos[1] * self.zoom_factor) 
                           for node, pos in self.node_positions.items()}
        
        for node_id, pos in scaled_positions.items():
            dist = ((event.xdata - pos[0]) ** 2 + (event.ydata - pos[1]) ** 2) ** 0.5
            if dist < min_dist:
                min_dist = dist
                clicked_node = node_id
        
        # If click is close enough to a node
        if clicked_node and min_dist < click_threshold:
            node_data = self.node_data_map.get(clicked_node)
            if node_data and node_data.image_path:
                self.node_clicked.emit(node_data.image_path, self.session_id)
    
    def zoom_in(self):
        """Zoom in on the graph"""
        self.zoom_factor *= 1.2
        if self.current_graph:
            self.draw_graph()
    
    def zoom_out(self):
        """Zoom out on the graph"""
        self.zoom_factor *= 0.8
        if self.current_graph:
            self.draw_graph()
    
    def reset_zoom(self):
        """Reset zoom to default"""
        self.zoom_factor = 1.0
        if self.current_graph:
            self.draw_graph()
    
    def show_empty_message(self, message: str):
        """Show an empty state message"""
        self.figure.clear()
        ax = self.figure.add_subplot(111, facecolor='#1e1e1e')
        ax.set_facecolor('#1e1e1e')
        ax.text(0.5, 0.5, message, ha='center', va='center', 
               fontsize=16, color='#a0a0a0', transform=ax.transAxes)
        ax.axis('off')
        self.info_label.setText(message)
        self.canvas.draw()


class IndexGalleryWindow(QWidget):
    # Signal to navigate back to index list
    navigate_back = pyqtSignal()
    # Signal to navigate to index list
    navigate_to_index_list = pyqtSignal()
    # Signal to view image detail
    view_image_detail = pyqtSignal(str, str)  # Emits (image_path, session_id)
    
    def __init__(self, shared_state: SharedState):
        super().__init__()
        self.shared_state = shared_state
        self.current_session_id = None
        self.current_session = None
        self.all_nodes = []  # Store all nodes for pagination
        self.current_page = 1
        self.items_per_page = 20  # Default items per page
        # Faces tab state
        self.all_faces = []  # Store all unique faces
        self.faces_current_page = 1
        self.faces_items_per_page = 20
        self.faces_filtered = False
        # Search tab state
        self.search_results = []
        self.search_current_page = 1
        self.search_items_per_page = 12
        self.search_base_results = []  # Unfiltered base results (all images or last search)
        # Filter state for search
        self.selected_persons = set()
        self.selected_scenes = set()
        self.selected_objects = set()
        self.init_ui()
    
    def init_ui(self):
        # Apply dark theme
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
        
        self.title_label = QLabel("Image Gallery")
        self.title_label.setStyleSheet("font-size: 28px; font-weight: 600; color: #e0e0e0;")
        content_layout.addWidget(self.title_label)
        
        # Create tab widget
        self.tab_widget = QTabWidget()
        self.tab_widget.setStyleSheet("""
            QTabWidget::pane {
                border: 1px solid #404040;
                border-radius: 4px;
                background-color: #1e1e1e;
            }
            QTabBar::tab {
                background-color: #2d2d2d;
                color: #a0a0a0;
                padding: 10px 20px;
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
        
        # Create tabs
        self.gallery_tab = self.create_gallery_tab()
        self.faces_tab = self.create_faces_tab()
        self.search_tab = self.create_search_tab()
        self.visualise_tab = self.create_visualise_tab()
        
        self.tab_widget.addTab(self.gallery_tab, "Gallery")
        self.tab_widget.addTab(self.faces_tab, "Faces")
        self.tab_widget.addTab(self.search_tab, "Search")
        self.tab_widget.addTab(self.visualise_tab, "Visualise")
        
        content_layout.addWidget(self.tab_widget, 1)
        
        main_layout.addLayout(content_layout)
    
    def create_gallery_tab(self) -> QWidget:
        """Create the Gallery tab with image grid and pagination"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(16)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # Session info group
        self.info_group = QGroupBox("Session Information")
        self.info_group.setStyleSheet("""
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
        info_layout = QVBoxLayout()
        info_layout.setSpacing(8)
        
        self.info_label = QLabel("No session loaded")
        self.info_label.setStyleSheet("color: #a0a0a0; font-size: 14px;")
        
        # Statistics labels
        stats_layout = QHBoxLayout()
        stats_layout.setSpacing(24)
        
        self.images_count_label = QLabel("Images: -")
        self.faces_count_label = QLabel("Faces: -")
        self.scenes_count_label = QLabel("Scenes: -")
        self.objects_count_label = QLabel("Objects: -")
        
        for label in [self.images_count_label, self.faces_count_label, 
                     self.scenes_count_label, self.objects_count_label]:
            label.setStyleSheet("color: #e0e0e0; font-size: 14px; font-weight: 500;")
            stats_layout.addWidget(label)
        
        stats_layout.addStretch()
        
        info_layout.addWidget(self.info_label)
        info_layout.addLayout(stats_layout)
        self.info_group.setLayout(info_layout)
        
        # Pagination controls
        pagination_group = QGroupBox("Pagination")
        pagination_group.setStyleSheet(self.info_group.styleSheet())
        pagination_layout = QHBoxLayout()
        pagination_layout.setSpacing(12)
        
        self.page_info_label = QLabel("Page 1 of 1")
        self.page_info_label.setStyleSheet("color: #e0e0e0; font-size: 14px; font-weight: 500;")
        
        self.prev_button = QPushButton("← Previous")
        self.prev_button.setStyleSheet(get_button_primary_style())
        self.prev_button.setEnabled(False)
        self.prev_button.clicked.connect(self.go_to_previous_page)
        
        self.next_button = QPushButton("Next →")
        self.next_button.setStyleSheet(get_button_primary_style())
        self.next_button.setEnabled(False)
        self.next_button.clicked.connect(self.go_to_next_page)
        
        # Items per page selector
        items_per_page_label = QLabel("Items per page:")
        items_per_page_label.setStyleSheet("color: #a0a0a0; font-size: 12px;")
        self.items_per_page_combo = QComboBox()
        self.items_per_page_combo.addItems(["10", "20", "30", "50", "100"])
        self.items_per_page_combo.setCurrentText("20")
        self.items_per_page_combo.setStyleSheet("""
            QComboBox {
                padding: 4px 8px;
                min-width: 80px;
            }
        """)
        self.items_per_page_combo.currentTextChanged.connect(self.on_items_per_page_changed)
        
        pagination_layout.addWidget(self.page_info_label)
        pagination_layout.addStretch()
        pagination_layout.addWidget(items_per_page_label)
        pagination_layout.addWidget(self.items_per_page_combo)
        pagination_layout.addWidget(self.prev_button)
        pagination_layout.addWidget(self.next_button)
        
        pagination_group.setLayout(pagination_layout)
        
        # Scroll area for image grid
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("""
            QScrollArea {
                border: 1px solid #404040;
                border-radius: 4px;
                background-color: #1e1e1e;
            }
        """)
        
        # Container for grid
        self.grid_container = QWidget()
        self.grid_container.setStyleSheet("background-color: #1e1e1e;")
        self.grid_layout = QGridLayout(self.grid_container)
        self.grid_layout.setSpacing(16)
        self.grid_layout.setContentsMargins(16, 16, 16, 16)
        scroll.setWidget(self.grid_container)
        
        # Loading label (initially hidden)
        self.loading_label = QLabel("Loading images...")
        self.loading_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.loading_label.setStyleSheet("color: #a0a0a0; font-size: 16px; padding: 40px;")
        self.loading_label.hide()
        
        # Add to layout
        layout.addWidget(self.info_group)
        layout.addWidget(pagination_group)
        layout.addWidget(self.loading_label)
        layout.addWidget(scroll, 1)  # Stretch factor
        
        return tab
    
    def create_faces_tab(self) -> QWidget:
        """Create the Faces tab showing unique faces"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(16)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # Faces pagination controls
        faces_pagination_group = QGroupBox("Pagination")
        faces_pagination_group.setStyleSheet("""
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
        faces_pagination_layout = QHBoxLayout()
        faces_pagination_layout.setSpacing(12)
        
        self.faces_page_info_label = QLabel("Page 1 of 1")
        self.faces_page_info_label.setStyleSheet("color: #e0e0e0; font-size: 14px; font-weight: 500;")
        
        self.faces_prev_button = QPushButton("← Previous")
        self.faces_prev_button.setStyleSheet(get_button_primary_style())
        self.faces_prev_button.setEnabled(False)
        self.faces_prev_button.clicked.connect(self.go_to_previous_faces_page)
        
        self.faces_next_button = QPushButton("Next →")
        self.faces_next_button.setStyleSheet(get_button_primary_style())
        self.faces_next_button.setEnabled(False)
        self.faces_next_button.clicked.connect(self.go_to_next_faces_page)
        
        # Items per page selector
        faces_items_per_page_label = QLabel("Items per page:")
        faces_items_per_page_label.setStyleSheet("color: #a0a0a0; font-size: 12px;")
        self.faces_items_per_page_combo = QComboBox()
        self.faces_items_per_page_combo.addItems(["10", "20", "30", "50", "100"])
        self.faces_items_per_page_combo.setCurrentText("20")
        self.faces_items_per_page_combo.setStyleSheet("""
            QComboBox {
                padding: 4px 8px;
                min-width: 80px;
            }
        """)
        self.faces_items_per_page_combo.currentTextChanged.connect(self.on_faces_items_per_page_changed)
        
        faces_pagination_layout.addWidget(self.faces_page_info_label)
        faces_pagination_layout.addStretch()
        faces_pagination_layout.addWidget(faces_items_per_page_label)
        faces_pagination_layout.addWidget(self.faces_items_per_page_combo)
        faces_pagination_layout.addWidget(self.faces_prev_button)
        faces_pagination_layout.addWidget(self.faces_next_button)
        
        faces_pagination_group.setLayout(faces_pagination_layout)
        
        # Scroll area for faces grid
        faces_scroll = QScrollArea()
        faces_scroll.setWidgetResizable(True)
        faces_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        faces_scroll.setStyleSheet("""
            QScrollArea {
                border: 1px solid #404040;
                border-radius: 4px;
                background-color: #1e1e1e;
            }
        """)
        
        # Container for faces grid
        self.faces_grid_container = QWidget()
        self.faces_grid_container.setStyleSheet("background-color: #1e1e1e;")
        self.faces_grid_layout = QGridLayout(self.faces_grid_container)
        self.faces_grid_layout.setSpacing(16)
        self.faces_grid_layout.setContentsMargins(16, 16, 16, 16)
        faces_scroll.setWidget(self.faces_grid_container)
        
        # Loading label for faces
        self.faces_loading_label = QLabel("Loading faces...")
        self.faces_loading_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.faces_loading_label.setStyleSheet("color: #a0a0a0; font-size: 16px; padding: 40px;")
        self.faces_loading_label.hide()

        # Filter info and clear button (back button)
        self.faces_filter_info = QLabel("")
        self.faces_filter_info.setStyleSheet("color: #a0a0a0; font-size: 14px; font-weight: 500;")
        self.faces_filter_info.hide()
        self.faces_clear_filter_button = QPushButton("← Back to Faces")
        self.faces_clear_filter_button.setStyleSheet("""
            QPushButton {
                background-color: #4a9eff;
                color: white;
                border: none;
                border-radius: 6px;
                padding: 10px 20px;
                font-size: 14px;
                font-weight: 600;
                min-width: 150px;
            }
            QPushButton:hover {
                background-color: #5aaeff;
            }
            QPushButton:pressed {
                background-color: #3a8eef;
            }
        """)
        self.faces_clear_filter_button.clicked.connect(self.clear_faces_filter)
        self.faces_clear_filter_button.hide()
        
        # Back button container at the top
        self.faces_back_container = QFrame()
        self.faces_back_container.setStyleSheet("""
            QFrame {
                background-color: #2d2d2d;
                border: 1px solid #404040;
                border-radius: 4px;
                padding: 12px;
            }
        """)
        self.faces_back_container.hide()
        back_layout = QHBoxLayout(self.faces_back_container)
        back_layout.setContentsMargins(12, 8, 12, 8)
        back_layout.addWidget(self.faces_filter_info)
        back_layout.addStretch()
        back_layout.addWidget(self.faces_clear_filter_button)
        
        layout.addWidget(self.faces_back_container)
        layout.addWidget(faces_pagination_group)
        layout.addWidget(self.faces_loading_label)
        layout.addWidget(faces_scroll, 1)
        
        return tab
    
    def create_search_tab(self) -> QWidget:
        """Create the Search tab with text-based CLIP search and filter sidebar"""
        tab = QWidget()
        main_layout = QHBoxLayout(tab)
        main_layout.setSpacing(16)
        main_layout.setContentsMargins(16, 16, 16, 16)
        
        # Create splitter for sidebar and main content
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setStyleSheet("""
            QSplitter::handle {
                background-color: #404040;
                width: 2px;
            }
        """)
        
        # Left sidebar with filters
        sidebar = self.create_search_sidebar()
        sidebar.setMaximumWidth(300)
        sidebar.setMinimumWidth(250)
        
        # Right main content area
        main_content = QWidget()
        content_layout = QVBoxLayout(main_content)
        content_layout.setSpacing(16)
        content_layout.setContentsMargins(0, 0, 0, 0)
        
        # Input row
        input_row = QHBoxLayout()
        input_row.setSpacing(8)
        
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search images by text (CLIP)")
        self.search_input.setStyleSheet("""
            QLineEdit {
                padding: 10px;
                border: 1px solid #404040;
                border-radius: 4px;
                background-color: #1e1e1e;
                color: #e0e0e0;
            }
        """)
        self.search_input.returnPressed.connect(self.run_text_search)
        
        self.search_button = QPushButton("Search")
        self.search_button.setStyleSheet(get_button_primary_style())
        self.search_button.clicked.connect(self.run_text_search)

        # Sort option
        self.search_sort_combo = QComboBox()
        self.search_sort_combo.addItems([
            "Sort by similarity",
            "Sort by confidence"
        ])
        self.search_sort_combo.setStyleSheet("""
            QComboBox {
                padding: 8px;
                border: 1px solid #404040;
                border-radius: 4px;
                background-color: #1e1e1e;
                color: #e0e0e0;
            }
            QComboBox QAbstractItemView {
                background-color: #1e1e1e;
                selection-background-color: #4a9eff;
                color: #e0e0e0;
            }
        """)
        
        input_row.addWidget(self.search_input, 1)
        input_row.addWidget(self.search_sort_combo)
        input_row.addWidget(self.search_button)
        
        # Status label
        self.search_status_label = QLabel("Enter a query to search related images.")
        self.search_status_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self.search_status_label.setStyleSheet("color: #a0a0a0; font-size: 12px;")

        # Pagination controls for search
        search_pagination_group = QGroupBox("Pagination")
        search_pagination_group.setStyleSheet("""
            QGroupBox {
                font-size: 14px;
                font-weight: 600;
                border: 1px solid #404040;
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 12px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 6px;
            }
        """)
        search_pagination_layout = QHBoxLayout()
        search_pagination_layout.setContentsMargins(8, 8, 8, 8)
        search_pagination_layout.setSpacing(10)

        self.search_page_info_label = QLabel("Page 1 of 1 (0 results)")
        self.search_prev_button = QPushButton("Previous")
        self.search_prev_button.setStyleSheet(get_button_primary_style())
        self.search_prev_button.clicked.connect(self.go_to_previous_search_page)
        self.search_prev_button.setEnabled(False)

        self.search_next_button = QPushButton("Next")
        self.search_next_button.setStyleSheet(get_button_primary_style())
        self.search_next_button.clicked.connect(self.go_to_next_search_page)
        self.search_next_button.setEnabled(False)

        search_items_per_page_label = QLabel("Items per page:")
        search_items_per_page_label.setStyleSheet("color: #e0e0e0;")
        self.search_items_per_page_combo = QComboBox()
        self.search_items_per_page_combo.addItems(["6", "9", "12", "15"])
        self.search_items_per_page_combo.setCurrentText("12")
        self.search_items_per_page_combo.setStyleSheet("""
            QComboBox {
                padding: 8px;
                border: 1px solid #404040;
                border-radius: 4px;
                background-color: #1e1e1e;
                color: #e0e0e0;
            }
            QComboBox QAbstractItemView {
                background-color: #1e1e1e;
                selection-background-color: #4a9eff;
                color: #e0e0e0;
            }
        """)
        self.search_items_per_page_combo.currentTextChanged.connect(self.on_search_items_per_page_changed)

        search_pagination_layout.addWidget(self.search_page_info_label)
        search_pagination_layout.addStretch()
        search_pagination_layout.addWidget(search_items_per_page_label)
        search_pagination_layout.addWidget(self.search_items_per_page_combo)
        search_pagination_layout.addWidget(self.search_prev_button)
        search_pagination_layout.addWidget(self.search_next_button)
        search_pagination_group.setLayout(search_pagination_layout)
        
        # Results grid
        self.search_grid_container = QWidget()
        self.search_grid_container.setStyleSheet("background-color: #1e1e1e;")
        self.search_grid_layout = QGridLayout(self.search_grid_container)
        self.search_grid_layout.setSpacing(16)
        self.search_grid_layout.setContentsMargins(16, 16, 16, 16)
        
        search_scroll = QScrollArea()
        search_scroll.setWidgetResizable(True)
        search_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        search_scroll.setStyleSheet("""
            QScrollArea {
                border: 1px solid #404040;
                border-radius: 4px;
                background-color: #1e1e1e;
            }
        """)
        search_scroll.setWidget(self.search_grid_container)
        
        content_layout.addLayout(input_row)
        content_layout.addWidget(self.search_status_label)
        content_layout.addWidget(search_pagination_group)
        content_layout.addWidget(search_scroll, 1)
        
        # Add widgets to splitter
        splitter.addWidget(sidebar)
        splitter.addWidget(main_content)
        splitter.setStretchFactor(0, 0)  # Sidebar doesn't stretch
        splitter.setStretchFactor(1, 1)   # Main content stretches
        
        main_layout.addWidget(splitter)
        
        return tab
    
    def create_search_sidebar(self) -> QWidget:
        """Create the filter sidebar with Persons, Scenes, and Objects"""
        sidebar = QWidget()
        sidebar.setStyleSheet("""
            QWidget {
                background-color: #1e1e1e;
            }
        """)
        layout = QVBoxLayout(sidebar)
        layout.setSpacing(12)
        layout.setContentsMargins(12, 12, 12, 12)
        
        # Title
        title = QLabel("Filters")
        title.setStyleSheet("font-size: 18px; font-weight: 600; color: #e0e0e0; padding: 8px;")
        layout.addWidget(title)
        
        # Scroll area for filter sections
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("""
            QScrollArea {
                border: none;
                background-color: #1e1e1e;
            }
        """)
        
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setSpacing(12)
        scroll_layout.setContentsMargins(0, 0, 0, 0)
        
        # Persons section
        self.persons_group, self.persons_container = self.create_filter_section("Persons", scroll_content)
        self.persons_checkboxes = {}  # person_id -> QCheckBox
        scroll_layout.addWidget(self.persons_group)
        
        # Scenes section
        self.scenes_group, self.scenes_container = self.create_filter_section("Scenes", scroll_content)
        self.scenes_checkboxes = {}  # scene_label -> QCheckBox
        scroll_layout.addWidget(self.scenes_group)
        
        # Objects section
        self.objects_group, self.objects_container = self.create_filter_section("Objects", scroll_content)
        self.objects_checkboxes = {}  # class_name -> QCheckBox
        scroll_layout.addWidget(self.objects_group)
        
        scroll_layout.addStretch()
        scroll.setWidget(scroll_content)
        layout.addWidget(scroll)
        
        # Clear filters button
        clear_button = QPushButton("Clear All Filters")
        clear_button.setStyleSheet(get_button_primary_style())
        clear_button.clicked.connect(self.clear_search_filters)
        layout.addWidget(clear_button)
        
        return sidebar
    
    def create_filter_section(self, title: str, parent: QWidget):
        """Create an expandable filter section"""
        group = QGroupBox(title)
        group.setCheckable(True)
        group.setChecked(True)
        group.setStyleSheet("""
            QGroupBox {
                font-size: 14px;
                font-weight: 600;
                border: 1px solid #404040;
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 12px;
                background-color: #2d2d2d;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 6px;
                color: #e0e0e0;
            }
            QGroupBox::indicator {
                width: 12px;
                height: 12px;
            }
            QGroupBox::indicator:unchecked {
                image: none;
                border: 1px solid #404040;
                background-color: #1e1e1e;
            }
            QGroupBox::indicator:checked {
                image: none;
                border: 1px solid #4a9eff;
                background-color: #4a9eff;
            }
        """)
        
        layout = QVBoxLayout(group)
        layout.setSpacing(6)
        layout.setContentsMargins(12, 20, 12, 12)
        
        # Container for checkboxes (will be populated when loading entities)
        container = QWidget()
        container_layout = QVBoxLayout(container)
        container_layout.setSpacing(4)
        container_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(container)
        
        return group, container
    
    def create_visualise_tab(self) -> QWidget:
        """Create the Visualise tab with knowledge graph visualization"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(16)
        layout.setContentsMargins(16, 16, 16, 16)
        
        # Create inner tab widget for Faces, Objects, Scenes
        inner_tabs = QTabWidget()
        inner_tabs.setStyleSheet("""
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
        
        # Create visualization widgets for each graph type
        self.face_graph_widget = GraphVisualizationWidget(self)
        self.scene_graph_widget = GraphVisualizationWidget(self)
        self.object_graph_widget = GraphVisualizationWidget(self)
        
        # Connect node click signals to navigate to image detail
        self.face_graph_widget.node_clicked.connect(
            lambda img_path, sess_id: self.view_image_detail.emit(img_path, sess_id)
        )
        self.scene_graph_widget.node_clicked.connect(
            lambda img_path, sess_id: self.view_image_detail.emit(img_path, sess_id)
        )
        self.object_graph_widget.node_clicked.connect(
            lambda img_path, sess_id: self.view_image_detail.emit(img_path, sess_id)
        )
        
        inner_tabs.addTab(self.face_graph_widget, "Faces")
        inner_tabs.addTab(self.scene_graph_widget, "Scenes")
        inner_tabs.addTab(self.object_graph_widget, "Objects")
        
        layout.addWidget(inner_tabs, 1)
        
        return tab
    
    def load_visualisation_graphs(self):
        """Load knowledge graphs for visualization"""
        if not self.current_session_id:
            return
        
        try:
            knowledge_graphs_dir = os.path.join(".indexes", "knowledge_graphs", self.current_session_id)
            
            # Load face graph
            face_graph_path = os.path.join(knowledge_graphs_dir, "face_graph.pkl")
            if os.path.exists(face_graph_path):
                face_graph = KnowledgeGraph.from_pickle(face_graph_path)
                self.face_graph_widget.load_graph(face_graph, self.current_session_id)
            else:
                self.face_graph_widget.show_empty_message("Face graph not available")
            
            # Load scene graph
            scene_graph_path = os.path.join(knowledge_graphs_dir, "scene_graph.pkl")
            if os.path.exists(scene_graph_path):
                scene_graph = KnowledgeGraph.from_pickle(scene_graph_path)
                self.scene_graph_widget.load_graph(scene_graph, self.current_session_id)
            else:
                self.scene_graph_widget.show_empty_message("Scene graph not available")
            
            # Load object graph
            object_graph_path = os.path.join(knowledge_graphs_dir, "object_graph.pkl")
            if os.path.exists(object_graph_path):
                object_graph = KnowledgeGraph.from_pickle(object_graph_path)
                self.object_graph_widget.load_graph(object_graph, self.current_session_id)
            else:
                self.object_graph_widget.show_empty_message("Object graph not available")
                
        except Exception as e:
            import traceback
            print(f"Error loading visualization graphs: {e}")
            print(traceback.format_exc())
    
    def update_breadcrumbs(self):
        """Update breadcrumbs based on current session"""
        breadcrumbs = [
            BreadcrumbItem("Index Sessions", self.navigate_to_index_list.emit),
        ]
        
        if self.current_session:
            breadcrumbs.append(
                BreadcrumbItem(self.current_session.session_name or "Gallery")
            )
        else:
            breadcrumbs.append(BreadcrumbItem("Gallery"))
        
        self.breadcrumb_header.set_breadcrumbs(breadcrumbs)
    
    def load_session(self, session_id: str):
        """Load and display all images from a session"""
        self.current_session_id = session_id
        
        # Show loading state
        if hasattr(self, 'loading_label') and self.loading_label:
            self.loading_label.show()
        
        # Clear existing thumbnails (with safety check)
        if hasattr(self, 'grid_layout') and self.grid_layout is not None:
            try:
                for i in reversed(range(self.grid_layout.count())):
                    item = self.grid_layout.itemAt(i)
                    if item:
                        widget = item.widget()
                        if widget:
                            widget.setParent(None)
            except RuntimeError:
                # Layout might have been deleted, recreate it
                pass
        
        try:
            # Get session
            session = IndexSession.get(IndexSession.session_id == session_id)
            self.current_session = session

            print(f"Session: {session}")
            
            # Get all nodes for this session
            nodes = list(KnowledgeGraphNode.select().where(
                KnowledgeGraphNode.session == session
            ))
            
            # Update header
            self.title_label.setText(f"Gallery: {session.session_name}")
            
            # Update breadcrumbs
            self.update_breadcrumbs()
            
            # Update session info
            folder_path = session.folder_path
            if len(folder_path) > 60:
                folder_path = "..." + folder_path[-57:]
            
            # Normalize status display (handle variations)
            status = session.status.lower() if session.status else "unknown"
            if "progress" in status or "in_progress" in status:
                status_display = "In Progress"
            elif "completed" in status:
                status_display = "Completed"
            elif "failed" in status:
                status_display = "Failed"
            elif "cancelled" in status:
                status_display = "Cancelled"
            else:
                status_display = session.status.title() if session.status else "Unknown"
            
            status_color = get_status_color(status)
            status_text = f'<span style="color: {status_color};">{status_display}</span>'
            
            self.info_label.setText(
                f"<b>Folder:</b> {folder_path}<br>"
                f"<b>Status:</b> {status_text}"
            )
            self.info_label.setStyleSheet("color: #a0a0a0; font-size: 14px;")
            
            # Count statistics
            num_nodes = len(nodes)
            num_faces = 0
            num_scenes = 0
            num_objects = 0
            
            if num_nodes > 0:
                # Count faces, scenes, objects for this session
                node_ids = [node.node_id for node in nodes]
                
                try:
                    num_faces = NodeFaceAssociation.select().where(
                        NodeFaceAssociation.node_id.in_(node_ids)
                    ).count()
                except:
                    pass
                
                try:
                    num_scenes = NodeSceneAssociation.select().where(
                        NodeSceneAssociation.node_id.in_(node_ids)
                    ).count()
                except:
                    pass
                
                try:
                    num_objects = NodeObjectAssociation.select().where(
                        NodeObjectAssociation.node_id.in_(node_ids)
                    ).count()
                except:
                    pass
            
            # Update statistics
            self.images_count_label.setText(f"Images: {num_nodes}")
            self.faces_count_label.setText(f"Faces: {num_faces}")
            self.scenes_count_label.setText(f"Scenes: {num_scenes}")
            self.objects_count_label.setText(f"Objects: {num_objects}")
            
            # Store all nodes for pagination
            self.all_nodes = [node for node in nodes if os.path.exists(node.image_path)]
            
            # Hide loading
            self.loading_label.hide()
            
            # Reset to first page and display
            self.current_page = 1
            self.display_current_page()
            
            # Load faces for the Faces tab (with error handling to prevent crashes)
            try:
                self.load_faces()
            except Exception as e:
                import traceback
                print(f"Error loading faces in load_session: {e}")
                print(traceback.format_exc())
                self.all_faces = []
                self.display_current_faces_page()
            
            # Load search filter entities
            try:
                self.load_search_entities()
            except Exception as e:
                import traceback
                print(f"Error loading search entities: {e}")
                print(traceback.format_exc())

            # Initialize search tab with all images (no filters, no query)
            self.search_base_results = self._build_base_results_from_all_nodes()
            self.selected_persons.clear()
            self.selected_scenes.clear()
            self.selected_objects.clear()
            self.search_results = list(self.search_base_results)
            self.search_current_page = 1
            self.display_current_search_page()
            if hasattr(self, "search_status_label"):
                self.search_status_label.setText(f"Showing all {len(self.search_results)} image(s) in this session.")
            
            # Load visualization graphs
            try:
                self.load_visualisation_graphs()
            except Exception as e:
                import traceback
                print(f"Error loading visualization graphs: {e}")
                print(traceback.format_exc())
        
        except IndexSession.DoesNotExist:
            self.loading_label.hide()
            self.info_label.setText(f"<b>Error:</b> Session {session_id} not found")
            self.info_label.setStyleSheet("color: #f44336; font-size: 14px;")
            self.images_count_label.setText("Images: -")
            self.faces_count_label.setText("Faces: -")
            self.scenes_count_label.setText("Scenes: -")
            self.objects_count_label.setText("Objects: -")
            self.all_nodes = []  # Clear nodes on error
            self.all_faces = []  # Clear faces on error
            self.display_current_page()
            self.display_current_faces_page()
        except Exception as e:
            import traceback
            error_msg = f"Error loading session: {str(e)}"
            print(f"Gallery load error: {error_msg}")
            print(traceback.format_exc())
            self.loading_label.hide()
            self.info_label.setText(f"<b>Error:</b> {error_msg}")
            self.info_label.setStyleSheet("color: #f44336; font-size: 14px;")
            self.images_count_label.setText("Images: -")
            self.faces_count_label.setText("Faces: -")
            self.scenes_count_label.setText("Scenes: -")
            self.objects_count_label.setText("Objects: -")
            self.all_nodes = []  # Clear nodes on error
            self.all_faces = []  # Clear faces on error
            self.display_current_page()
            self.display_current_faces_page()
    
    def display_current_page(self):
        """Display the current page of images"""
        # Safety check for grid_layout
        if not hasattr(self, 'grid_layout') or self.grid_layout is None:
            return
        
        # Clear existing thumbnails
        try:
            for i in reversed(range(self.grid_layout.count())):
                item = self.grid_layout.itemAt(i)
                if item:
                    widget = item.widget()
                    if widget:
                        widget.setParent(None)
        except RuntimeError:
            # Layout was deleted, skip clearing
            pass
        
        if len(self.all_nodes) == 0:
            # Show message if no images
            no_images_label = QLabel("No images found in this session")
            no_images_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            no_images_label.setStyleSheet("""
                color: #a0a0a0; 
                font-size: 16px; 
                padding: 50px;
                background-color: #2d2d2d;
                border-radius: 4px;
            """)
            self.grid_layout.addWidget(no_images_label, 0, 0, 1, 5)
            self.update_pagination_controls()
            return
        
        # Calculate pagination
        total_pages = (len(self.all_nodes) + self.items_per_page - 1) // self.items_per_page
        start_idx = (self.current_page - 1) * self.items_per_page
        end_idx = min(start_idx + self.items_per_page, len(self.all_nodes))
        current_page_nodes = self.all_nodes[start_idx:end_idx]
        
        # Create thumbnails for current page (5 columns)
        if not hasattr(self, 'grid_layout') or self.grid_layout is None:
            return
        
        row, col = 0, 0
        max_cols = 5
        
        try:
            for node in current_page_nodes:
                thumbnail = ImageThumbnail(node.image_path, node.node_id)
                thumbnail.clicked.connect(
                    lambda checked, path=node.image_path: self.view_image_detail.emit(path, self.current_session_id)
                )
                
                self.grid_layout.addWidget(thumbnail, row, col)
                
                col += 1
                if col >= max_cols:
                    col = 0
                    row += 1
        except RuntimeError:
            # Layout was deleted, can't add widgets
            print("Warning: grid_layout was deleted, cannot display thumbnails")
            return
        
        # Update pagination controls
        self.update_pagination_controls()
    
    def update_pagination_controls(self):
        """Update pagination button states and page info"""
        if not hasattr(self, 'page_info_label') or self.page_info_label is None:
            return
        
        if len(self.all_nodes) == 0:
            total_pages = 1
        else:
            total_pages = (len(self.all_nodes) + self.items_per_page - 1) // self.items_per_page
        
        try:
            self.page_info_label.setText(f"Page {self.current_page} of {total_pages} ({len(self.all_nodes)} total images)")
            
            # Update button states
            if hasattr(self, 'prev_button') and self.prev_button:
                self.prev_button.setEnabled(self.current_page > 1)
            if hasattr(self, 'next_button') and self.next_button:
                self.next_button.setEnabled(self.current_page < total_pages)
        except RuntimeError:
            # Widgets were deleted
            pass
    
    def go_to_previous_page(self):
        """Navigate to previous page"""
        if self.current_page > 1:
            self.current_page -= 1
            self.display_current_page()
    
    def go_to_next_page(self):
        """Navigate to next page"""
        total_pages = (len(self.all_nodes) + self.items_per_page - 1) // self.items_per_page
        if self.current_page < total_pages:
            self.current_page += 1
            self.display_current_page()
    
    def on_items_per_page_changed(self, value: str):
        """Handle items per page change"""
        try:
            self.items_per_page = int(value)
            self.current_page = 1  # Reset to first page
            self.display_current_page()
        except ValueError:
            pass
    
    def load_faces(self):
        """Load unique faces for the current session"""
        if not self.current_session_id or not self.current_session:
            self.all_faces = []
            self.display_current_faces_page()
            return
        
        self.faces_loading_label.show()
        
        try:
            # Get all nodes for this session
            nodes = list(KnowledgeGraphNode.select().where(
                KnowledgeGraphNode.session == self.current_session
            ))
            
            if not nodes:
                self.all_faces = []
                self.faces_loading_label.hide()
                self.display_current_faces_page()
                return
            
            node_ids = [node.node_id for node in nodes]
            
            # Get all face associations for these nodes
            # Use the node objects directly for the foreign key query
            try:
                face_associations = list(NodeFaceAssociation.select().where(
                    NodeFaceAssociation.node_id.in_(nodes)
                ))
            except Exception:
                # Fallback: try with node IDs if the above fails
                try:
                    face_associations = list(NodeFaceAssociation.select().where(
                        NodeFaceAssociation.node_id.in_(node_ids)
                    ))
                except Exception as e:
                    print(f"Error querying face associations: {e}")
                    face_associations = []
            
            if not face_associations:
                self.all_faces = []
                self.faces_loading_label.hide()
                self.display_current_faces_page()
                return
            
            # Get unique face IDs (access raw foreign key ID)
            face_ids = []
            for fa in face_associations:
                try:
                    # Access the raw foreign key ID to avoid resolving the relationship
                    # Peewee stores FK as fieldname_id for the ID
                    face_id = getattr(fa, 'face_id_id', None)
                    if face_id is None:
                        # Fallback: try to access the foreign key object and get its ID
                        try:
                            face_obj = fa.face_id
                            face_id = face_obj.face_id if face_obj else None
                        except Exception:
                            continue
                    if face_id:
                        face_ids.append(face_id)
                except Exception:
                    continue
            
            face_ids = list(set(face_ids))
            
            # Get face index items
            face_items = []
            for face_id in face_ids:
                try:
                    face_model = FaceIndexItem.get(FaceIndexItem.face_id == face_id)
                    face_dc = FaceIndexItemDC.from_model(face_model)
                    face_items.append(face_dc)
                except (FaceIndexItem.DoesNotExist, Exception) as e:
                    continue
            
            # Group by person_id to get unique faces (one per person)
            # If person_id is None, treat each face as unique
            unique_faces = {}
            for face in face_items:
                person_key = face.person_id if face.person_id else face.face_id
                if person_key not in unique_faces:
                    unique_faces[person_key] = face
            
            self.all_faces = list(unique_faces.values())
            
            self.faces_loading_label.hide()
            self.faces_filtered = False
            self.faces_back_container.hide()
            self.faces_current_page = 1
            self.display_current_faces_page()
            
        except Exception as e:
            import traceback
            print(f"Error loading faces: {e}")
            print(traceback.format_exc())
            self.all_faces = []
            self.faces_loading_label.hide()
            self.display_current_faces_page()
    
    def crop_face_from_image(self, image_path: str, bbox: list) -> QPixmap:
        """Crop face from image using bbox coordinates"""
        try:
            if not os.path.exists(image_path) or not bbox or len(bbox) < 4:
                return QPixmap()
            
            # Load image
            img = cv2.imread(image_path)
            if img is None:
                return QPixmap()
            
            h, w = img.shape[:2]
            
            # Get bbox coordinates
            x = int(bbox[0])
            y = int(bbox[1])
            width = int(bbox[2])
            height = int(bbox[3])
            
            # Ensure coordinates are within bounds
            x = max(0, min(x, w - 1))
            y = max(0, min(y, h - 1))
            width = min(width, w - x)
            height = min(height, h - y)
            
            if width <= 0 or height <= 0:
                return QPixmap()
            
            # Crop face
            cropped = img[y:y+height, x:x+width]
            
            # Convert BGR to RGB
            cropped_rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
            
            # Convert to QPixmap
            height_crop, width_crop, channel = cropped_rgb.shape
            bytes_per_line = 3 * width_crop
            q_image = QImage(cropped_rgb.data, width_crop, height_crop, bytes_per_line, QImage.Format.Format_RGB888)
            return QPixmap.fromImage(q_image)
            
        except Exception as e:
            print(f"Error cropping face: {e}")
            return QPixmap()
    
    def display_current_faces_page(self):
        """Display the current page of faces"""
        # Clear existing face thumbnails
        for i in reversed(range(self.faces_grid_layout.count())):
            item = self.faces_grid_layout.itemAt(i)
            if item:
                widget = item.widget()
                if widget:
                    widget.setParent(None)
        
        if len(self.all_faces) == 0:
            # Show message if no faces
            no_faces_label = QLabel("No faces found in this session")
            no_faces_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            no_faces_label.setStyleSheet("""
                color: #a0a0a0; 
                font-size: 16px; 
                padding: 50px;
                background-color: #2d2d2d;
                border-radius: 4px;
            """)
            self.faces_grid_layout.addWidget(no_faces_label, 0, 0, 1, 5)
            self.update_faces_pagination_controls()
            return
        
        # Calculate pagination
        total_pages = (len(self.all_faces) + self.faces_items_per_page - 1) // self.faces_items_per_page
        start_idx = (self.faces_current_page - 1) * self.faces_items_per_page
        end_idx = min(start_idx + self.faces_items_per_page, len(self.all_faces))
        current_page_faces = self.all_faces[start_idx:end_idx]
        
        # Create thumbnails for current page (5 columns)
        row, col = 0, 0
        max_cols = 5
        
        for face in current_page_faces:
            # Crop face from image
            cropped_pixmap = self.crop_face_from_image(face.image_path, face.bbox)
            
            face_thumbnail = FaceThumbnail(face, cropped_pixmap)
            face_thumbnail.face_clicked.connect(self.on_face_clicked)
            face_thumbnail.edit_requested.connect(self.on_edit_person_id)
            
            self.faces_grid_layout.addWidget(face_thumbnail, row, col)
            
            col += 1
            if col >= max_cols:
                col = 0
                row += 1
        
        # Update pagination controls
        self.update_faces_pagination_controls()
    
    def update_faces_pagination_controls(self):
        """Update faces pagination button states and page info"""
        if len(self.all_faces) == 0:
            total_pages = 1
        else:
            total_pages = (len(self.all_faces) + self.faces_items_per_page - 1) // self.faces_items_per_page
        
        self.faces_page_info_label.setText(f"Page {self.faces_current_page} of {total_pages} ({len(self.all_faces)} unique faces)")
        
        # Update button states
        self.faces_prev_button.setEnabled(self.faces_current_page > 1)
        self.faces_next_button.setEnabled(self.faces_current_page < total_pages)
    
    def go_to_previous_faces_page(self):
        """Navigate to previous faces page"""
        if self.faces_filtered:
            return
        if self.faces_current_page > 1:
            self.faces_current_page -= 1
            self.display_current_faces_page()
    
    def go_to_next_faces_page(self):
        """Navigate to next faces page"""
        if self.faces_filtered:
            return
        total_pages = (len(self.all_faces) + self.faces_items_per_page - 1) // self.faces_items_per_page
        if self.faces_current_page < total_pages:
            self.faces_current_page += 1
            self.display_current_faces_page()
    
    def on_faces_items_per_page_changed(self, value: str):
        """Handle faces items per page change"""
        try:
            self.faces_items_per_page = int(value)
            self.faces_current_page = 1  # Reset to first page
            self.display_current_faces_page()
        except ValueError:
            pass

    def on_face_clicked(self, face_item: FaceIndexItemDC):
        """Show all images for this person or face."""
        # Defer UI rebuild to avoid deleting widgets while handling the click signal
        QTimer.singleShot(0, lambda fi=face_item: self.show_person_images(fi))

    def show_person_images(self, face_item: FaceIndexItemDC):
        """Render all images for the given person/face."""
        try:
            from data.models.face_index_item import FaceIndexItem
            person_key = face_item.person_id or face_item.face_id
            if face_item.person_id:
                queryset = FaceIndexItem.select().where(FaceIndexItem.person_id == face_item.person_id)
            else:
                queryset = FaceIndexItem.select().where(FaceIndexItem.face_id == face_item.face_id)

            image_paths = []
            for fm in queryset:
                if fm.image_path and os.path.exists(fm.image_path):
                    image_paths.append(fm.image_path)

            # Deduplicate
            image_paths = list(dict.fromkeys(image_paths))

            # Clear grid and show thumbnails
            for i in reversed(range(self.faces_grid_layout.count())):
                item = self.faces_grid_layout.itemAt(i)
                if item:
                    w = item.widget()
                    if w:
                        w.setParent(None)

            row = col = 0
            max_cols = 5
            for img_path in image_paths:
                thumb = ImageThumbnail(img_path)
                thumb.clicked.connect(lambda path=img_path: self.view_image_detail.emit(path, self.current_session_id))
                self.faces_grid_layout.addWidget(thumb, row, col)
                col += 1
                if col >= max_cols:
                    col = 0
                    row += 1

            # Update filter state
            self.faces_filtered = True
            self.faces_prev_button.setEnabled(False)
            self.faces_next_button.setEnabled(False)
            self.faces_filter_info.setText(f"Showing {len(image_paths)} image(s) for person: <b>{person_key}</b>")
            self.faces_filter_info.show()
            self.faces_clear_filter_button.show()
            self.faces_back_container.show()
            self.faces_page_info_label.setText(f"{len(image_paths)} image(s) for {person_key}")

        except Exception as e:
            import traceback
            print(f"Error showing person images: {e}")
            print(traceback.format_exc())

    def clear_faces_filter(self):
        """Return to full faces list."""
        self.faces_filtered = False
        self.faces_back_container.hide()
        self.faces_filter_info.hide()
        self.faces_clear_filter_button.hide()
        self.faces_current_page = 1
        self.display_current_faces_page()

    def on_edit_person_id(self, face_item: FaceIndexItemDC):
        """Prompt and update person_id for a face."""
        try:
            text, ok = QInputDialog.getText(self, "Edit person_id", "Enter person_id:", text=face_item.person_id or "")
            if not ok:
                return
            new_person_id = text.strip() or None
            from data.models.face_index_item import FaceIndexItem
            q = FaceIndexItem.update(person_id=new_person_id).where(FaceIndexItem.face_id == face_item.face_id)
            q.execute()
            face_item.person_id = new_person_id
            # Refresh faces list
            self.load_faces()
        except Exception as e:
            import traceback
            print(f"Error updating person_id: {e}")
            print(traceback.format_exc())

    def clear_search_results(self):
        """Clear previous search results in the search tab."""
        if hasattr(self, 'search_grid_layout') and self.search_grid_layout:
            for i in reversed(range(self.search_grid_layout.count())):
                item = self.search_grid_layout.itemAt(i)
                if item:
                    widget = item.widget()
                    if widget:
                        widget.setParent(None)

    def load_search_entities(self):
        """Load unique persons, scenes, and objects for the search filters"""
        if not self.current_session_id or not self.current_session:
            return
        
        try:
            # Get all nodes for this session
            nodes = list(KnowledgeGraphNode.select().where(
                KnowledgeGraphNode.session == self.current_session
            ))
            
            if not nodes:
                return
            
            node_ids = [node.node_id for node in nodes]
            
            # Load Persons
            self._load_persons(nodes)
            
            # Load Scenes
            self._load_scenes(nodes)
            
            # Load Objects
            self._load_objects(nodes)
            
        except Exception as e:
            import traceback
            print(f"Error loading search entities: {e}")
            print(traceback.format_exc())
    
    def _load_persons(self, nodes):
        """Load unique persons/faces from face associations"""
        try:
            # Get image paths and node_ids for this session
            node_ids = [node.node_id for node in nodes]
            image_paths = [node.image_path for node in nodes if os.path.exists(node.image_path)]
            
            # Query FaceIndexItem directly by node_id or image_path
            face_items = []
            try:
                # First try by node_id
                face_items = list(FaceIndexItem.select().where(
                    (FaceIndexItem.node_id.in_(node_ids)) | (FaceIndexItem.image_path.in_(image_paths))
                ))
            except Exception as e:
                print(f"Error querying FaceIndexItem by node_id/image_path: {e}")
                # Fallback: try associations
                try:
                    face_associations = list(NodeFaceAssociation.select().where(
                        NodeFaceAssociation.node_id.in_(nodes)
                    ))
                    for fa in face_associations:
                        if fa.face_id:
                            face_items.append(fa.face_id)
                except Exception as e2:
                    print(f"Error querying face associations: {e2}")
            
            print(f"Found {len(face_items)} face items for {len(nodes)} nodes")
            
            # Get unique person identifiers (person_id if available, otherwise face_id)
            person_identifiers = {}  # identifier -> display_name
            for face_item in face_items:
                try:
                    # Use person_id if available, otherwise use face_id
                    if face_item.person_id:
                        identifier = f"person:{face_item.person_id}"
                        display_name = face_item.person_id
                    else:
                        identifier = f"face:{face_item.face_id}"
                        display_name = f"Face: {face_item.face_id[:12]}..." if len(face_item.face_id) > 12 else f"Face: {face_item.face_id}"
                    
                    if identifier not in person_identifiers:
                        person_identifiers[identifier] = display_name
                except Exception as e:
                    print(f"Error processing face item: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
            
            print(f"Found {len(person_identifiers)} unique persons/faces")
            
            # Clear existing checkboxes
            if self.persons_container:
                layout = self.persons_container.layout()
                if layout:
                    for i in reversed(range(layout.count())):
                        item = layout.itemAt(i)
                        if item:
                            widget = item.widget()
                            if widget:
                                widget.setParent(None)
            
            self.persons_checkboxes.clear()
            
            # Create checkboxes for each person/face
            if self.persons_container:
                layout = self.persons_container.layout()
                # Sort by display name
                sorted_items = sorted(person_identifiers.items(), key=lambda x: x[1])
                for identifier, display_name in sorted_items:
                    checkbox = QCheckBox(display_name)
                    checkbox.setStyleSheet("""
                        QCheckBox {
                            color: #e0e0e0;
                            font-size: 12px;
                            padding: 4px;
                        }
                        QCheckBox::indicator {
                            width: 16px;
                            height: 16px;
                        }
                        QCheckBox::indicator:unchecked {
                            border: 1px solid #404040;
                            background-color: #1e1e1e;
                        }
                        QCheckBox::indicator:checked {
                            border: 1px solid #4a9eff;
                            background-color: #4a9eff;
                        }
                    """)
                    checkbox.stateChanged.connect(
                        lambda state, ident=identifier: self._on_person_filter_changed(ident, state == Qt.CheckState.Checked.value)
                    )
                    layout.addWidget(checkbox)
                    self.persons_checkboxes[identifier] = checkbox
                    
        except Exception as e:
            import traceback
            print(f"Error loading persons: {e}")
            print(traceback.format_exc())
    
    def _load_scenes(self, nodes):
        """Load unique scenes from scene associations"""
        try:
            # Get image paths and node_ids for this session
            node_ids = [node.node_id for node in nodes]
            image_paths = [node.image_path for node in nodes if os.path.exists(node.image_path)]
            
            # Query SceneIndexItem directly by node_id or image_path
            scene_items = []
            try:
                # First try by node_id
                scene_items = list(SceneIndexItem.select().where(
                    (SceneIndexItem.node_id.in_(node_ids)) | (SceneIndexItem.image_path.in_(image_paths))
                ))
            except Exception as e:
                print(f"Error querying SceneIndexItem by node_id/image_path: {e}")
                # Fallback: try associations
                try:
                    scene_associations = list(NodeSceneAssociation.select().where(
                        NodeSceneAssociation.node_id.in_(nodes)
                    ))
                    for sa in scene_associations:
                        if sa.scene_id:
                            scene_items.append(sa.scene_id)
                except Exception as e2:
                    print(f"Error querying scene associations: {e2}")
            
            print(f"Found {len(scene_items)} scene items for {len(nodes)} nodes")
            
            scene_labels = set()
            for scene_item in scene_items:
                try:
                    scene_label = scene_item.scene_label
                    if scene_label:
                        scene_labels.add(scene_label)
                    else:
                        # Fallback: use scene_id if scene_label is None
                        scene_id = scene_item.scene_id
                        if scene_id:
                            scene_labels.add(f"Scene: {scene_id[:12]}..." if len(scene_id) > 12 else f"Scene: {scene_id}")
                except Exception as e:
                    print(f"Error processing scene item: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
            
            print(f"Found {len(scene_labels)} unique scenes")
            
            if self.scenes_container:
                layout = self.scenes_container.layout()
                if layout:
                    for i in reversed(range(layout.count())):
                        item = layout.itemAt(i)
                        if item:
                            widget = item.widget()
                            if widget:
                                widget.setParent(None)
            
            self.scenes_checkboxes.clear()
            
            if self.scenes_container:
                layout = self.scenes_container.layout()
                for scene_label in sorted(scene_labels):
                    checkbox = QCheckBox(scene_label)
                    checkbox.setStyleSheet("""
                        QCheckBox {
                            color: #e0e0e0;
                            font-size: 12px;
                            padding: 4px;
                        }
                        QCheckBox::indicator {
                            width: 16px;
                            height: 16px;
                        }
                        QCheckBox::indicator:unchecked {
                            border: 1px solid #404040;
                            background-color: #1e1e1e;
                        }
                        QCheckBox::indicator:checked {
                            border: 1px solid #4a9eff;
                            background-color: #4a9eff;
                        }
                    """)
                    checkbox.stateChanged.connect(
                        lambda state, sl=scene_label: self._on_scene_filter_changed(sl, state == Qt.CheckState.Checked.value)
                    )
                    layout.addWidget(checkbox)
                    self.scenes_checkboxes[scene_label] = checkbox
                    
        except Exception as e:
            import traceback
            print(f"Error loading scenes: {e}")
            print(traceback.format_exc())
    
    def _load_objects(self, nodes):
        """Load unique objects from object associations"""
        try:
            object_associations = list(NodeObjectAssociation.select().where(
                NodeObjectAssociation.node_id.in_(nodes)
            ))
            
            class_names = set()
            for oa in object_associations:
                try:
                    object_item = oa.object_id
                    if object_item and object_item.class_name:
                        class_names.add(object_item.class_name)
                except Exception:
                    continue
            
            if self.objects_container:
                layout = self.objects_container.layout()
                if layout:
                    for i in reversed(range(layout.count())):
                        item = layout.itemAt(i)
                        if item:
                            widget = item.widget()
                            if widget:
                                widget.setParent(None)
            
            self.objects_checkboxes.clear()
            
            if self.objects_container:
                layout = self.objects_container.layout()
                for class_name in sorted(class_names):
                    checkbox = QCheckBox(class_name)
                    checkbox.setStyleSheet("""
                        QCheckBox {
                            color: #e0e0e0;
                            font-size: 12px;
                            padding: 4px;
                        }
                        QCheckBox::indicator {
                            width: 16px;
                            height: 16px;
                        }
                        QCheckBox::indicator:unchecked {
                            border: 1px solid #404040;
                            background-color: #1e1e1e;
                        }
                        QCheckBox::indicator:checked {
                            border: 1px solid #4a9eff;
                            background-color: #4a9eff;
                        }
                    """)
                    checkbox.stateChanged.connect(
                        lambda state, cn=class_name: self._on_object_filter_changed(cn, state == Qt.CheckState.Checked.value)
                    )
                    layout.addWidget(checkbox)
                    self.objects_checkboxes[class_name] = checkbox
                    
        except Exception as e:
            print(f"Error loading objects: {e}")
    
    def _on_person_filter_changed(self, person_id: str, checked: bool):
        """Handle person filter checkbox change"""
        if checked:
            self.selected_persons.add(person_id)
        else:
            self.selected_persons.discard(person_id)
        # Re-run search against base results
        self._apply_filters_to_results()
    
    def _on_scene_filter_changed(self, scene_label: str, checked: bool):
        """Handle scene filter checkbox change"""
        if checked:
            self.selected_scenes.add(scene_label)
        else:
            self.selected_scenes.discard(scene_label)
        self._apply_filters_to_results()
    
    def _on_object_filter_changed(self, class_name: str, checked: bool):
        """Handle object filter checkbox change"""
        if checked:
            self.selected_objects.add(class_name)
        else:
            self.selected_objects.discard(class_name)
        self._apply_filters_to_results()
    
    def clear_search_filters(self):
        """Clear all search filters"""
        self.selected_persons.clear()
        self.selected_scenes.clear()
        self.selected_objects.clear()
        
        # Uncheck all checkboxes
        for checkbox in self.persons_checkboxes.values():
            checkbox.setChecked(False)
        for checkbox in self.scenes_checkboxes.values():
            checkbox.setChecked(False)
        for checkbox in self.objects_checkboxes.values():
            checkbox.setChecked(False)
        
        # Re-run using base results
        self._apply_filters_to_results()
    
    def _apply_filters_to_results(self):
        """Apply current filters to base search results"""
        if not self.current_session:
            return

        # Use base results as the source (all images or last search results)
        base_results = self.search_base_results if self.search_base_results else []
        if not base_results:
            self.search_results = []
            self.display_current_search_page()
            return

        nodes = list(KnowledgeGraphNode.select().where(
            KnowledgeGraphNode.session == self.current_session
        ))
        node_map = {node.image_path: node for node in nodes if os.path.exists(node.image_path)}
        
        # Filter results based on selected entities
        filtered_results = []
        for obj, similarity in base_results:
            img_path = obj.image_path
            if img_path not in node_map:
                continue
            
            node = node_map[img_path]
            matches = True
            
            # Check person filter (AND: must have ALL selected persons)
            if self.selected_persons:
                node_identifiers = set()
                try:
                    # First try: query FaceIndexItem directly (same as _load_persons)
                    face_items = []
                    try:
                        face_items = list(FaceIndexItem.select().where(
                            (FaceIndexItem.node_id == node.node_id) | (FaceIndexItem.image_path == img_path)
                        ))
                    except Exception:
                        pass
                    
                    # Second try: query via associations (fallback)
                    if not face_items:
                        try:
                            face_assocs = NodeFaceAssociation.select().where(
                                NodeFaceAssociation.node_id == node
                            )
                            for fa in face_assocs:
                                if fa.face_id:
                                    face_items.append(fa.face_id)
                        except Exception:
                            pass
                    
                    # Create identifiers same way as in _load_persons
                    for face_item in face_items:
                        try:
                            if face_item.person_id:
                                identifier = f"person:{face_item.person_id}"
                            else:
                                identifier = f"face:{face_item.face_id}"
                            node_identifiers.add(identifier)
                        except Exception:
                            continue
                    
                    # AND operation: node must have ALL selected persons
                    if not self.selected_persons.issubset(node_identifiers):
                        matches = False
                except Exception as e:
                    print(f"Error checking person filter: {e}")
                    matches = False
            
            # Check scene filter (AND: must have ALL selected scenes)
            if matches and self.selected_scenes:
                node_scene_labels = set()
                try:
                    # First try: query SceneIndexItem directly (same as _load_scenes)
                    scene_items = []
                    try:
                        scene_items = list(SceneIndexItem.select().where(
                            (SceneIndexItem.node_id == node.node_id) | (SceneIndexItem.image_path == img_path)
                        ))
                    except Exception:
                        pass
                    
                    # Second try: query via associations (fallback)
                    if not scene_items:
                        try:
                            scene_assocs = NodeSceneAssociation.select().where(
                                NodeSceneAssociation.node_id == node
                            )
                            for sa in scene_assocs:
                                if sa.scene_id:
                                    scene_items.append(sa.scene_id)
                        except Exception:
                            pass
                    
                    # Extract scene labels
                    for scene_item in scene_items:
                        try:
                            if scene_item.scene_label:
                                node_scene_labels.add(scene_item.scene_label)
                        except Exception:
                            continue
                    
                    # AND operation: node must have ALL selected scenes
                    if not self.selected_scenes.issubset(node_scene_labels):
                        matches = False
                except Exception as e:
                    print(f"Error checking scene filter: {e}")
                    matches = False
            
            # Check object filter (AND: must have ALL selected objects)
            if matches and self.selected_objects:
                node_class_names = set()
                try:
                    # First try: query ObjectIndexItem directly
                    object_items = []
                    try:
                        object_items = list(ObjectIndexItem.select().where(
                            (ObjectIndexItem.node_id == node.node_id) | (ObjectIndexItem.image_path == img_path)
                        ))
                    except Exception:
                        pass
                    
                    # Second try: query via associations (fallback)
                    if not object_items:
                        try:
                            object_assocs = NodeObjectAssociation.select().where(
                                NodeObjectAssociation.node_id == node
                            )
                            for oa in object_assocs:
                                if oa.object_id:
                                    object_items.append(oa.object_id)
                        except Exception:
                            pass
                    
                    # Extract class names
                    for object_item in object_items:
                        try:
                            if object_item.class_name:
                                node_class_names.add(object_item.class_name)
                        except Exception:
                            continue
                    
                    # AND operation: node must have ALL selected objects
                    if not self.selected_objects.issubset(node_class_names):
                        matches = False
                except Exception as e:
                    print(f"Error checking object filter: {e}")
                    matches = False
            
            if matches:
                filtered_results.append((obj, similarity))
        
        # Update results and redisplay
        self.search_results = filtered_results
        self.search_current_page = 1
        self.display_current_search_page()
        
        # Update status
        filter_count = len(self.selected_persons) + len(self.selected_scenes) + len(self.selected_objects)
        if filter_count > 0:
            self.search_status_label.setText(
                f"Showing {len(filtered_results)} result(s) with {filter_count} filter(s) applied."
            )
    
    def _build_base_results_from_all_nodes(self):
        """Build base results list using all images in the session."""
        base = []
        for node in self.all_nodes:
            # Use a simple object with expected attributes
            obj = SimpleNamespace(
                image_path=node.image_path,
                class_name=None,
                confidence=None
            )
            base.append((obj, None))  # similarity None
        return base

    def run_text_search(self):
        """Execute a text search using CLIP embeddings (object store) with filters."""
        query = self.search_input.text().strip() if hasattr(self, 'search_input') else ""
        self.clear_search_results()

        # If no query, show all images (with filters if applied)
        if not query:
            self.search_base_results = self._build_base_results_from_all_nodes()
            self._apply_filters_to_results()
            if hasattr(self, 'search_status_label'):
                filter_count = len(self.selected_persons) + len(self.selected_scenes) + len(self.selected_objects)
                if filter_count > 0:
                    self.search_status_label.setText(
                        f"Showing {len(self.search_results)} image(s) with {filter_count} filter(s) applied."
                    )
                else:
                    self.search_status_label.setText(f"Showing all {len(self.search_results)} image(s) in this session.")
            return

        if hasattr(self, 'search_status_label'):
            self.search_status_label.setText("Searching...")
        QApplication.processEvents()

        try:
            _, _, object_store = get_stores()
            results = object_store.search_by_text(query, top_k=50)  # Get more results for filtering

            if not results:
                if hasattr(self, 'search_status_label'):
                    self.search_status_label.setText("No results found.")
                self.search_base_results = []
                self.search_results = []
                self.display_current_search_page()
                return

            # Sort results based on selection
            sort_mode = self.search_sort_combo.currentText() if hasattr(self, 'search_sort_combo') else "Sort by similarity"
            if sort_mode == "Sort by confidence":
                results = sorted(results, key=lambda r: (r[0].confidence or 0.0), reverse=True)
            else:
                results = sorted(results, key=lambda r: (r[1] if r[1] is not None else 0.0), reverse=True)

            # Keep only unique images and store for pagination
            seen_images = set()
            deduped = []
            for obj, similarity in results:
                img_path = obj.image_path
                if not img_path or not os.path.exists(img_path) or img_path in seen_images:
                    continue
                seen_images.add(img_path)
                deduped.append((obj, similarity))

            # Set base results to deduped list
            self.search_base_results = deduped

            # Apply filters if any are selected
            if self.selected_persons or self.selected_scenes or self.selected_objects:
                self._apply_filters_to_results()
            else:
                self.search_results = list(self.search_base_results)
                self.search_current_page = 1
                self.display_current_search_page()

            if hasattr(self, 'search_status_label'):
                filter_count = len(self.selected_persons) + len(self.selected_scenes) + len(self.selected_objects)
                mode_txt = "confidence" if sort_mode == "Sort by confidence" else "similarity"
                if filter_count > 0:
                    self.search_status_label.setText(
                        f"Showing {len(self.search_results)} result(s) for '{query}' sorted by {mode_txt} with {filter_count} filter(s) applied."
                    )
                else:
                    self.search_status_label.setText(f"Showing {len(self.search_results)} result(s) for '{query}' sorted by {mode_txt}.")

        except Exception as e:
            import traceback
            print(f"Search failed: {e}")
            traceback.print_exc()
            if hasattr(self, 'search_status_label'):
                self.search_status_label.setText(f"Search failed: {e}")

    def display_current_search_page(self):
        """Display search results for current page."""
        self.clear_search_results()

        if not self.search_results:
            if hasattr(self, 'search_status_label'):
                self.search_status_label.setText("No results.")
            if hasattr(self, 'search_page_info_label'):
                self.search_page_info_label.setText("Page 1 of 1 (0 results)")
            self.search_prev_button.setEnabled(False)
            self.search_next_button.setEnabled(False)
            return

        total_pages = (len(self.search_results) + self.search_items_per_page - 1) // self.search_items_per_page
        start_idx = (self.search_current_page - 1) * self.search_items_per_page
        end_idx = min(start_idx + self.search_items_per_page, len(self.search_results))
        page_results = self.search_results[start_idx:end_idx]

        row = col = 0
        max_cols = 3
        for obj, similarity in page_results:
            img_path = obj.image_path
            thumb = ImageThumbnail(img_path)
            thumb.clicked.connect(lambda path=img_path: self.view_image_detail.emit(path, self.current_session_id))
            tip_lines = [
                f"{obj.class_name or 'Object'}",
                f"Similarity: {similarity:.3f}" if similarity is not None else None,
                f"Confidence: {obj.confidence:.3f}" if obj.confidence is not None else None
            ]
            thumb.setToolTip("\\n".join([t for t in tip_lines if t]))

            self.search_grid_layout.addWidget(thumb, row, col)
            col += 1
            if col >= max_cols:
                col = 0
                row += 1

        self.update_search_pagination_controls()

    def update_search_pagination_controls(self):
        """Update search pagination controls."""
        total_pages = (len(self.search_results) + self.search_items_per_page - 1) // self.search_items_per_page
        if total_pages == 0:
            total_pages = 1
        if hasattr(self, 'search_page_info_label'):
            self.search_page_info_label.setText(
                f"Page {self.search_current_page} of {total_pages} ({len(self.search_results)} results)"
            )
        self.search_prev_button.setEnabled(self.search_current_page > 1)
        self.search_next_button.setEnabled(self.search_current_page < total_pages)

    def go_to_previous_search_page(self):
        if self.search_current_page > 1:
            self.search_current_page -= 1
            self.display_current_search_page()

    def go_to_next_search_page(self):
        total_pages = (len(self.search_results) + self.search_items_per_page - 1) // self.search_items_per_page
        if self.search_current_page < max(total_pages, 1):
            self.search_current_page += 1
            self.display_current_search_page()

    def on_search_items_per_page_changed(self, value: str):
        try:
            self.search_items_per_page = int(value)
            self.search_current_page = 1
            self.display_current_search_page()
        except ValueError:
            pass
