from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QProgressBar, QLineEdit, QFileDialog, 
    QPushButton, QLabel, QMessageBox, QGridLayout, QSlider
)
from PyQt6.QtCore import Qt
from PyQt6.QtCore import QThread, Qt, pyqtSignal, QTimer
from core.state.shared_state import SharedState
from core.knowledge_graph.utils import index_images, get_image_paths, build_network
from data.models.index_session import IndexSession
import os
from core.knowledge_graph.network import KnowledgeGraph
from gui.theme import get_dark_stylesheet, get_button_primary_style, get_button_danger_style


class IndexProgress(QThread):
    batches_processed = pyqtSignal(int, int)
    images_processed = pyqtSignal(int, int)  # New: current, total images
    stats_updated = pyqtSignal(int, int, int)  # New: faces, scenes, objects detected
    finished = pyqtSignal(bool)
    error = pyqtSignal(str)

    def __init__(self, folder_path: str, index_session: IndexSession, 
                 min_confidence: float = 0.7, similarity_threshold: float = 0.5,
                 scene_min_confidence: float = 0.7, scene_top_k: int = 5):
        super().__init__()
        self.folder_path = folder_path
        self.index_session = index_session
        self.min_confidence = min_confidence
        self.similarity_threshold = similarity_threshold
        self.scene_min_confidence = scene_min_confidence
        self.scene_top_k = scene_top_k
        self.batch_size = 10
        self.is_running = False 
   
    def stop(self):
        self.is_running = False
    
    def run(self):
        try:
            self.is_running = True
            # DON'T emit finished(False) here!
            
            from core.faiss_stores.stores import get_stores
            face_store, scene_store, object_store = get_stores()
            
            image_paths = get_image_paths(self.folder_path)
            print(f"Found {len(image_paths)} images")
            
            if len(image_paths) == 0:
                # Update session status to failed
                try:
                    self.index_session.status = "failed"
                    self.index_session.save()
                except Exception as e:
                    print(f"Error updating session status: {e}")
                self.error.emit("No images found in folder")
                self.finished.emit(False)
                return
            
            # Ensure batch_size is valid
            if not hasattr(self, 'batch_size') or self.batch_size <= 0:
                self.batch_size = 10
            
            total_batches = (len(image_paths) + self.batch_size - 1) // self.batch_size
            print(f"Processing {total_batches} batches...")
            
            face_knowledge_graph = KnowledgeGraph()
            scene_knowledge_graph = KnowledgeGraph()
            object_knowledge_graph = KnowledgeGraph()

            total_faces = 0
            total_scenes = 0
            total_objects = 0
            
            for i in range(0, len(image_paths), self.batch_size):
                if not self.is_running:
                    print("Indexing cancelled by user")
                    # Update session status to failed (unless already set to cancelled)
                    try:
                        # Reload session to check current status
                        current_status = self.index_session.status
                        if current_status != "cancelled":
                            self.index_session.status = "failed"
                            self.index_session.save()
                    except Exception as e:
                        print(f"Error updating session status: {e}")
                    self.finished.emit(False)
                    return
                    
                batch_image_paths = image_paths[i:i+self.batch_size]
                batch_num = i // self.batch_size + 1
                current_image = i + len(batch_image_paths)
                
                print(f"Processing batch {batch_num}/{total_batches} ({len(batch_image_paths)} images)")
                
                index_images(
                    batch_image_paths,
                    face_store,
                    scene_store,
                    object_store,
                    self.index_session,
                    face_knowledge_graph,
                    scene_knowledge_graph,
                    object_knowledge_graph,
                    min_confidence=self.min_confidence,
                    similarity_threshold=self.similarity_threshold,
                    scene_min_confidence=self.scene_min_confidence,
                    scene_top_k=self.scene_top_k
                )
                
                # Count detections after indexing
                try:
                    total_faces = len(face_store.faces) if hasattr(face_store, 'faces') and face_store.faces else 0
                except:
                    total_faces = 0
                
                try:
                    total_scenes = len(scene_store.scenes) if hasattr(scene_store, 'scenes') and scene_store.scenes else 0
                except:
                    total_scenes = 0
                
                try:
                    total_objects = len(object_store.objects) if hasattr(object_store, 'objects') and object_store.objects else 0
                except:
                    total_objects = 0
                
                # Update session progress
                self.index_session.indexed_images = current_image
                self.index_session.save()
                
                # Emit signals
                self.batches_processed.emit(batch_num, total_batches)
                self.images_processed.emit(current_image, len(image_paths))
                self.stats_updated.emit(total_faces, total_scenes, total_objects)
            
            
            build_network(
                face_knowledge_graph,
                face_store,
                "face",
                self.similarity_threshold
            )
            build_network(
                scene_knowledge_graph,
                scene_store,
                "scene",
                self.similarity_threshold
            )
            build_network(
                object_knowledge_graph,
                object_store,
                "object",
                self.similarity_threshold
            )
            
            # Save knowledge graphs to files
            try:
                session_id = self.index_session.session_id
                knowledge_graphs_dir = os.path.join(".indexes", "knowledge_graphs", session_id)
                os.makedirs(knowledge_graphs_dir, exist_ok=True)
                
                # Save face graph
                face_graph_path = os.path.join(knowledge_graphs_dir, "face_graph.pkl")
                face_knowledge_graph.save_pickle(face_graph_path)
                print(f"✓ Face knowledge graph saved to: {face_graph_path}")
                
                # Save scene graph
                scene_graph_path = os.path.join(knowledge_graphs_dir, "scene_graph.pkl")
                scene_knowledge_graph.save_pickle(scene_graph_path)
                print(f"✓ Scene knowledge graph saved to: {scene_graph_path}")
                
                # Save object graph
                object_graph_path = os.path.join(knowledge_graphs_dir, "object_graph.pkl")
                object_knowledge_graph.save_pickle(object_graph_path)
                print(f"✓ Object knowledge graph saved to: {object_graph_path}")
                
                # Optionally save GraphML for visualization/debugging
                # face_graphml_path = os.path.join(knowledge_graphs_dir, "face_graph.graphml")
                # face_knowledge_graph.save_graphml(face_graphml_path)
                # scene_graphml_path = os.path.join(knowledge_graphs_dir, "scene_graph.graphml")
                # scene_knowledge_graph.save_graphml(scene_graphml_path)
                
            except Exception as e:
                print(f"Warning: Failed to save knowledge graphs: {e}")
                import traceback
                traceback.print_exc()
            
            # Update session status to completed
            try:
                self.index_session.status = "completed"
                self.index_session.indexed_images = self.index_session.num_images
                self.index_session.save()
                print("✓ Session status updated to completed")
            except Exception as e:
                print(f"Error updating session status to completed: {e}")
                import traceback
                traceback.print_exc()
            
            print("✓ Indexing completed successfully!")
            self.finished.emit(True)  # Only emit True on SUCCESS
            
        except Exception as e:
            import traceback
            error_msg = f"Error: {str(e)}\n{traceback.format_exc()}"
            print("=" * 60)
            print("INDEXING ERROR:")
            print(error_msg)
            print("=" * 60)
            
            # Update session status to failed
            try:
                self.index_session.status = "failed"
                self.index_session.save()
                print("✓ Session status updated to failed")
            except Exception as e2:
                print(f"Error updating session status to failed: {e2}")
            
            self.error.emit(error_msg)
            self.finished.emit(False)  # Emit False on ERROR
        
        finally:
            self.is_running = False
            import gc
            gc.collect()
            # Ensure thread is marked as finished
            self.quit()

   
class IndexProgressWindow(QWidget):
    # Signal to navigate to gallery after indexing completes
    navigate_to_gallery = pyqtSignal(str)  # Emits session_id
    
    def __init__(self, shared_state: SharedState):
        super().__init__()
        self.shared_state = shared_state
        self.init_ui()
        self.state = {}
        self.current_session = None  # Track current session
        self.index_progress = None  # Initialize thread reference

    
    def init_ui(self):
        self.setWindowTitle("Index Progress")
        self.setMinimumWidth(700)
        self.setMinimumHeight(500)

        # Apply dark theme
        self.setStyleSheet(get_dark_stylesheet())

        main_layout = QVBoxLayout()
        main_layout.setSpacing(20)
        main_layout.setContentsMargins(24, 24, 24, 24)
        
        # Title
        title = QLabel("New Index Session")
        title.setStyleSheet("font-size: 24px; font-weight: 600; color: #e0e0e0; margin-bottom: 8px;")
        main_layout.addWidget(title)

        # Configuration Section
        config_group = QGroupBox("Configuration")
        config_group.setStyleSheet("""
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
        config_layout = QVBoxLayout()
        config_layout.setSpacing(12)
        
        # Session name input
        session_name_layout = QHBoxLayout()
        session_name_layout.setSpacing(12)
        session_name_label = QLabel("Session Name:")
        session_name_label.setStyleSheet("min-width: 120px;")
        self.session_name_input = QLineEdit()
        self.session_name_input.setPlaceholderText("Enter session name (optional)")
        self.session_name_input.setText("Index Session")
        session_name_layout.addWidget(session_name_label)
        session_name_layout.addWidget(self.session_name_input)
        config_layout.addLayout(session_name_layout)
        
        # Folder selection
        folder_layout = QHBoxLayout()
        folder_layout.setSpacing(12)
        folder_label = QLabel("Folder Path:")
        folder_label.setStyleSheet("min-width: 120px;")
        self.folder_path_input = QLineEdit()
        self.folder_path_input.setReadOnly(True)
        self.folder_path_input.setPlaceholderText("No folder selected")
        self.browse_folder_button = QPushButton("Browse...")
        self.browse_folder_button.clicked.connect(self.browse_folder)
        folder_layout.addWidget(folder_label)
        folder_layout.addWidget(self.folder_path_input)
        folder_layout.addWidget(self.browse_folder_button)
        config_layout.addLayout(folder_layout)
        
        config_group.setLayout(config_layout)
        main_layout.addWidget(config_group)

        # Indexing Parameters Section
        params_group = QGroupBox("Indexing Parameters")
        params_group.setStyleSheet(config_group.styleSheet())
        params_layout = QGridLayout()
        params_layout.setSpacing(12)
        
        # Min Confidence for Face Detection
        min_confidence_label = QLabel("Face Detection Min Confidence:")
        min_confidence_label.setStyleSheet("min-width: 200px;")
        self.min_confidence_slider = QSlider(Qt.Orientation.Horizontal)
        self.min_confidence_slider.setRange(0, 100)  # 0.00 to 1.00 (divide by 100)
        self.min_confidence_slider.setValue(70)  # 0.70
        self.min_confidence_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.min_confidence_slider.setTickInterval(10)
        self.min_confidence_slider.setStyleSheet("""
            QSlider::groove:horizontal {
                border: 1px solid #404040;
                height: 8px;
                background: #2d2d2d;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #4a9eff;
                border: 1px solid #2d5aa0;
                width: 18px;
                margin: -2px 0;
                border-radius: 9px;
            }
            QSlider::handle:horizontal:hover {
                background: #6bb3ff;
            }
            QSlider::sub-page:horizontal {
                background: #4a9eff;
                border-radius: 4px;
            }
        """)
        self.min_confidence_value_label = QLabel("0.70")
        self.min_confidence_value_label.setStyleSheet("min-width: 50px; color: #e0e0e0; font-weight: 600;")
        self.min_confidence_slider.valueChanged.connect(
            lambda v: self.min_confidence_value_label.setText(f"{v/100:.2f}")
        )
        min_confidence_help = QLabel("Minimum confidence score for face detection (0.0 - 1.0)")
        min_confidence_help.setStyleSheet("color: #a0a0a0; font-size: 12px;")
        min_confidence_slider_layout = QHBoxLayout()
        min_confidence_slider_layout.addWidget(self.min_confidence_slider)
        min_confidence_slider_layout.addWidget(self.min_confidence_value_label)
        params_layout.addWidget(min_confidence_label, 0, 0)
        params_layout.addLayout(min_confidence_slider_layout, 0, 1)
        params_layout.addWidget(min_confidence_help, 0, 2)
        
        # Similarity Threshold for Graph Building
        similarity_label = QLabel("Graph Similarity Threshold:")
        similarity_label.setStyleSheet("min-width: 200px;")
        self.similarity_threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.similarity_threshold_slider.setRange(0, 100)  # 0.00 to 1.00
        self.similarity_threshold_slider.setValue(50)  # 0.50
        self.similarity_threshold_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.similarity_threshold_slider.setTickInterval(10)
        self.similarity_threshold_slider.setStyleSheet(self.min_confidence_slider.styleSheet())
        self.similarity_threshold_value_label = QLabel("0.50")
        self.similarity_threshold_value_label.setStyleSheet("min-width: 50px; color: #e0e0e0; font-weight: 600;")
        self.similarity_threshold_slider.valueChanged.connect(
            lambda v: self.similarity_threshold_value_label.setText(f"{v/100:.2f}")
        )
        similarity_help = QLabel("Minimum similarity score to create graph edges (0.0 - 1.0)")
        similarity_help.setStyleSheet("color: #a0a0a0; font-size: 12px;")
        similarity_slider_layout = QHBoxLayout()
        similarity_slider_layout.addWidget(self.similarity_threshold_slider)
        similarity_slider_layout.addWidget(self.similarity_threshold_value_label)
        params_layout.addWidget(similarity_label, 1, 0)
        params_layout.addLayout(similarity_slider_layout, 1, 1)
        params_layout.addWidget(similarity_help, 1, 2)
        
        # Scene Min Confidence
        scene_min_confidence_label = QLabel("Scene Detection Min Confidence:")
        scene_min_confidence_label.setStyleSheet("min-width: 200px;")
        self.scene_min_confidence_slider = QSlider(Qt.Orientation.Horizontal)
        self.scene_min_confidence_slider.setRange(0, 100)  # 0.00 to 1.00
        self.scene_min_confidence_slider.setValue(70)  # 0.70
        self.scene_min_confidence_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.scene_min_confidence_slider.setTickInterval(10)
        self.scene_min_confidence_slider.setStyleSheet(self.min_confidence_slider.styleSheet())
        self.scene_min_confidence_value_label = QLabel("0.70")
        self.scene_min_confidence_value_label.setStyleSheet("min-width: 50px; color: #e0e0e0; font-weight: 600;")
        self.scene_min_confidence_slider.valueChanged.connect(
            lambda v: self.scene_min_confidence_value_label.setText(f"{v/100:.2f}")
        )
        scene_min_confidence_help = QLabel("Minimum confidence score for scene detection (0.0 - 1.0)")
        scene_min_confidence_help.setStyleSheet("color: #a0a0a0; font-size: 12px;")
        scene_min_confidence_slider_layout = QHBoxLayout()
        scene_min_confidence_slider_layout.addWidget(self.scene_min_confidence_slider)
        scene_min_confidence_slider_layout.addWidget(self.scene_min_confidence_value_label)
        params_layout.addWidget(scene_min_confidence_label, 2, 0)
        params_layout.addLayout(scene_min_confidence_slider_layout, 2, 1)
        params_layout.addWidget(scene_min_confidence_help, 2, 2)
        
        # Scene Top K
        scene_top_k_label = QLabel("Scene Top K:")
        scene_top_k_label.setStyleSheet("min-width: 200px;")
        self.scene_top_k_slider = QSlider(Qt.Orientation.Horizontal)
        self.scene_top_k_slider.setRange(1, 20)
        self.scene_top_k_slider.setValue(5)
        self.scene_top_k_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.scene_top_k_slider.setTickInterval(5)
        self.scene_top_k_slider.setStyleSheet(self.min_confidence_slider.styleSheet())
        self.scene_top_k_value_label = QLabel("5")
        self.scene_top_k_value_label.setStyleSheet("min-width: 50px; color: #e0e0e0; font-weight: 600;")
        self.scene_top_k_slider.valueChanged.connect(
            lambda v: self.scene_top_k_value_label.setText(str(v))
        )
        scene_top_k_help = QLabel("Number of top scene predictions to keep (1 - 20)")
        scene_top_k_help.setStyleSheet("color: #a0a0a0; font-size: 12px;")
        scene_top_k_slider_layout = QHBoxLayout()
        scene_top_k_slider_layout.addWidget(self.scene_top_k_slider)
        scene_top_k_slider_layout.addWidget(self.scene_top_k_value_label)
        params_layout.addWidget(scene_top_k_label, 3, 0)
        params_layout.addLayout(scene_top_k_slider_layout, 3, 1)
        params_layout.addWidget(scene_top_k_help, 3, 2)
        
        params_group.setLayout(params_layout)
        main_layout.addWidget(params_group)

        # Progress Section
        progress_group = QGroupBox("Progress")
        progress_group.setStyleSheet(config_group.styleSheet())
        progress_layout = QVBoxLayout()
        progress_layout.setSpacing(12)
        
        # Main progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setFormat("%p%")
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                height: 28px;
                font-size: 14px;
                font-weight: 600;
            }
        """)
        progress_layout.addWidget(self.progress_bar)
        
        # Progress details
        self.progress_label = QLabel("Ready to start")
        self.progress_label.setStyleSheet("color: #a0a0a0; font-size: 14px;")
        progress_layout.addWidget(self.progress_label)
        
        progress_group.setLayout(progress_layout)
        main_layout.addWidget(progress_group)

        # Statistics Section
        stats_group = QGroupBox("Statistics")
        stats_group.setStyleSheet(config_group.styleSheet())
        stats_layout = QGridLayout()
        stats_layout.setSpacing(16)
        
        # Stats labels
        self.faces_label = QLabel("Faces: 0")
        self.scenes_label = QLabel("Scenes: 0")
        self.objects_label = QLabel("Objects: 0")
        self.images_label = QLabel("Images: 0/0")
        
        for label in [self.faces_label, self.scenes_label, self.objects_label, self.images_label]:
            label.setStyleSheet("font-size: 14px; color: #e0e0e0;")
        
        stats_layout.addWidget(QLabel("Detected:"), 0, 0)
        stats_layout.addWidget(self.faces_label, 0, 1)
        stats_layout.addWidget(self.scenes_label, 0, 2)
        stats_layout.addWidget(self.objects_label, 0, 3)
        stats_layout.addWidget(QLabel("Progress:"), 1, 0)
        stats_layout.addWidget(self.images_label, 1, 1, 1, 3)
        
        stats_group.setLayout(stats_layout)
        main_layout.addWidget(stats_group)

        # Action buttons
        button_layout = QHBoxLayout()
        button_layout.setSpacing(12)
        
        self.start_index_button = QPushButton("Start Indexing")
        self.start_index_button.setStyleSheet(get_button_primary_style())
        self.start_index_button.clicked.connect(self.start_indexing)
        
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setStyleSheet(get_button_danger_style())
        self.cancel_button.clicked.connect(self.cancel_indexing)
        self.cancel_button.setEnabled(False)
        
        button_layout.addStretch()
        button_layout.addWidget(self.start_index_button)
        button_layout.addWidget(self.cancel_button)
        
        main_layout.addLayout(button_layout)
        main_layout.addStretch()
        
        self.setLayout(main_layout)

    
    def browse_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Folder to Index",
            os.path.expanduser("~"),
            QFileDialog.Option.ShowDirsOnly
        )
        if folder:
            self.state["folder_path"] = folder
            self.folder_path_input.setText(folder)

    
    def start_indexing(self):
        if "folder_path" not in self.state:
            QMessageBox.warning(self, "Error", "Please select a folder to index")
            return
        folder_path = self.state["folder_path"]

        if not os.path.exists(folder_path):
            QMessageBox.warning(self, "Error", "Folder does not exist")
            return

        # Get session name
        session_name = self.session_name_input.text().strip()
        if not session_name:
            session_name = "Index Session"

        # Count images first
        self.progress_label.setText("Scanning folder for images...")
        image_paths = get_image_paths(folder_path)
        num_images = len(image_paths)
        
        if num_images == 0:
            QMessageBox.warning(self, "Error", "No images found in the selected folder")
            return
        
        # Create session with initial values
        index_session = IndexSession(
            session_name=session_name,
            folder_path=folder_path,
            status="in_progress",
            num_images=num_images,
            indexed_images=0
        )
        index_session.save()
        
        # Store session for later navigation
        self.current_session = index_session

        # Get indexing parameters
        min_confidence = self.min_confidence_slider.value() / 100.0
        similarity_threshold = self.similarity_threshold_slider.value() / 100.0
        scene_min_confidence = self.scene_min_confidence_slider.value() / 100.0
        scene_top_k = self.scene_top_k_slider.value()
        
        # Update UI state
        self.start_index_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.browse_folder_button.setEnabled(False)
        self.session_name_input.setEnabled(False)
        self.min_confidence_slider.setEnabled(False)
        self.similarity_threshold_slider.setEnabled(False)
        self.scene_min_confidence_slider.setEnabled(False)
        self.scene_top_k_slider.setEnabled(False)
        self.progress_bar.setValue(0)
        self.progress_label.setText(
            f"Starting indexing of {num_images} images... "
            f"(face_conf: {min_confidence:.2f}, scene_conf: {scene_min_confidence:.2f}, "
            f"scene_top_k: {scene_top_k}, similarity: {similarity_threshold:.2f})"
        )
        
        # Reset stats
        self.faces_label.setText("Faces: 0")
        self.scenes_label.setText("Scenes: 0")
        self.objects_label.setText("Objects: 0")
        self.images_label.setText(f"Images: 0/{num_images}")

        self.index_progress = IndexProgress(
            folder_path, 
            index_session,
            min_confidence=min_confidence,
            similarity_threshold=similarity_threshold,
            scene_min_confidence=scene_min_confidence,
            scene_top_k=scene_top_k
        )
        
        # Connect ALL signals
        self.index_progress.finished.connect(self.on_indexing_finished)
        self.index_progress.error.connect(self.on_indexing_error)
        self.index_progress.batches_processed.connect(self.on_batches_processed)
        self.index_progress.images_processed.connect(self.on_images_processed)
        self.index_progress.stats_updated.connect(self.on_stats_updated)
        
        self.index_progress.start()
    
    def cancel_indexing(self):
        """Cancel the current indexing operation"""
        if self.index_progress and self.index_progress.isRunning():
            reply = QMessageBox.question(
                self, 
                "Cancel Indexing", 
                "Are you sure you want to cancel the indexing operation?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.index_progress.stop()
                if self.current_session:
                    self.current_session.status = "cancelled"
                    self.current_session.save()
                self.progress_label.setText("Indexing cancelled by user")
                self.reset_ui_state()


    def on_indexing_finished(self, finished: bool):
        """Handle indexing completion - called from worker thread"""
        try:
            # Store session_id before cleanup
            session_id = None
            if self.current_session:
                session_id = self.current_session.session_id
            
            # Clean up thread properly
            if hasattr(self, 'index_progress') and self.index_progress:
                # Wait for thread to fully finish (with timeout)
                if self.index_progress.isRunning():
                    self.index_progress.wait(5000)  # Wait up to 5 seconds
                # Disconnect signals before deleting
                try:
                    self.index_progress.finished.disconnect()
                    self.index_progress.error.disconnect()
                    self.index_progress.batches_processed.disconnect()
                    self.index_progress.images_processed.disconnect()
                    self.index_progress.stats_updated.disconnect()
                except:
                    pass
                # Delete thread to free resources
                self.index_progress.deleteLater()
                self.index_progress = None
            
            if finished:
                # Status is already updated to "completed" in the thread
                # Just refresh the session from database to get latest status
                if self.current_session:
                    try:
                        # Reload session to get updated status from thread
                        updated_session = IndexSession.get(IndexSession.session_id == self.current_session.session_id)
                        self.current_session = updated_session
                        # Update session_id in case it changed
                        session_id = self.current_session.session_id
                    except Exception as e:
                        print(f"Error refreshing session: {e}")
                
                self.progress_label.setText("Indexing completed successfully!")
                self.progress_bar.setValue(100)
                
                # Show message box and then navigate
                QMessageBox.information(self, "Success", "Indexing finished successfully")
                
                # Navigate to index list after message box is closed
                # Use the most up-to-date session_id
                final_session_id = session_id
                if self.current_session:
                    final_session_id = self.current_session.session_id
                
                if final_session_id:
                    # Use QTimer to ensure navigation happens after message box closes
                    # Capture session_id in closure properly
                    def navigate():
                        self.navigate_to_gallery.emit(final_session_id)
                    QTimer.singleShot(100, navigate)
                    print(f"Navigating to index list for session: {final_session_id}")
                else:
                    print("Warning: No session_id available for navigation")
            else:
                # Status is already updated to "failed" in the thread (unless cancelled)
                # Just refresh the session from database to get latest status
                if self.current_session and self.current_session.status != "cancelled":
                    try:
                        # Reload session to get updated status from thread
                        updated_session = IndexSession.get(IndexSession.session_id == self.current_session.session_id)
                        self.current_session = updated_session
                    except Exception as e:
                        print(f"Error refreshing session: {e}")
                
                if self.current_session and self.current_session.status != "cancelled":
                    QMessageBox.warning(self, "Error", "Indexing failed")
            
            self.reset_ui_state()
            
        except Exception as e:
            import traceback
            print(f"Error in on_indexing_finished: {e}")
            print(traceback.format_exc())
            # Still try to reset UI state
            try:
                self.reset_ui_state()
            except:
                pass
    
    def on_indexing_error(self, error: str):
        """Handle indexing errors"""
        try:
            self.progress_label.setText(f"Error: {error[:100]}")
            QMessageBox.warning(self, "Error", error)
            self.reset_ui_state()
        except Exception as e:
            print(f"Error in on_indexing_error: {e}")
            try:
                self.reset_ui_state()
            except:
                pass

    def on_batches_processed(self, batches_processed: int, total_batches: int):
        # Update progress bar
        progress_percentage = int((batches_processed / total_batches) * 100)
        self.progress_bar.setValue(progress_percentage)
        self.progress_bar.setFormat(f"Batch {batches_processed}/{total_batches} ({progress_percentage}%)")
        self.progress_label.setText(f"Processing batch {batches_processed} of {total_batches}...")
    
    def on_images_processed(self, current: int, total: int):
        """Update image progress"""
        self.images_label.setText(f"Images: {current}/{total}")
        if total > 0:
            image_progress = int((current / total) * 100)
            # Don't update progress bar here, let batches_processed handle it
    
    def on_stats_updated(self, faces: int, scenes: int, objects: int):
        """Update detection statistics"""
        self.faces_label.setText(f"Faces: {faces}")
        self.scenes_label.setText(f"Scenes: {scenes}")
        self.objects_label.setText(f"Objects: {objects}")
    
    def reset_ui_state(self):
        """Reset UI to initial state"""
        self.start_index_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.browse_folder_button.setEnabled(True)
        self.session_name_input.setEnabled(True)
        self.min_confidence_slider.setEnabled(True)
        self.similarity_threshold_slider.setEnabled(True)
        self.scene_min_confidence_slider.setEnabled(True)
        self.scene_top_k_slider.setEnabled(True)