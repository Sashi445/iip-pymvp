import os
import sys
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, 
    QHBoxLayout, QPushButton, QLabel, QSlider, QFileDialog, QGroupBox
)
from PyQt6.QtCore import Qt


class ImageIndexerGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.selected_folder = None
        self.init_ui()
    
    def init_ui(self):
        self.setWindowTitle("Image Indexer Configuration")
        self.setMinimumWidth(600)
        self.setMinimumHeight(500)
        
        # Create central widget and main layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        
        # Folder selection section
        folder_group = QGroupBox("Folder Selection")
        folder_layout = QVBoxLayout()
        
        # Button to select folder
        self.select_folder_btn = QPushButton("Choose Folder to Index")
        self.select_folder_btn.clicked.connect(self.select_folder)
        folder_layout.addWidget(self.select_folder_btn)
        
        # Label to display selected folder path
        self.folder_path_label = QLabel("No folder selected")
        self.folder_path_label.setWordWrap(True)
        self.folder_path_label.setStyleSheet("padding: 10px; background-color: #f0f0f0; border-radius: 5px;")
        folder_layout.addWidget(self.folder_path_label)
        
        folder_group.setLayout(folder_layout)
        main_layout.addWidget(folder_group)
        
        # Threshold sliders section
        threshold_group = QGroupBox("Index Thresholds (0.0 - 1.0)")
        threshold_layout = QVBoxLayout()
        
        # Store slider references
        self.sliders = {}
        
        # Create sliders for each indexer
        indexer_types = ["Face Indexer", "Metadata Indexer", "Object Indexer", "Scene Indexer"]
        
        for indexer in indexer_types:
            slider_layout = self.create_slider_row(indexer)
            threshold_layout.addLayout(slider_layout)
        
        threshold_group.setLayout(threshold_layout)
        main_layout.addWidget(threshold_group)
        
        # Print values button
        self.print_btn = QPushButton("Print Configuration")
        self.print_btn.clicked.connect(self.print_values)
        self.print_btn.setStyleSheet("padding: 10px; background-color: #4CAF50; color: white; font-weight: bold;")
        main_layout.addWidget(self.print_btn)
        
        # Add stretch to push everything to top
        main_layout.addStretch()
    
    def create_slider_row(self, indexer_name):
        """Create a slider row with label and value display"""
        layout = QHBoxLayout()
        
        # Indexer name label
        name_label = QLabel(f"{indexer_name}:")
        name_label.setMinimumWidth(150)
        layout.addWidget(name_label)
        
        # Slider
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setMinimum(0)
        slider.setMaximum(100)  # We'll divide by 100 to get 0.0-1.0
        slider.setValue(50)  # Default value 0.5
        slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        slider.setTickInterval(10)
        layout.addWidget(slider)
        
        # Value label
        value_label = QLabel("0.50")
        value_label.setMinimumWidth(50)
        value_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        layout.addWidget(value_label)
        
        # Connect slider to update value label
        slider.valueChanged.connect(lambda value, lbl=value_label: lbl.setText(f"{value/100:.2f}"))
        
        # Store slider reference
        self.sliders[indexer_name] = slider
        
        return layout
    
    def select_folder(self):
        """Open folder selection dialog and display the selected path"""
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Folder to Index",
            os.path.expanduser("~"),  # Start from home directory
            QFileDialog.Option.ShowDirsOnly
        )
        
        if folder:
            self.selected_folder = folder
            # Get absolute path using os module
            abs_path = os.path.abspath(folder)
            self.folder_path_label.setText(f"Selected: {abs_path}")
            print(f"\n{'='*60}")
            print(f"Selected Folder Path: {abs_path}")
            print(f"{'='*60}\n")
    
    def print_values(self):
        """Print all configuration values to console"""
        print("\n" + "="*60)
        print("IMAGE INDEXER CONFIGURATION")
        print("="*60)
        
        # Print folder path
        if self.selected_folder:
            abs_path = os.path.abspath(self.selected_folder)
            print(f"\nFolder Path: {abs_path}")
            print(f"Folder exists: {os.path.exists(abs_path)}")
            print(f"Is directory: {os.path.isdir(abs_path)}")
        else:
            print("\nFolder Path: Not selected")
        
        # Print threshold values
        print("\nThreshold Values:")
        print("-" * 60)
        for indexer_name, slider in self.sliders.items():
            value = slider.value() / 100.0
            print(f"{indexer_name:20s}: {value:.2f}")
        
        print("="*60 + "\n")