from PyQt6.QtWidgets import QWidget, QHBoxLayout, QLabel, QPushButton
from PyQt6.QtCore import Qt, pyqtSignal


class BreadcrumbItem:
    """Represents a single breadcrumb item"""
    def __init__(self, label: str, action=None, data=None):
        self.label = label
        self.action = action  # Callback function or signal
        self.data = data  # Optional data to pass to action


class BreadcrumbHeader(QWidget):
    """Common header component with breadcrumbs for navigation"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.breadcrumbs = []
        self.init_ui()
    
    def init_ui(self):
        layout = QHBoxLayout(self)
        layout.setSpacing(8)
        layout.setContentsMargins(16, 12, 16, 12)
        
        self.setStyleSheet("""
            BreadcrumbHeader {
                background-color: #252525;
                border-bottom: 1px solid #404040;
            }
        """)
        
        # Home button
        self.home_btn = QPushButton("🏠 Home")
        self.home_btn.setStyleSheet("""
            QPushButton {
                background-color: #2d2d2d;
                color: #e0e0e0;
                border: 1px solid #404040;
                border-radius: 4px;
                padding: 6px 12px;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: #3d3d3d;
                border-color: #4a9eff;
            }
        """)
        self.home_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        
        # Breadcrumb container
        self.breadcrumb_layout = QHBoxLayout()
        self.breadcrumb_layout.setSpacing(4)
        self.breadcrumb_layout.setContentsMargins(0, 0, 0, 0)
        
        layout.addWidget(self.home_btn)
        layout.addLayout(self.breadcrumb_layout)
        layout.addStretch()
    
    def set_breadcrumbs(self, breadcrumbs: list):
        """Set breadcrumb items. Each item should be a BreadcrumbItem or (label, action, data) tuple"""
        # Clear existing breadcrumbs
        while self.breadcrumb_layout.count():
            item = self.breadcrumb_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        
        self.breadcrumbs = []
        
        # Add breadcrumb items
        for i, crumb in enumerate(breadcrumbs):
            if isinstance(crumb, BreadcrumbItem):
                item = crumb
            elif isinstance(crumb, tuple) and len(crumb) >= 2:
                item = BreadcrumbItem(crumb[0], crumb[1], crumb[2] if len(crumb) > 2 else None)
            else:
                continue
            
            self.breadcrumbs.append(item)
            
            # Create label or button for breadcrumb
            if item.action and i < len(breadcrumbs) - 1:  # Not the last item
                btn = QPushButton(item.label)
                btn.setStyleSheet("""
                    QPushButton {
                        background-color: transparent;
                        color: #4a9eff;
                        border: none;
                        padding: 4px 8px;
                        font-size: 13px;
                        text-align: left;
                    }
                    QPushButton:hover {
                        color: #6bb3ff;
                        text-decoration: underline;
                    }
                """)
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                
                # Connect action
                if callable(item.action):
                    # If action is a lambda or function, connect it directly
                    btn.clicked.connect(item.action)
                elif hasattr(item.action, 'emit'):
                    # If action is a signal, emit it
                    if item.data is not None:
                        btn.clicked.connect(lambda checked, d=item.data: item.action.emit(d))
                    else:
                        btn.clicked.connect(item.action.emit)
                
                self.breadcrumb_layout.addWidget(btn)
            else:
                # Last item or no action - just a label
                label = QLabel(item.label)
                label.setStyleSheet("""
                    QLabel {
                        color: #e0e0e0;
                        font-size: 13px;
                        padding: 4px 8px;
                    }
                """)
                self.breadcrumb_layout.addWidget(label)
            
            # Add separator (except for last item)
            if i < len(breadcrumbs) - 1:
                separator = QLabel("›")
                separator.setStyleSheet("color: #666666; font-size: 13px; padding: 0 4px;")
                self.breadcrumb_layout.addWidget(separator)
    
    def set_home_action(self, action):
        """Set action for home button"""
        if callable(action):
            self.home_btn.clicked.connect(action)
        elif hasattr(action, 'emit'):
            self.home_btn.clicked.connect(action.emit)
