from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
    QPushButton, QTableWidget, QTableWidgetItem, QHeaderView
)
from PyQt6.QtCore import Qt, pyqtSignal, QTimer
from PyQt6.QtGui import QColor
from core.state.shared_state import SharedState
from data.models.index_session import IndexSession
from datetime import datetime
from gui.theme import get_dark_stylesheet, get_button_primary_style, get_status_color


class IndexListWindow(QWidget):
    # Signals for navigation
    start_new_index = pyqtSignal()  # Navigate to IndexProgressWindow
    view_session_gallery = pyqtSignal(str)  # Navigate to Gallery with session_id
    
    def __init__(self, shared_state: SharedState):
        super().__init__()
        self.shared_state = shared_state 
        self.sessions = []
        self.init_ui()
    
    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(16)
        layout.setContentsMargins(24, 24, 24, 24)
        
        # Apply dark theme
        self.setStyleSheet(get_dark_stylesheet())
        
        # Header
        header_layout = QHBoxLayout()
        header_layout.setSpacing(16)
        
        title = QLabel("Index Sessions")
        title.setStyleSheet("font-size: 28px; font-weight: 600; color: #e0e0e0;")
        
        new_index_btn = QPushButton("+ Start New Index")
        new_index_btn.setStyleSheet(get_button_primary_style())
        new_index_btn.clicked.connect(self.start_new_index.emit)
        
        header_layout.addWidget(title)
        header_layout.addStretch()
        header_layout.addWidget(new_index_btn)
        
        # Info label
        self.info_label = QLabel("Loading sessions...")
        self.info_label.setStyleSheet("color: #a0a0a0; font-size: 14px; margin: 8px 0;")
        
        # Table
        self.table = QTableWidget()
        self.table.setColumnCount(7)  # Added Progress column
        self.table.setHorizontalHeaderLabels([
            "Session Name", "Folder", "Status", "Progress", "Images", "Created", "Updated"
        ])
        
        # Table configuration
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setShowGrid(False)
        
        # Double click to view
        self.table.cellDoubleClicked.connect(self.on_session_double_click)
        
        layout.addLayout(header_layout)
        layout.addWidget(self.info_label)
        layout.addWidget(self.table)
        
        # Auto-refresh timer for in-progress sessions
        self.refresh_timer = QTimer()
        self.refresh_timer.timeout.connect(self.refresh_in_progress_sessions)
        self.refresh_timer.start(2000)  # Refresh every 2 seconds
    
    def load_sessions(self):
        """Load all index sessions from database"""
        try:
            self.sessions = list(IndexSession.select().order_by(
                IndexSession.created_at.desc()
            ))
            
            self.table.setRowCount(len(self.sessions))
            
            for row, session in enumerate(self.sessions):
                # Session name
                name_item = QTableWidgetItem(session.session_name or "Unnamed")
                self.table.setItem(row, 0, name_item)
                
                # Folder path (truncate if too long)
                folder_path = session.folder_path
                if len(folder_path) > 50:
                    folder_path = "..." + folder_path[-47:]
                folder_item = QTableWidgetItem(folder_path)
                folder_item.setToolTip(session.folder_path)  # Full path on hover
                self.table.setItem(row, 1, folder_item)
                
                # Status with color - normalize status display
                status = session.status.lower() if session.status else "unknown"
                if "progress" in status or "in_progress" in status or "index_progress" in status:
                    status_display = "In Progress"
                    is_in_progress = True
                elif "completed" in status:
                    status_display = "Completed"
                    is_in_progress = False
                elif "failed" in status:
                    status_display = "Failed"
                    is_in_progress = False
                elif "cancelled" in status:
                    status_display = "Cancelled"
                    is_in_progress = False
                else:
                    status_display = session.status.title() if session.status else "Unknown"
                    is_in_progress = False
                
                status_item = QTableWidgetItem(status_display)
                status_color = get_status_color(status)
                status_item.setForeground(QColor(status_color))
                self.table.setItem(row, 2, status_item)
                
                # Progress (for in_progress sessions)
                if is_in_progress and session.num_images > 0:
                    progress = session.progress_percentage
                    progress_text = f"{progress}%"
                else:
                    progress_text = "-"
                progress_item = QTableWidgetItem(progress_text)
                self.table.setItem(row, 3, progress_item)
                
                # Number of images
                images_text = f"{session.indexed_images or 0}/{session.num_images or 0}"
                images_item = QTableWidgetItem(images_text)
                self.table.setItem(row, 4, images_item)
                
                # Created date
                created_str = self._format_date(session.created_at)
                self.table.setItem(row, 5, QTableWidgetItem(created_str))
                
                # Updated date
                updated_str = self._format_date(session.updated_at)
                self.table.setItem(row, 6, QTableWidgetItem(updated_str))
            
            # Update info
            if len(self.sessions) == 0:
                self.info_label.setText("No index sessions yet. Click 'Start New Index' to begin!")
            else:
                in_progress_count = sum(1 for s in self.sessions if s.status == "in_progress")
                if in_progress_count > 0:
                    self.info_label.setText(
                        f"Found {len(self.sessions)} session(s). "
                        f"{in_progress_count} in progress. Double-click to view gallery."
                    )
                else:
                    self.info_label.setText(
                        f"Found {len(self.sessions)} session(s). Double-click to view gallery."
                    )
        
        except Exception as e:
            self.info_label.setText(f"Error loading sessions: {str(e)}")
            self.info_label.setStyleSheet("color: #f44336; font-size: 14px; margin: 8px 0;")
    
    def refresh_in_progress_sessions(self):
        """Refresh only in-progress sessions to update progress"""
        try:
            # Only refresh if we have in-progress sessions
            has_in_progress = any(s.status == "in_progress" for s in self.sessions)
            if not has_in_progress:
                return
            
            # Reload in-progress sessions from database
            for row, session in enumerate(self.sessions):
                if session.status == "in_progress":
                    # Reload session from database
                    try:
                        updated_session = IndexSession.get(IndexSession.session_id == session.session_id)
                        # Update progress column
                        if updated_session.num_images > 0:
                            progress = updated_session.progress_percentage
                            progress_text = f"{progress}%"
                        else:
                            progress_text = "-"
                        if self.table.item(row, 3):
                            self.table.item(row, 3).setText(progress_text)
                        
                        # Update images count
                        images_text = f"{updated_session.indexed_images or 0}/{updated_session.num_images or 0}"
                        if self.table.item(row, 4):
                            self.table.item(row, 4).setText(images_text)
                        
                        # Update status if changed
                        if updated_session.status != session.status:
                            status_item = self.table.item(row, 2)
                            if status_item:
                                status_item.setText(updated_session.status.title())
                                status_color = get_status_color(updated_session.status)
                                status_item.setForeground(QColor(status_color))
                            session.status = updated_session.status
                    except IndexSession.DoesNotExist:
                        pass
        except Exception as e:
            # Silently fail on refresh errors
            pass
    
    def on_session_double_click(self, row, col):
        """Handle double-click on a session row"""
        if 0 <= row < len(self.sessions):
            session = self.sessions[row]
            self.view_session_gallery.emit(session.session_id)
    
    def _format_date(self, date_obj):
        """Format datetime for display"""
        if date_obj:
            try:
                if isinstance(date_obj, str):
                    date_obj = datetime.fromisoformat(date_obj)
                return date_obj.strftime("%Y-%m-%d %H:%M")
            except:
                return str(date_obj)
        return "N/A"
    
    def showEvent(self, event):
        """Reload sessions when window is shown"""
        super().showEvent(event)
        self.load_sessions()
