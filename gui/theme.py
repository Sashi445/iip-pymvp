"""
Dark theme styling for the application.
Provides consistent minimal dark mode styling across all windows.
"""

DARK_THEME = {
    'background': '#1e1e1e',
    'surface': '#2d2d2d',
    'surface_light': '#3d3d3d',
    'text': '#e0e0e0',
    'text_secondary': '#a0a0a0',
    'accent': '#4a9eff',
    'accent_hover': '#5baaff',
    'border': '#404040',
    'success': '#4caf50',
    'warning': '#ff9800',
    'error': '#f44336',
    'selected': '#3d5afe',
    'hover': '#3d3d3d',
}

def get_dark_stylesheet() -> str:
    """Get the main dark theme stylesheet for the application."""
    return f"""
        QWidget {{
            background-color: {DARK_THEME['background']};
            color: {DARK_THEME['text']};
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }}
        
        QLabel {{
            color: {DARK_THEME['text']};
        }}
        
        QPushButton {{
            background-color: {DARK_THEME['surface']};
            color: {DARK_THEME['text']};
            border: 1px solid {DARK_THEME['border']};
            border-radius: 4px;
            padding: 8px 16px;
            font-size: 14px;
        }}
        
        QPushButton:hover {{
            background-color: {DARK_THEME['hover']};
            border-color: {DARK_THEME['accent']};
        }}
        
        QPushButton:pressed {{
            background-color: {DARK_THEME['surface_light']};
        }}
        
        QPushButton:disabled {{
            background-color: {DARK_THEME['surface']};
            color: {DARK_THEME['text_secondary']};
            border-color: {DARK_THEME['border']};
        }}
        
        QLineEdit {{
            background-color: {DARK_THEME['surface']};
            color: {DARK_THEME['text']};
            border: 1px solid {DARK_THEME['border']};
            border-radius: 4px;
            padding: 8px;
            font-size: 14px;
        }}
        
        QLineEdit:focus {{
            border-color: {DARK_THEME['accent']};
        }}
        
        QLineEdit:read-only {{
            background-color: {DARK_THEME['background']};
            color: {DARK_THEME['text_secondary']};
        }}
        
        QDoubleSpinBox, QSpinBox {{
            background-color: {DARK_THEME['surface']};
            color: {DARK_THEME['text']};
            border: 1px solid {DARK_THEME['border']};
            border-radius: 4px;
            padding: 6px;
            font-size: 14px;
        }}
        
        QDoubleSpinBox:focus, QSpinBox:focus {{
            border-color: {DARK_THEME['accent']};
        }}
        
        QDoubleSpinBox::up-button, QSpinBox::up-button {{
            background-color: {DARK_THEME['surface_light']};
            border-left: 1px solid {DARK_THEME['border']};
            border-top-right-radius: 4px;
            width: 20px;
        }}
        
        QDoubleSpinBox::up-button:hover, QSpinBox::up-button:hover {{
            background-color: {DARK_THEME['hover']};
        }}
        
        QDoubleSpinBox::down-button, QSpinBox::down-button {{
            background-color: {DARK_THEME['surface_light']};
            border-left: 1px solid {DARK_THEME['border']};
            border-bottom-right-radius: 4px;
            width: 20px;
        }}
        
        QDoubleSpinBox::down-button:hover, QSpinBox::down-button:hover {{
            background-color: {DARK_THEME['hover']};
        }}
        
        QProgressBar {{
            background-color: {DARK_THEME['surface']};
            border: 1px solid {DARK_THEME['border']};
            border-radius: 4px;
            text-align: center;
            color: {DARK_THEME['text']};
            height: 24px;
        }}
        
        QProgressBar::chunk {{
            background-color: {DARK_THEME['accent']};
            border-radius: 3px;
        }}
        
        QTableWidget {{
            background-color: {DARK_THEME['background']};
            color: {DARK_THEME['text']};
            border: 1px solid {DARK_THEME['border']};
            gridline-color: {DARK_THEME['border']};
            selection-background-color: {DARK_THEME['selected']};
            selection-color: {DARK_THEME['text']};
        }}
        
        QTableWidget::item {{
            padding: 8px;
            border: none;
        }}
        
        QTableWidget::item:selected {{
            background-color: {DARK_THEME['selected']};
        }}
        
        QTableWidget::item:hover {{
            background-color: {DARK_THEME['hover']};
        }}
        
        QHeaderView::section {{
            background-color: {DARK_THEME['surface']};
            color: {DARK_THEME['text']};
            padding: 8px;
            border: none;
            border-bottom: 1px solid {DARK_THEME['border']};
            font-weight: bold;
        }}
        
        QScrollBar:vertical {{
            background-color: {DARK_THEME['surface']};
            width: 12px;
            border: none;
        }}
        
        QScrollBar::handle:vertical {{
            background-color: {DARK_THEME['surface_light']};
            border-radius: 6px;
            min-height: 20px;
        }}
        
        QScrollBar::handle:vertical:hover {{
            background-color: {DARK_THEME['accent']};
        }}
        
        QScrollBar:horizontal {{
            background-color: {DARK_THEME['surface']};
            height: 12px;
            border: none;
        }}
        
        QScrollBar::handle:horizontal {{
            background-color: {DARK_THEME['surface_light']};
            border-radius: 6px;
            min-width: 20px;
        }}
        
        QScrollBar::handle:horizontal:hover {{
            background-color: {DARK_THEME['accent']};
        }}
    """

def get_button_primary_style() -> str:
    """Get stylesheet for primary action buttons."""
    return f"""
        QPushButton {{
            background-color: {DARK_THEME['accent']};
            color: white;
            border: none;
            border-radius: 4px;
            padding: 10px 20px;
            font-size: 14px;
            font-weight: bold;
        }}
        
        QPushButton:hover {{
            background-color: {DARK_THEME['accent_hover']};
        }}
        
        QPushButton:pressed {{
            background-color: {DARK_THEME['accent']};
        }}
        
        QPushButton:disabled {{
            background-color: {DARK_THEME['surface']};
            color: {DARK_THEME['text_secondary']};
        }}
    """

def get_button_success_style() -> str:
    """Get stylesheet for success action buttons."""
    return f"""
        QPushButton {{
            background-color: {DARK_THEME['success']};
            color: white;
            border: none;
            border-radius: 4px;
            padding: 10px 20px;
            font-size: 14px;
            font-weight: bold;
        }}
        
        QPushButton:hover {{
            background-color: #45a049;
        }}
    """

def get_button_danger_style() -> str:
    """Get stylesheet for danger/delete action buttons."""
    return f"""
        QPushButton {{
            background-color: {DARK_THEME['error']};
            color: white;
            border: none;
            border-radius: 4px;
            padding: 10px 20px;
            font-size: 14px;
            font-weight: bold;
        }}
        
        QPushButton:hover {{
            background-color: #d32f2f;
        }}
    """

def get_status_color(status: str) -> str:
    """Get color for status text based on status value."""
    status_lower = status.lower()
    if 'completed' in status_lower or 'success' in status_lower:
        return DARK_THEME['success']
    elif 'failed' in status_lower or 'error' in status_lower:
        return DARK_THEME['error']
    elif 'progress' in status_lower or 'in_progress' in status_lower:
        return DARK_THEME['accent']
    elif 'pending' in status_lower or 'not started' in status_lower:
        return DARK_THEME['warning']
    else:
        return DARK_THEME['text_secondary']

