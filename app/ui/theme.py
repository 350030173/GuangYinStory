"""界面主题：暖米色 + 陶土色，贴合“光阴的故事”。"""

STYLE = """
QWidget#root, QWidget#leftpanel { background: #f7f3ee; }
QMainWindow { background: #f7f3ee; }
QLabel { color: #3c332c; }
QLabel#title { font-size: 24px; font-weight: 700; color: #8a4b2a; }
QLabel#subtitle { color: #8a7f75; font-size: 10px; }
QLabel#h1 { font-size: 16px; font-weight: 600; color: #2f3a42; }
QLabel#muted { color: #8a7f75; font-size: 10px; }
QLabel#preview {
    background: #f2ece5;
    border: 1px dashed #d9cfc3;
    border-radius: 10px;
    color: #a89c90;
}
QFrame#card {
    background: #ffffff;
    border: 1px solid #e8dfd5;
    border-radius: 12px;
}
QGroupBox {
    background: #ffffff;
    border: 1px solid #e8dfd5;
    border-radius: 12px;
    margin-top: 11px;
    padding: 12px 10px 8px 10px;
    font-weight: 600;
    color: #5a4636;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    background: #f7f3ee;
}
QLineEdit, QComboBox, QDoubleSpinBox {
    background: #ffffff;
    border: 1px solid #d9cfc3;
    border-radius: 7px;
    padding: 4px 7px;
    min-height: 20px;
    selection-background-color: #e8c9b1;
}
QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #b5653a;
}
QComboBox::drop-down { border: none; width: 22px; }
QComboBox QAbstractItemView {
    background: #ffffff;
    border: 1px solid #d9cfc3;
    selection-background-color: #f6e6d8;
    selection-color: #2f3a42;
    outline: none;
}
QPushButton {
    background: #ffffff;
    border: 1px solid #d9cfc3;
    border-radius: 8px;
    padding: 5px 10px;
    color: #3c332c;
}
QPushButton:hover { background: #f3ece4; }
QPushButton:pressed { background: #ece2d7; }
QPushButton:disabled { color: #b0a89f; background: #f1ece6; border-color: #e6ded4; }
QPushButton#primary {
    background: #a85b33;
    color: #ffffff;
    border: 1px solid #a85b33;
    font-weight: 600;
}
QPushButton#primary:hover { background: #8f4c2a; border-color: #8f4c2a; }
QPushButton#primary:disabled {
    background: #d9c7b8; border-color: #d9c7b8; color: #fdf8f3;
}
QPushButton#accent {
    background: #2f6f5e;
    color: #ffffff;
    border: 1px solid #2f6f5e;
    font-weight: 600;
}
QPushButton#accent:hover { background: #275c4e; border-color: #275c4e; }
QPushButton#accent:disabled {
    background: #b9cdc5; border-color: #b9cdc5; color: #f4faf7;
}
QPushButton#ghost { padding: 4px 10px; font-size: 9pt; }
QListWidget {
    background: #ffffff;
    border: 1px solid #e8dfd5;
    border-radius: 12px;
    padding: 4px;
    outline: none;
}
QListWidget::item {
    border-bottom: 1px solid #f3ece4;
    padding: 3px;
    color: #3c332c;
}
QListWidget::item:selected { background: #f6e6d8; color: #2f3a42; }
QListWidget::item:hover { background: #fbf7f2; }
QCheckBox, QRadioButton { spacing: 9px; color: #4a3f35; }
QRadioButton::indicator {
    width: 18px;
    height: 18px;
    border: 2px solid #c3b6a6;
    border-radius: 10px;
    background: #ffffff;
}
QRadioButton::indicator:hover { border-color: #a85b33; }
QRadioButton::indicator:checked {
    border: 2px solid #a85b33;
    background: #a85b33;
}
QRadioButton::indicator:disabled {
    border-color: #e0d8cf;
    background: #f5f2ee;
}
QCheckBox::indicator {
    width: 18px;
    height: 18px;
    border: 2px solid #c3b6a6;
    border-radius: 4px;
    background: #ffffff;
}
QCheckBox::indicator:hover { border-color: #a85b33; }
QCheckBox::indicator:checked {
    border: 2px solid #a85b33;
    background: #a85b33;
}
QCheckBox::indicator:disabled {
    border-color: #e0d8cf;
    background: #f5f2ee;
}
QListWidget::indicator {
    width: 16px;
    height: 16px;
    border: 2px solid #c3b6a6;
    border-radius: 4px;
    background: #ffffff;
}
QListWidget::indicator:checked {
    border: 2px solid #a85b33;
    background: #a85b33;
}
QRadioButton:checked, QCheckBox:checked { color: #8a4b2a; font-weight: 600; }
QProgressBar {
    border: none;
    border-radius: 7px;
    background: #eee6dd;
    height: 22px;
    text-align: center;
    color: #241c15;
    font-size: 11pt;
    font-weight: 600;
}
QProgressBar::chunk { background: #cf9870; border-radius: 7px; }
QSplitter::handle { background: transparent; width: 10px; }
QScrollArea { border: none; background: transparent; }
QMenuBar { background: #f7f3ee; }
QMenuBar::item { padding: 4px 10px; background: transparent; }
QMenuBar::item:selected { background: #ece2d7; }
QMenu { background: #ffffff; border: 1px solid #d9cfc3; }
QMenu::item:selected { background: #f6e6d8; }
QToolTip { background: #2f3a42; color: #ffffff; border: none; padding: 4px; }
"""
