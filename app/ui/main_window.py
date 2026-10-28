from __future__ import annotations

import datetime
import json
import os
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSize, QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QIcon, QImageReader, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .. import config
from ..core import dates
from ..core.cache import AnalysisCache
from ..core.clustering import cluster_faces
from ..core.engine import list_images
from ..core.selection import (
    PERIOD_LABELS,
    PERIOD_SHORT,
    build_sequence,
    match_cluster,
    match_reference,
)
from ..core.types import ClusterInfo, Photo, SequenceItem
from .workers import AnalysisWorker, RefWorker, RenderWorker


class ReplacePhotoDialog(QDialog):
    """从同一个人的其他照片里挑一张，替换序列中的当前位置。"""

    def __init__(self, parent, current: SequenceItem, candidates: list[SequenceItem], thumb_func):
        super().__init__(parent)
        self.setWindowTitle("换一张照片")
        self.resize(780, 580)
        self.selected: SequenceItem | None = None

        layout = QVBoxLayout(self)
        info = QLabel(
            f"当前：{current.date_label} · {Path(current.photo.path).name}\n"
            f"同一个人还有 {len(candidates)} 张可选。选择后只替换当前位置，"
            "序列顺序不变；视频会使用新照片。"
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        self.list = QListWidget()
        self.list.setIconSize(QSize(96, 96))
        self.list.setUniformItemSizes(True)
        self.list.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        for it in candidates:
            pix = thumb_func(it.photo.path, 96)
            icon = QIcon(pix) if not pix.isNull() else QIcon()
            li = QListWidgetItem(
                icon,
                f"{it.date_label}   ·   清晰度 {it.quality:.2f}   ·   "
                f"{Path(it.photo.path).name}",
            )
            li.setData(Qt.ItemDataRole.UserRole, it)
            li.setSizeHint(QSize(0, 108))
            li.setToolTip(it.photo.path)
            self.list.addItem(li)
        self.list.itemDoubleClicked.connect(lambda _item: self.accept())
        self.list.itemSelectionChanged.connect(self._update_button)
        layout.addWidget(self.list, 1)

        row = QHBoxLayout()
        row.addStretch(1)
        self.btn_replace = QPushButton("替换")
        self.btn_replace.setObjectName("primary")
        self.btn_replace.setEnabled(False)
        self.btn_replace.clicked.connect(self.accept)
        btn_cancel = QPushButton("取消")
        btn_cancel.clicked.connect(self.reject)
        row.addWidget(self.btn_replace)
        row.addWidget(btn_cancel)
        layout.addLayout(row)

        if candidates:
            self.list.setCurrentRow(0)

    def _update_button(self) -> None:
        self.btn_replace.setEnabled(self.list.currentItem() is not None)

    def accept(self) -> None:
        item = self.list.currentItem()
        if item is None:
            return
        self.selected = item.data(Qt.ItemDataRole.UserRole)
        super().accept()


def _as_bool(value, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).lower() in ("1", "true", "yes", "on")


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(config.APP_TITLE)
        self.resize(1280, 970)
        self.setMinimumSize(1080, 780)

        self.settings = QSettings(
            str(config.SETTINGS_PATH), QSettings.Format.IniFormat
        )
        self.folder = ""
        self.ref_paths: list[str] = []
        self.ref_embeddings: list = []
        self.photos: list[Photo] = []
        self.clusters: list[ClusterInfo] = []
        self._cached_photos: list[Photo] = []
        self._new_paths: list[str] = []
        self._cache_folder = ""
        self._cache_checked = False
        self._force_full = False
        self._busy = False
        self._output_user_set = False
        self._output_seq = 0
        self._last_removed = 0
        self._thumb_cache: dict[tuple[str, int], QPixmap] = {}
        self._preview_full: QPixmap | None = None
        self._thumb_placeholder = QPixmap(84, 84)
        self._thumb_placeholder.fill(QColor("#f2ece5"))
        self._thumb_queue: list[QListWidgetItem] = []

        self.analyze_worker: AnalysisWorker | None = None
        self.ref_worker: RefWorker | None = None
        self.render_worker: RenderWorker | None = None

        self._cluster_timer = QTimer(self)
        self._cluster_timer.setSingleShot(True)
        self._cluster_timer.setInterval(350)
        self._cluster_timer.timeout.connect(self._recluster)
        self._thumb_timer = QTimer(self)
        self._thumb_timer.setInterval(12)
        self._thumb_timer.timeout.connect(self._load_thumb_batch)

        self._build_ui()
        self._build_menu()
        self._restore_settings()
        self._update_controls()

        # 下次打开时自动检查上次的文件夹有没有新照片。
        if self.folder and "--smoke-test" not in sys.argv:
            QTimer.singleShot(600, self._startup_cache_check)

        if not config.ffmpeg_path():
            self.ffmpeg_label.setText("⚠ 未找到 ffmpeg，暂时无法生成视频")
            self.ffmpeg_label.setStyleSheet("color:#b04030;")
        else:
            self.ffmpeg_label.setText("✓ ffmpeg 已就绪")
            self.ffmpeg_label.setStyleSheet("color:#2f6f5e;")

    # ------------------------------------------------------------------ UI

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(16)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_scroll.setFixedWidth(398)
        left_scroll.viewport().setStyleSheet("background: transparent;")
        left = QWidget()
        left.setObjectName("leftpanel")
        left_scroll.setWidget(left)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(2, 2, 8, 2)
        left_layout.setSpacing(8)

        title = QLabel("光阴的故事")
        title.setObjectName("title")
        subtitle = QLabel("把一个人从小到大的照片，串成一段会呼吸的视频。")
        subtitle.setObjectName("subtitle")
        subtitle.setWordWrap(True)
        left_layout.addWidget(title)
        left_layout.addWidget(subtitle)

        # 1 文件夹
        g1 = QGroupBox("1 · 照片文件夹")
        v1 = QVBoxLayout(g1)
        row = QHBoxLayout()
        self.folder_edit = QLineEdit()
        self.folder_edit.setReadOnly(True)
        self.folder_edit.setPlaceholderText("选择包含照片的文件夹…")
        self.btn_folder = QPushButton("选择…")
        self.btn_folder.clicked.connect(self._choose_folder)
        row.addWidget(self.folder_edit, 1)
        row.addWidget(self.btn_folder)
        v1.addLayout(row)
        hint = QLabel("递归扫描 jpg / png / webp / bmp / tiff")
        hint.setObjectName("muted")
        v1.addWidget(hint)
        left_layout.addWidget(g1)

        # 2 找人
        g2 = QGroupBox("2 · 找同一个人")
        v2 = QVBoxLayout(g2)
        self.mode_ref = QRadioButton("参考照片匹配")
        self.mode_ref.setChecked(True)
        self.mode_cluster = QRadioButton("自动聚类后选人")
        mode_group = QButtonGroup(self)
        mode_group.addButton(self.mode_ref)
        mode_group.addButton(self.mode_cluster)
        self.mode_ref.toggled.connect(self._on_mode_changed)
        self.mode_cluster.toggled.connect(self._on_mode_changed)
        v2.addWidget(self.mode_ref)

        ref_box = QWidget()
        ref_layout = QVBoxLayout(ref_box)
        ref_layout.setContentsMargins(22, 0, 0, 4)
        ref_layout.setSpacing(4)
        ref_row = QHBoxLayout()
        self.btn_refs = QPushButton("选择参考照片…")
        self.btn_refs.clicked.connect(self._choose_refs)
        self.ref_label = QLabel("尚未选择")
        self.ref_label.setObjectName("muted")
        self.ref_label.setWordWrap(True)
        ref_row.addWidget(self.btn_refs)
        ref_row.addWidget(self.ref_label, 1)
        ref_layout.addLayout(ref_row)
        ref_hint = QLabel("建议 2~5 张，覆盖小时候和成年后的正脸")
        ref_hint.setObjectName("muted")
        ref_hint.setWordWrap(True)
        ref_layout.addWidget(ref_hint)
        v2.addWidget(ref_box)

        v2.addWidget(self.mode_cluster)
        cluster_box = QWidget()
        cluster_layout = QVBoxLayout(cluster_box)
        cluster_layout.setContentsMargins(22, 0, 0, 4)
        self.cluster_combo = QComboBox()
        self.cluster_combo.setMinimumHeight(30)
        self.cluster_combo.addItem("分析后选择人物", None)
        self.cluster_combo.currentIndexChanged.connect(self._on_cluster_changed)
        cluster_layout.addWidget(self.cluster_combo)
        v2.addWidget(cluster_box)

        thr = QHBoxLayout()
        thr.setContentsMargins(22, 4, 0, 0)
        thr.setSpacing(6)
        self.match_spin = QDoubleSpinBox()
        self.match_spin.setRange(0.20, 0.60)
        self.match_spin.setSingleStep(0.01)
        self.match_spin.setDecimals(2)
        self.match_spin.setValue(config.DEFAULT_MATCH_THRESHOLD)
        self.match_spin.setFixedWidth(76)
        self.match_spin.setToolTip("参考照片匹配阈值：越低越宽松")
        self.match_spin.valueChanged.connect(self._on_match_threshold)
        self.cluster_spin = QDoubleSpinBox()
        self.cluster_spin.setRange(0.20, 0.60)
        self.cluster_spin.setSingleStep(0.01)
        self.cluster_spin.setDecimals(2)
        self.cluster_spin.setValue(config.DEFAULT_CLUSTER_THRESHOLD)
        self.cluster_spin.setFixedWidth(76)
        self.cluster_spin.setToolTip("聚类阈值：越低越容易合并成同一个人")
        self.cluster_spin.valueChanged.connect(
            lambda: self._cluster_timer.start()
        )
        lab_match = QLabel("匹配阈值")
        lab_match.setObjectName("muted")
        lab_cluster = QLabel("聚类阈值")
        lab_cluster.setObjectName("muted")
        thr.addWidget(lab_match)
        thr.addWidget(self.match_spin)
        thr.addSpacing(6)
        thr.addWidget(lab_cluster)
        thr.addWidget(self.cluster_spin)
        thr.addStretch(1)
        v2.addLayout(thr)
        left_layout.addWidget(g2)

        # 3 排序与视频
        g3 = QGroupBox("3 · 排序与视频")
        v3 = QVBoxLayout(g3)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        self.sort_combo = QComboBox()
        for key, label in dates.METHODS:
            self.sort_combo.addItem(label, key)
        self.sort_combo.currentIndexChanged.connect(self._on_sort_changed)
        self.effect_combo = QComboBox()
        self.effect_combo.addItem("人脸形变（face-movie 风格）", "morph")
        self.effect_combo.addItem("平均脸结尾（average）", "average")
        self.effect_combo.setToolTip(
            "只保留 face-movie 的两种：人脸形变 / 平均脸结尾。"
        )
        self.effect_combo.currentIndexChanged.connect(self._on_effect_changed)
        self.frame_combo = QComboBox()
        self.frame_combo.addItem(
            "整张照片（face-movie 风格，叠加式）", "whole_overlay"
        )
        self.frame_combo.addItem("整张照片（逐张）", "whole")
        self.frame_combo.addItem("人脸特写（512×512）", "face")
        self.frame_combo.setToolTip(
            "整张照片（叠加式）：新照片叠在上一次的对齐图上，背景/身体逐步累积，"
            "和 face-movie 的 demo 一样。\n"
            "整张照片（逐张）：每张独立显示，背景直接溶解。\n"
            "人脸特写：只保留脸部特写。"
        )
        self.frame_combo.currentIndexChanged.connect(self._on_frame_mode_changed)
        self.hold_spin = QDoubleSpinBox()
        self.hold_spin.setRange(0.2, 5.0)
        self.hold_spin.setSingleStep(0.1)
        self.hold_spin.setDecimals(1)
        self.hold_spin.setSuffix(" 秒")
        self.hold_spin.setValue(config.DEFAULT_HOLD_SECONDS)
        self.hold_spin.setFixedWidth(82)
        self.trans_spin = QDoubleSpinBox()
        self.trans_spin.setRange(0.2, 5.0)
        self.trans_spin.setSingleStep(0.1)
        self.trans_spin.setDecimals(1)
        self.trans_spin.setSuffix(" 秒")
        self.trans_spin.setValue(config.DEFAULT_TRANSITION_SECONDS)
        self.trans_spin.setFixedWidth(82)
        self.dedupe_combo = QComboBox()
        for key in ("none", "day", "week", "month", "season", "year"):
            self.dedupe_combo.addItem(PERIOD_LABELS[key], key)
        self.dedupe_combo.setCurrentIndex(1)  # 默认同一天
        self.dedupe_combo.setToolTip(
            "同一时段只保留质量最高的一张；日期精度不足时该粒度不生效。\n"
            "周按 ISO 周（周一到周日），季度按 1-3 / 4-6 / 7-9 / 10-12 月。"
        )
        self.dedupe_combo.currentIndexChanged.connect(self._on_dedupe_changed)
        form.addRow("排序依据", self.sort_combo)
        form.addRow("视频效果", self.effect_combo)
        form.addRow("画面范围", self.frame_combo)
        form.addRow("去重", self.dedupe_combo)
        v3.addLayout(form)
        time_row = QHBoxLayout()
        time_row.setSpacing(6)
        lab_hold = QLabel("停留")
        lab_hold.setObjectName("muted")
        lab_trans = QLabel("过渡")
        lab_trans.setObjectName("muted")
        time_row.addWidget(lab_hold)
        time_row.addWidget(self.hold_spin)
        time_row.addSpacing(6)
        time_row.addWidget(lab_trans)
        time_row.addWidget(self.trans_spin)
        time_row.addStretch(1)
        v3.addLayout(time_row)
        self.date_check = QCheckBox("在视频中显示日期")
        self.date_check.setChecked(True)
        self.date_check.toggled.connect(self._on_date_changed)
        self.name_check = QCheckBox("在视频中显示文件名")
        self.name_check.setChecked(False)
        self.name_check.setToolTip("在画面左上角显示这张照片的文件名")
        self.name_check.toggled.connect(self._on_date_changed)
        label_row = QHBoxLayout()
        label_row.setSpacing(16)
        label_row.addWidget(self.date_check)
        label_row.addWidget(self.name_check)
        label_row.addStretch(1)
        v3.addLayout(label_row)
        left_layout.addWidget(g3)

        # 输出放在固定底栏，避免被滚动区挡住
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("默认输出到 output/…")
        self.output_edit.textEdited.connect(self._on_output_edited)
        self.btn_browse = QPushButton("另存为…")
        self.btn_browse.clicked.connect(self._choose_output)
        self.ffmpeg_label = QLabel("")
        self.ffmpeg_label.setObjectName("muted")

        footer = QWidget()
        footer.setObjectName("leftpanel")
        footer_layout = QVBoxLayout(footer)
        footer_layout.setContentsMargins(2, 4, 8, 2)
        footer_layout.setSpacing(8)
        out_row = QHBoxLayout()
        out_label = QLabel("输出")
        out_label.setObjectName("muted")
        out_row.addWidget(out_label)
        out_row.addWidget(self.output_edit, 1)
        self.btn_open_inline = QPushButton("打开")
        self.btn_open_inline.setObjectName("ghost")
        self.btn_open_inline.setToolTip("打开输出文件夹")
        self.btn_open_inline.clicked.connect(self._open_output_folder)
        out_row.addWidget(self.btn_browse)
        out_row.addWidget(self.btn_open_inline)
        footer_layout.addLayout(out_row)
        footer_layout.addWidget(self.ffmpeg_label)
        self.btn_analyze = QPushButton("开始分析")
        self.btn_analyze.setObjectName("primary")
        self.btn_analyze.setMinimumHeight(42)
        self.btn_analyze.clicked.connect(self._start_analysis)
        self.analyze_device = QComboBox()
        self.analyze_device.addItem("CPU 多线程（推荐）", "cpu")
        self.analyze_device.addItem("GPU（需 CUDA 版）", "gpu")
        model = self.analyze_device.model()
        gpu_item = model.item(1) if hasattr(model, "item") else None
        if gpu_item is not None:
            gpu_item.setEnabled(False)
            gpu_item.setToolTip(
                "当前安装的 OpenCV 是 CPU 版，无法用 GPU 做检测/特征提取。\n"
                "OpenCL 在这张显卡上也无法编译 OpenCV 的卷积 kernel。"
            )
        self.analyze_device.setFixedWidth(158)
        self.analyze_device.setToolTip(
            "开始分析使用 6 个 CPU 线程并行检测/提特征。\n"
            "当前 OpenCV 是 CPU 版，GPU 只能在生成视频时用于 H.264 编码"
            "（NVENC/QSV/AMF）。"
        )
        self.btn_generate = QPushButton("生成视频")
        self.btn_generate.setObjectName("accent")
        self.btn_generate.setMinimumHeight(42)
        self.btn_generate.clicked.connect(self._start_render)
        self.encode_combo = QComboBox()
        self.encode_combo.addItem("自动", "auto")
        self.encode_combo.addItem("CPU", "cpu")
        self.encode_combo.addItem("GPU", "gpu")
        self.encode_combo.currentIndexChanged.connect(self._on_encode_changed)
        self.encode_combo.setFixedWidth(82)
        self.encode_combo.setToolTip(
            "自动：检测到可用显卡硬件编码时优先用 GPU，否则 CPU。\n"
            "CPU：libx264；GPU：强制 NVENC/QSV/AMF。\n"
            "注意：人脸对齐和形变计算本身仍用 CPU，GPU 只加速最后一步 H.264 编码。"
        )
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setObjectName("ghost")
        self.btn_cancel.setVisible(False)
        self.btn_cancel.clicked.connect(self._cancel_current)
        analyze_row = QHBoxLayout()
        analyze_row.setSpacing(6)
        analyze_row.addWidget(self.btn_analyze, 1)
        ana_label = QLabel("分析")
        ana_label.setObjectName("muted")
        analyze_row.addWidget(ana_label)
        analyze_row.addWidget(self.analyze_device)
        footer_layout.addLayout(analyze_row)
        gen_row = QHBoxLayout()
        gen_row.setSpacing(6)
        gen_row.addWidget(self.btn_generate, 1)
        enc_label = QLabel("编码")
        enc_label.setObjectName("muted")
        gen_row.addWidget(enc_label)
        gen_row.addWidget(self.encode_combo)
        gen_row.addWidget(self.btn_cancel)
        footer_layout.addLayout(gen_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setMinimumHeight(24)
        self.progress.setTextVisible(True)
        footer_layout.addWidget(self.progress)
        self.status_label = QLabel("先选择照片文件夹。")
        self.status_label.setObjectName("muted")
        self.status_label.setWordWrap(True)
        self.status_label.setMinimumHeight(34)
        footer_layout.addWidget(self.status_label)

        left_column = QWidget()
        left_column.setFixedWidth(398)
        col_layout = QVBoxLayout(left_column)
        col_layout.setContentsMargins(0, 0, 0, 0)
        col_layout.setSpacing(10)
        col_layout.addWidget(left_scroll, 1)
        col_layout.addWidget(footer)

        # 右侧
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(8)
        header = QHBoxLayout()
        h1 = QLabel("照片序列")
        h1.setObjectName("h1")
        self.count_label = QLabel("尚未分析")
        self.count_label.setObjectName("muted")
        header.addWidget(h1)
        header.addStretch(1)
        header.addWidget(self.count_label)
        rv.addLayout(header)

        tools = QHBoxLayout()
        self.btn_select_all = QPushButton("全选")
        self.btn_select_all.setObjectName("ghost")
        self.btn_select_all.clicked.connect(lambda: self._check_all(True))
        self.btn_select_none = QPushButton("全不选")
        self.btn_select_none.setObjectName("ghost")
        self.btn_select_none.clicked.connect(lambda: self._check_all(False))
        self.btn_up = QPushButton("上移")
        self.btn_up.setObjectName("ghost")
        self.btn_up.clicked.connect(lambda: self._move_current(-1))
        self.btn_down = QPushButton("下移")
        self.btn_down.setObjectName("ghost")
        self.btn_down.clicked.connect(lambda: self._move_current(1))
        self.btn_remove = QPushButton("移除")
        self.btn_remove.setObjectName("ghost")
        self.btn_remove.clicked.connect(self._remove_current)
        order_hint = QLabel("视频按此顺序生成 · 右键可换一张")
        order_hint.setObjectName("muted")
        for b in (
            self.btn_select_all,
            self.btn_select_none,
            self.btn_up,
            self.btn_down,
            self.btn_remove,
        ):
            tools.addWidget(b)
        tools.addWidget(order_hint)
        tools.addStretch(1)
        rv.addLayout(tools)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.list = QListWidget()
        self.list.setIconSize(QSize(84, 84))
        self.list.setUniformItemSizes(True)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.itemChanged.connect(self._on_item_changed)
        self.list.currentItemChanged.connect(self._on_current_changed)
        self.list.itemDoubleClicked.connect(self._on_open_image)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._show_photo_menu)
        self.list.setToolTip("右键某张照片可以换一张")
        splitter.addWidget(self.list)

        preview_panel = QFrame()
        preview_panel.setObjectName("card")
        pv = QVBoxLayout(preview_panel)
        pv.setContentsMargins(12, 12, 12, 12)
        pv.setSpacing(8)
        self.preview = QLabel("选择左侧照片预览")
        self.preview.setObjectName("preview")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(360, 360)
        self.preview.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.preview_info = QLabel("")
        self.preview_info.setObjectName("muted")
        self.preview_info.setWordWrap(True)
        pv.addWidget(self.preview, 1)
        pv.addWidget(self.preview_info)
        splitter.addWidget(preview_panel)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([660, 420])
        rv.addWidget(splitter, 1)

        outer.addWidget(left_column)
        outer.addWidget(right, 1)

    def _build_menu(self) -> None:
        menu = self.menuBar()
        m_file = menu.addMenu("文件")
        act_folder = QAction("选择照片文件夹…", self)
        act_folder.setShortcut("Ctrl+O")
        act_folder.triggered.connect(self._choose_folder)
        act_analyze = QAction("开始分析", self)
        act_analyze.setShortcut("F5")
        act_analyze.triggered.connect(self._start_analysis)
        act_full = QAction("全部重新分析", self)
        act_full.triggered.connect(self._reanalyze_all)
        act_render = QAction("生成视频", self)
        act_render.setShortcut("Ctrl+R")
        act_render.triggered.connect(self._start_render)
        act_open = QAction("打开输出文件夹", self)
        act_open.triggered.connect(self._open_output_folder)
        act_quit = QAction("退出", self)
        act_quit.setShortcut("Ctrl+Q")
        act_quit.triggered.connect(self.close)
        m_file.addAction(act_folder)
        m_file.addAction(act_analyze)
        m_file.addAction(act_full)
        m_file.addAction(act_render)
        m_file.addSeparator()
        m_file.addAction(act_open)
        m_file.addSeparator()
        m_file.addAction(act_quit)

        m_help = menu.addMenu("帮助")
        act_help = QAction("使用说明", self)
        act_help.triggered.connect(self._show_help)
        act_about = QAction("关于", self)
        act_about.triggered.connect(self._show_about)
        m_help.addAction(act_help)
        m_help.addAction(act_about)

    # ------------------------------------------------------------- settings

    def _restore_settings(self) -> None:
        last = str(self.settings.value("last_folder", "") or "")
        if last and os.path.isdir(last):
            self.folder = last
            self.folder_edit.setText(last)
            self.folder_edit.setCursorPosition(0)
            self.folder_edit.setToolTip(last)

        mode = str(self.settings.value("mode", "reference"))
        if mode == "cluster":
            self.mode_cluster.setChecked(True)
        else:
            self.mode_ref.setChecked(True)

        raw_refs = self.settings.value("ref_paths", "")
        refs: list[str] = []
        if raw_refs:
            try:
                parsed = json.loads(str(raw_refs))
                if isinstance(parsed, list):
                    refs = [
                        str(p) for p in parsed if os.path.isfile(str(p))
                    ]
            except (ValueError, TypeError):
                pass
        self.ref_paths = refs
        self._update_ref_label()
        self.ref_embeddings = []
        raw_emb = self.settings.value("ref_embeddings", "")
        if self.ref_paths and raw_emb:
            try:
                arrs = json.loads(str(raw_emb))
                parsed = [
                    np.asarray(a, dtype=np.float32).reshape(-1) for a in arrs
                ]
                self.ref_embeddings = [e for e in parsed if e.size == 128]
            except (ValueError, TypeError):
                self.ref_embeddings = []

        key = str(self.settings.value("sort_method", "smart"))
        idx = self.sort_combo.findData(key)
        if idx >= 0:
            self.sort_combo.setCurrentIndex(idx)
        key = str(self.settings.value("effect", "morph"))
        idx = self.effect_combo.findData(key)
        if idx >= 0:
            self.effect_combo.setCurrentIndex(idx)
        key = str(self.settings.value("frame_mode", "whole"))
        idx = self.frame_combo.findData(key)
        if idx >= 0:
            self.frame_combo.setCurrentIndex(idx)
        key = str(self.settings.value("encode_mode", "auto"))
        idx = self.encode_combo.findData(key)
        if idx >= 0:
            self.encode_combo.setCurrentIndex(idx)

        period = str(self.settings.value("dedupe_period", "") or "")
        if period not in PERIOD_LABELS:
            # 兼容旧版本只有 dedupe=true/false 的设置。
            old = self.settings.value("dedupe", True)
            period = "day" if _as_bool(old, True) else "none"
        idx = self.dedupe_combo.findData(period)
        if idx >= 0:
            self.dedupe_combo.setCurrentIndex(idx)

        self.date_check.setChecked(
            _as_bool(self.settings.value("show_date", True), True)
        )
        self.name_check.setChecked(
            _as_bool(self.settings.value("show_filename", False), False)
        )
        try:
            self.match_spin.setValue(
                float(self.settings.value("match_threshold", config.DEFAULT_MATCH_THRESHOLD))
            )
            self.cluster_spin.setValue(
                float(
                    self.settings.value(
                        "cluster_threshold", config.DEFAULT_CLUSTER_THRESHOLD
                    )
                )
            )
            self.hold_spin.setValue(
                float(self.settings.value("hold", config.DEFAULT_HOLD_SECONDS))
            )
            self.trans_spin.setValue(
                float(
                    self.settings.value(
                        "transition", config.DEFAULT_TRANSITION_SECONDS
                    )
                )
            )
        except (TypeError, ValueError):
            pass

        geom = self.settings.value("geometry")
        if geom is not None:
            self.restoreGeometry(geom)

        self._update_default_output(force=True)

    def _save_settings(self) -> None:
        self.settings.setValue("last_folder", self.folder)
        self.settings.setValue(
            "mode", "cluster" if self.mode_cluster.isChecked() else "reference"
        )
        self.settings.setValue(
            "ref_paths", json.dumps(self.ref_paths, ensure_ascii=False)
        )
        self.settings.setValue(
            "ref_embeddings",
            json.dumps(
                [
                    np.asarray(e, dtype=np.float32).tolist()
                    for e in self.ref_embeddings
                ]
            ),
        )
        self.settings.setValue("sort_method", self.sort_combo.currentData())
        self.settings.setValue("effect", self.effect_combo.currentData())
        self.settings.setValue("frame_mode", self.frame_combo.currentData())
        self.settings.setValue("encode_mode", self.encode_combo.currentData())
        self.settings.setValue(
            "dedupe_period", self.dedupe_combo.currentData()
        )
        self.settings.setValue("show_date", self.date_check.isChecked())
        self.settings.setValue("show_filename", self.name_check.isChecked())
        self.settings.setValue("match_threshold", self.match_spin.value())
        self.settings.setValue("cluster_threshold", self.cluster_spin.value())
        self.settings.setValue("hold", self.hold_spin.value())
        self.settings.setValue("transition", self.trans_spin.value())
        self.settings.setValue("geometry", self.saveGeometry())

    # --------------------------------------------------------------- actions

    def _choose_folder(self) -> None:
        start = self.folder or str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "选择照片文件夹", start)
        if not folder:
            return
        self.folder = folder
        self.folder_edit.setText(folder)
        self.folder_edit.setCursorPosition(0)
        self.folder_edit.setToolTip(folder)
        self.settings.setValue("last_folder", folder)
        self._cached_photos = []
        self._new_paths = []
        self._cache_folder = ""
        self._cache_checked = False
        self._force_full = False
        self._reset_results()
        self._output_user_set = False
        self._update_default_output(force=True)
        self._update_controls()
        self.status_label.setText(f"已选择：{folder}。正在检查历史分析…")
        self._check_folder_cache(prompt=True)

    def _choose_refs(self) -> None:
        start = self.folder or str(Path.home())
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "选择参考照片",
            start,
            "图片 (*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff)",
        )
        if not paths:
            return
        self.ref_paths = paths
        self._update_ref_label()
        if self.photos:
            self._start_ref_worker()
        else:
            self.status_label.setText("参考照片已选择，点击“开始分析”。")
        self._update_controls()

    def _update_ref_label(self) -> None:
        if not self.ref_paths:
            self.ref_label.setText("尚未选择")
            self.ref_label.setToolTip("")
            return
        names = [Path(p).name for p in self.ref_paths]
        text = f"已选 {len(names)} 张：" + "、".join(names[:3])
        if len(names) > 3:
            text += "…"
        self.ref_label.setText(text)
        self.ref_label.setToolTip("\n".join(self.ref_paths))

    def _start_ref_worker(self) -> None:
        if self._busy:
            self.status_label.setText("当前任务进行中，请稍后再更换参考照片。")
            return
        if not self.ref_paths:
            return
        self._set_busy(True, "正在提取参考照片特征…")
        worker = RefWorker(self.ref_paths)
        worker.done.connect(self._on_ref_done)
        worker.failed.connect(self._on_worker_failed)
        self.ref_worker = worker
        worker.start()

    def _on_ref_done(self, refs, failed: int) -> None:
        self.ref_embeddings = refs
        self._set_busy(False)
        if failed:
            self.status_label.setText(f"有 {failed} 张参考照片没检测到人脸。")
        else:
            self.status_label.setText(f"已读取 {len(refs)} 张参考照片。")
        self._rebuild_sequence()

    def _startup_cache_check(self) -> None:
        if self._busy or self._cache_checked:
            return
        if QApplication.activeModalWidget() is not None:
            # 用户正在文件夹对话框/其他弹窗里，稍后再检查。
            QTimer.singleShot(600, self._startup_cache_check)
            return
        if self.folder and os.path.isdir(self.folder):
            self._check_folder_cache(prompt=True)

    def _check_folder_cache(self, prompt: bool) -> None:
        """加载历史分析，扫描新增/变化/删除的文件。"""
        if self._busy or not self.folder or not os.path.isdir(self.folder):
            return
        should_prompt = False
        new_paths: list[str] = []
        changed_paths: list[str] = []
        self.setCursor(Qt.CursorShape.WaitCursor)
        try:
            paths = list_images(self.folder)
            existing = set(paths)
            cache_error = ""
            cached: list[Photo] = []
            try:
                with AnalysisCache() as cache:
                    cached = cache.load(self.folder)
                    cache.remove_missing(self.folder, existing)
            except Exception as exc:
                cache_error = str(exc)
                cached = []

            base = [p for p in cached if p.path in existing]
            by_path = {p.path: p for p in base}
            for path in paths:
                old = by_path.get(path)
                if old is None:
                    new_paths.append(path)
                    continue
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                if (
                    abs(st.st_mtime - old.mtime) > 1e-6
                    or st.st_size != old.size_bytes
                ):
                    changed_paths.append(path)

            self._cached_photos = base
            self._new_paths = new_paths + changed_paths
            self._cache_folder = self.folder
            self._cache_checked = True

            if base:
                self.photos = base
                self.clusters = cluster_faces(base, self.cluster_spin.value())
                self._populate_clusters()
                self._rebuild_sequence()
                self._update_controls()
                parts = [f"已加载历史分析：{len(base)} 张"]
                if new_paths:
                    parts.append(f"新照片 {len(new_paths)} 张")
                if changed_paths:
                    parts.append(f"有变化 {len(changed_paths)} 张")
                if not new_paths and not changed_paths:
                    parts.append("没有新照片")
                self.status_label.setText("，".join(parts) + "。")
                should_prompt = bool(
                    prompt and (new_paths or changed_paths)
                )
            else:
                self.photos = []
                self.clusters = []
                self._populate_clusters()
                self._populate_list([], 0)
                self._update_controls()
                if cache_error:
                    self.status_label.setText(f"读取历史记录失败：{cache_error}")
                elif paths:
                    self.status_label.setText(
                        f"文件夹中有 {len(paths)} 张照片；"
                        "没有历史记录，点击“开始分析”。"
                    )
                else:
                    self.status_label.setText(
                        "这个文件夹里没有找到支持的图片。"
                    )
        finally:
            self.unsetCursor()

        if should_prompt:
            self._prompt_incremental(len(new_paths), len(changed_paths))

    def _prompt_incremental(self, new_count: int, changed_count: int) -> None:
        parts = []
        if new_count:
            parts.append(f"{new_count} 张新照片")
        if changed_count:
            parts.append(f"{changed_count} 张有变化")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle("发现新照片")
        box.setText("已找到历史分析记录。")
        box.setInformativeText(
            "发现 " + "、".join(parts) + "。\n\n"
            "增量分析只处理新增/变化的照片，其余照片直接使用历史结果。"
        )
        inc = box.addButton("增量分析", QMessageBox.ButtonRole.AcceptRole)
        full = box.addButton("全部重新分析", QMessageBox.ButtonRole.ActionRole)
        box.addButton("稍后", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(inc)
        box.exec()
        if box.clickedButton() is inc:
            self._force_full = False
            self._start_analysis()
        elif box.clickedButton() is full:
            self._force_full = True
            self._start_analysis()
        else:
            self.status_label.setText(
                "已加载历史记录；点击“开始分析”可增量分析新照片。"
            )

    def _reanalyze_all(self) -> None:
        if self._busy:
            return
        if not self.folder:
            QMessageBox.warning(self, "还没有照片", "请先选择照片文件夹。")
            return
        ans = QMessageBox.question(
            self,
            "全部重新分析",
            "将重新检测文件夹中的全部照片，可能需要一些时间。\n\n确定继续吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        self._force_full = True
        self._start_analysis()

    def _on_notice(self, text: str) -> None:
        self.status_label.setText(text)

    def _start_analysis(self) -> None:
        if self._busy:
            return
        if not self.folder or not os.path.isdir(self.folder):
            QMessageBox.warning(self, "还没有照片", "请先选择一个包含照片的文件夹。")
            return
        # 每次点击都重新扫描，能发现应用打开期间新增的照片。
        # 允许先分析/更新历史记录；参考照片可以稍后再选。
        self._check_folder_cache(prompt=False)
        if not self._cached_photos and not self._new_paths:
            return

        base = [] if self._force_full else list(self._cached_photos)
        only_paths = (
            None if (self._force_full or not base) else list(self._new_paths)
        )

        if base and not only_paths:
            self.photos = base
            self.clusters = cluster_faces(base, self.cluster_spin.value())
            self._populate_clusters()
            self._rebuild_sequence()
            self._update_controls()
            self.status_label.setText(
                "没有新照片；已使用历史分析。要重新检测请用“文件 → 全部重新分析”。"
            )
            return

        self._force_full = False
        if self.analyze_worker is not None and not self.analyze_worker.isRunning():
            self.analyze_worker.deleteLater()
        self._reset_results()
        self.progress.setValue(0)
        if base:
            message = f"增量分析 {len(only_paths)} 张新增/变化的照片…"
        else:
            message = "正在加载模型并分析全部照片…"
        self._set_busy(True, message)
        worker = AnalysisWorker(
            self.folder,
            self.ref_paths,
            self.cluster_spin.value(),
            base_photos=base,
            only_paths=only_paths,
        )
        worker.progress.connect(self._on_progress)
        worker.done.connect(self._on_analysis_done)
        worker.failed.connect(self._on_worker_failed)
        worker.cancelled.connect(self._on_cancelled)
        worker.notice.connect(self._on_notice)
        self.analyze_worker = worker
        worker.start()

    def _on_analysis_done(
        self, photos, clusters, refs, failed_refs: int, skipped=None
    ) -> None:
        skipped = list(skipped or [])
        self.photos = photos
        self.clusters = clusters
        self.ref_embeddings = refs
        self._cached_photos = list(photos)
        self._new_paths = []
        self._cache_checked = True
        self._cache_folder = self.folder
        self._force_full = False
        self._populate_clusters()
        self._set_busy(False)
        self.progress.setValue(100)
        self._update_default_output()
        self._rebuild_sequence()

        faces = sum(len(p.faces) for p in photos)
        text = f"分析完成：{len(photos)} 张照片，{faces} 张脸，聚出 {len(clusters)} 组。"
        if failed_refs:
            text += f" 有 {failed_refs} 张参考照片没检测到人脸。"
        if skipped:
            text += f" 跳过 {len(skipped)} 张无法读取的文件。"
        if not photos and skipped:
            text = f"没有可用的照片：{len(skipped)} 张文件无法读取。"
        elif not photos:
            text = "没有找到照片。"
        elif not any(p.faces for p in photos):
            text = "没有检测到任何人脸，试试清晰一些的正脸照片。"
        self.status_label.setText(text)

        if skipped:
            lines = [
                f"{Path(path).name}：{reason[:120]}"
                for path, reason in skipped[:8]
            ]
            more = f"\n…还有 {len(skipped) - 8} 张" if len(skipped) > 8 else ""
            QMessageBox.warning(
                self,
                "部分照片被跳过",
                "以下照片无法读取，已跳过（不影响其余照片）：\n\n"
                + "\n".join(lines)
                + more,
            )

        if self.mode_ref.isChecked() and not refs:
            self.status_label.setText(
                text
                + " 参考照片模式还没有可用人脸；请选择参考照片或切换到自动聚类。"
            )

    def _on_progress(self, pct: int, message: str) -> None:
        self.progress.setValue(max(0, min(100, pct)))
        self.status_label.setText(message)

    def _on_worker_failed(self, text: str) -> None:
        self._set_busy(False)
        self.progress.setValue(0)
        self.status_label.setText("处理失败，请查看错误信息。")
        QMessageBox.critical(self, "出错了", text[-3000:])

    def _on_cancelled(self) -> None:
        self._set_busy(False)
        self.progress.setValue(0)
        self.status_label.setText("已取消。")

    def _on_mode_changed(self, checked: bool) -> None:
        if not checked:
            return
        self._update_controls()
        self._refresh_output_name()
        if (
            self.mode_ref.isChecked()
            and self.photos
            and self.ref_paths
            and not self.ref_embeddings
        ):
            self._start_ref_worker()
        else:
            self._rebuild_sequence()

    def _on_cluster_changed(self) -> None:
        if not self._busy:
            self._rebuild_sequence()

    def _on_match_threshold(self) -> None:
        if not self._busy and self.mode_ref.isChecked() and self.photos:
            self._rebuild_sequence()

    def _on_sort_changed(self) -> None:
        if not self._busy and self.photos:
            self._rebuild_sequence()

    def _on_dedupe_changed(self) -> None:
        if not self._busy and self.photos:
            self._rebuild_sequence()

    def _on_effect_changed(self) -> None:
        self._refresh_output_name()

    def _on_frame_mode_changed(self) -> None:
        self._refresh_output_name()

    def _on_encode_changed(self) -> None:
        self._refresh_output_name()

    def _on_date_changed(self) -> None:
        self._refresh_output_name()

    def _on_output_edited(self, _text: str) -> None:
        self._output_user_set = True

    def _refresh_output_name(self) -> None:
        if not self._output_user_set:
            self._update_default_output(force=True)

    def _recluster(self) -> None:
        if self._busy or not self.photos:
            return
        self.status_label.setText("正在重新聚类…")
        self.setCursor(Qt.CursorShape.WaitCursor)
        try:
            self.clusters = cluster_faces(self.photos, self.cluster_spin.value())
            self._populate_clusters()
            self._rebuild_sequence()
            self.status_label.setText(
                f"聚类阈值 {self.cluster_spin.value():.2f}：{len(self.clusters)} 组。"
            )
        except Exception as exc:  # pragma: no cover - UI 兜底
            QMessageBox.critical(self, "聚类失败", str(exc))
        finally:
            self.unsetCursor()

    def _populate_clusters(self) -> None:
        self.cluster_combo.blockSignals(True)
        self.cluster_combo.clear()
        if not self.clusters:
            self.cluster_combo.addItem("未检测到人物", None)
        else:
            for i, c in enumerate(self.clusters):
                icon = QIcon()
                # 只给前 50 个簇取图标，避免上千个簇时阻塞界面。
                if c.representative_photo is not None and i < 50:
                    pix = self._thumb(c.representative_photo.path, 30)
                    if not pix.isNull():
                        icon = QIcon(pix)
                self.cluster_combo.addItem(
                    icon, f"人物 {i + 1} · {c.photo_count} 张", c.id
                )
            self.cluster_combo.setCurrentIndex(0)
        self.cluster_combo.blockSignals(False)

    def _rebuild_sequence(self) -> None:
        if not self.photos:
            self._populate_list([], 0)
            self._refresh_output_name()
            return
        mode = "reference" if self.mode_ref.isChecked() else "cluster"
        cluster_id = self.cluster_combo.currentData()
        if mode == "cluster" and cluster_id is None:
            self._populate_list([], 0)
            self._refresh_output_name()
            return
        period = self.dedupe_combo.currentData() or "none"
        try:
            items, removed = build_sequence(
                self.photos,
                date_method=self.sort_combo.currentData() or "smart",
                mode=mode,
                ref_embeddings=self.ref_embeddings,
                match_threshold=self.match_spin.value(),
                cluster_id=int(cluster_id) if cluster_id is not None else None,
                dedupe=period,
            )
        except Exception as exc:  # pragma: no cover - UI 兜底
            QMessageBox.critical(self, "选片失败", str(exc))
            self._refresh_output_name()
            return
        self._populate_list(items, removed)

        if mode == "reference" and not self.ref_embeddings:
            self.status_label.setText("还没有参考照片特征，请选择参考照片。")
        elif not items:
            self.status_label.setText(
                "没有找到符合条件的照片。可以降低匹配阈值，或补充参考照片。"
            )
        else:
            extra = ""
            if removed:
                extra = f"，{PERIOD_SHORT.get(period, '')}去重 -{removed} 张"
            self.status_label.setText(
                f"序列已就绪：{len(items)} 张，按“{self.sort_combo.currentText()}”排序{extra}。"
            )
        self._refresh_output_name()

    def _populate_list(self, items: list[SequenceItem], removed: int) -> None:
        self._last_removed = removed
        self._thumb_timer.stop()
        self._thumb_queue.clear()
        self.list.blockSignals(True)
        self.list.clear()
        for it in items:
            key = (it.photo.path, 84)
            cached = self._thumb_cache.get(key)
            if cached is not None and not cached.isNull():
                icon = QIcon(cached)
                queued = False
            else:
                icon = QIcon(self._thumb_placeholder)
                queued = True
            text = self._sequence_text(it)
            li = QListWidgetItem(icon, text)
            li.setData(Qt.ItemDataRole.UserRole, it)
            li.setFlags(li.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            li.setCheckState(Qt.CheckState.Checked)
            li.setSizeHint(QSize(0, 96))
            li.setToolTip(it.photo.path)
            self.list.addItem(li)
            if queued:
                self._thumb_queue.append(li)
        self.list.blockSignals(False)
        if items:
            self.list.setCurrentRow(0)
        else:
            self._clear_preview()
        self._update_count()
        if self._thumb_queue:
            self._thumb_timer.start()

    def _load_thumb_batch(self) -> None:
        for _ in range(4):
            if not self._thumb_queue:
                break
            li = self._thumb_queue.pop(0)
            data = li.data(Qt.ItemDataRole.UserRole)
            if not isinstance(data, SequenceItem):
                continue
            pix = self._thumb(data.photo.path, 84)
            if not pix.isNull():
                li.setIcon(QIcon(pix))
        if not self._thumb_queue:
            self._thumb_timer.stop()

    def _update_count(self) -> None:
        total = self.list.count()
        checked = sum(
            1
            for i in range(total)
            if self.list.item(i).checkState() == Qt.CheckState.Checked
        )
        if total == 0:
            parts = ["没有符合条件的照片"]
        else:
            parts = [f"共 {total} 张", f"已选 {checked} 张"]
        if self._last_removed:
            parts.append(f"去重 -{self._last_removed}")
        self.count_label.setText(" · ".join(parts))

    @staticmethod
    def _sequence_text(it: SequenceItem) -> str:
        return (
            f"{it.date_label}   ·   清晰度 {it.quality:.2f}   ·   "
            f"{Path(it.photo.path).name}"
        )

    def _on_item_changed(self, _item) -> None:
        self._update_count()

    def _check_all(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        self.list.blockSignals(True)
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(state)
        self.list.blockSignals(False)
        self._update_count()

    def _move_current(self, delta: int) -> None:
        row = self.list.currentRow()
        new_row = row + delta
        if row < 0 or new_row < 0 or new_row >= self.list.count():
            return
        item = self.list.takeItem(row)
        self.list.insertItem(new_row, item)
        self.list.setCurrentRow(new_row)

    def _remove_current(self) -> None:
        row = self.list.currentRow()
        if row < 0:
            return
        self.list.takeItem(row)
        self._update_count()
        self._refresh_output_name()

    def _checked_items(self) -> list[SequenceItem]:
        items: list[SequenceItem] = []
        for i in range(self.list.count()):
            li = self.list.item(i)
            if li.checkState() != Qt.CheckState.Checked:
                continue
            data = li.data(Qt.ItemDataRole.UserRole)
            if isinstance(data, SequenceItem):
                items.append(data)
        return items

    # --------------------------------------------------------------- preview

    def _thumb(self, path: str, size: int) -> QPixmap:
        key = (path, size)
        if key in self._thumb_cache:
            return self._thumb_cache[key]
        reader = QImageReader(path)
        reader.setAutoTransform(True)
        img_size = reader.size()
        if img_size.isValid():
            img_size.scale(
                QSize(size * 3, size * 3),
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            )
            reader.setScaledSize(img_size)
        img = reader.read()
        if img.isNull():
            pix = QPixmap()
        else:
            img = img.scaled(
                size,
                size,
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            x = max(0, (img.width() - size) // 2)
            y = max(0, (img.height() - size) // 2)
            pix = QPixmap.fromImage(img.copy(x, y, size, size))
        self._thumb_cache[key] = pix
        return pix

    def _on_current_changed(self, current, _previous) -> None:
        if current is None:
            self._clear_preview()
            return
        item = current.data(Qt.ItemDataRole.UserRole)
        if not isinstance(item, SequenceItem):
            self._clear_preview()
            return
        reader = QImageReader(item.photo.path)
        reader.setAutoTransform(True)
        img_size = reader.size()
        if img_size.isValid():
            img_size.scale(
                QSize(1000, 1000), Qt.AspectRatioMode.KeepAspectRatio
            )
            reader.setScaledSize(img_size)
        img = reader.read()
        if img.isNull():
            self._clear_preview()
            self.preview.setText("无法读取这张图片")
            return
        self._preview_full = QPixmap.fromImage(img)
        self._apply_preview()
        self.preview_info.setText(
            f"{item.date_label} · 来源 {item.date_source} · "
            f"清晰度 {item.quality:.2f} · 人脸清晰度指标 {item.face.sharpness:.0f}\n"
            f"{Path(item.photo.path).name}\n{item.photo.path}"
        )

    def _apply_preview(self) -> None:
        if self._preview_full is None or self._preview_full.isNull():
            return
        avail = self.preview.size() - QSize(8, 8)
        if avail.width() <= 0 or avail.height() <= 0:
            return
        self.preview.setPixmap(
            self._preview_full.scaled(
                avail,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def _clear_preview(self) -> None:
        self._preview_full = None
        self.preview.clear()
        self.preview.setText("选择左侧照片预览")
        self.preview_info.clear()

    def _on_open_image(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(data, SequenceItem):
            try:
                os.startfile(data.photo.path)
            except OSError as exc:
                QMessageBox.warning(self, "无法打开", str(exc))

    def _show_photo_menu(self, pos) -> None:
        item = self.list.itemAt(pos)
        if item is None:
            return
        data = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(data, SequenceItem):
            return
        menu = QMenu(self)
        act_replace = menu.addAction("换一张…")
        act_open = menu.addAction("打开原图")
        act_remove = menu.addAction("从序列移除")
        chosen = menu.exec(self.list.viewport().mapToGlobal(pos))
        if chosen is act_replace:
            self._replace_photo(item)
        elif chosen is act_open:
            self._on_open_image(item)
        elif chosen is act_remove:
            self.list.takeItem(self.list.row(item))
            self._update_count()
            self._refresh_output_name()
            self.status_label.setText("已从序列移除。")

    def _replace_photo(self, item: QListWidgetItem) -> None:
        current = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(current, SequenceItem):
            return

        current_paths = set()
        for i in range(self.list.count()):
            data = self.list.item(i).data(Qt.ItemDataRole.UserRole)
            if isinstance(data, SequenceItem):
                current_paths.add(data.photo.path)

        mode = "reference" if self.mode_ref.isChecked() else "cluster"
        if mode == "cluster":
            cid = self.cluster_combo.currentData()
            if cid is None:
                QMessageBox.information(self, "没有候选", "还没有选定人物。")
                return
            all_items = match_cluster(self.photos, int(cid))
        else:
            if not self.ref_embeddings:
                QMessageBox.information(
                    self, "没有候选", "参考照片模式还没有可用的参考特征。"
                )
                return
            all_items = match_reference(
                self.photos, self.ref_embeddings, self.match_spin.value()
            )

        candidates = [
            it for it in all_items if it.photo.path not in current_paths
        ]
        candidates.sort(
            key=lambda it: (
                it.date is None,
                it.date or datetime.datetime.max,
                it.photo.path.lower(),
            )
        )
        if not candidates:
            QMessageBox.information(
                self,
                "没有候选",
                "同一个人的其他照片都已经在序列里了。\n"
                "如果同一天的照片被去重过滤掉了，它们也会出现在候选里；"
                "没有就说明这个人的照片已经全部在列表中了。",
            )
            return

        dlg = ReplacePhotoDialog(self, current, candidates, self._thumb)
        if dlg.exec() != QDialog.DialogCode.Accepted or dlg.selected is None:
            return
        new_item = dlg.selected
        checked = item.checkState()
        item.setData(Qt.ItemDataRole.UserRole, new_item)
        pix = self._thumb(new_item.photo.path, 84)
        item.setIcon(QIcon(pix) if not pix.isNull() else QIcon())
        item.setText(self._sequence_text(new_item))
        item.setToolTip(new_item.photo.path)
        item.setCheckState(checked)
        self.list.setCurrentItem(item)
        self._on_current_changed(item, None)
        self._update_count()
        self._refresh_output_name()
        self.status_label.setText(
            f"已换为：{Path(new_item.photo.path).name}"
            f"（{new_item.date_label}），位置不变。"
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._preview_full is not None:
            self._apply_preview()

    # ----------------------------------------------------------------- render

    def _choose_output(self) -> None:
        start = self.output_edit.text().strip() or self._default_output_path()
        path, _ = QFileDialog.getSaveFileName(
            self, "保存视频", start, "MP4 视频 (*.mp4)"
        )
        if path:
            if not path.lower().endswith(".mp4"):
                path += ".mp4"
            self.output_edit.setText(path)
            self.output_edit.setCursorPosition(0)
            self.output_edit.setToolTip(path)
            self._output_user_set = True

    def _default_output_path(self) -> str:
        name = Path(self.folder).name if self.folder else "成长视频"
        for ch in '<>:"/\\|?*':
            name = name.replace(ch, "_")
        stamp = datetime.datetime.now().strftime("%Y%m%d")
        while True:
            self._output_seq += 1
            path = config.OUTPUT_DIR / f"{name}_{stamp}_{self._output_seq:03d}.mp4"
            if not path.exists():
                return str(path)

    def _update_default_output(self, force: bool = False) -> None:
        if self._output_user_set and not force:
            return
        path = self._default_output_path()
        self.output_edit.setText(path)
        self.output_edit.setCursorPosition(0)
        self.output_edit.setToolTip(path)

    def _start_render(self) -> None:
        if self._busy:
            return
        items = self._checked_items()
        if not items:
            QMessageBox.warning(
                self, "没有选中照片", "请至少勾选一张照片再生成视频。"
            )
            return
        output = self.output_edit.text().strip() or self._default_output_path()
        if not output.lower().endswith(".mp4"):
            output += ".mp4"
        self.output_edit.setText(output)
        if os.path.exists(output):
            ans = QMessageBox.question(
                self,
                "文件已存在",
                f"{output}\n\n要覆盖它吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        effect = self.effect_combo.currentData() or "morph"
        if effect == "morph" and not (config.RESOURCE_DIR / config.MODEL_LBF).is_file():
            QMessageBox.warning(
                self,
                "缺少形变模型",
                "models/lbfmodel.yaml 不存在，形变效果会自动回退为淡入淡出。",
            )
        frame_mode = self.frame_combo.currentData() or "whole"
        encode_mode = self.encode_combo.currentData() or "auto"
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self._set_busy(True, "正在对齐人脸并生成视频…")
        worker = RenderWorker(
            items,
            output,
            effect=effect,
            frame_mode=frame_mode,
            encode_mode=encode_mode,
            hold_seconds=self.hold_spin.value(),
            transition_seconds=self.trans_spin.value(),
            show_date=self.date_check.isChecked(),
            show_filename=self.name_check.isChecked(),
        )
        worker.progress.connect(self._on_progress)
        worker.done.connect(self._on_render_done)
        worker.failed.connect(self._on_worker_failed)
        worker.cancelled.connect(self._on_cancelled)
        self.render_worker = worker
        worker.start()

    def _on_render_done(self, output: str, stats: dict) -> None:
        self._set_busy(False)
        self.progress.setValue(100)
        self.status_label.setText(f"视频已生成：{output}")
        mode_label = {
            "whole": "整张照片",
            "whole_overlay": "整张照片（叠加式）",
            "face": "人脸特写",
        }.get(stats.get("frame_mode", ""), "整张照片")
        effect_names = {
            "morph": "人脸形变",
            "fade": "淡入淡出",
            "zoom": "缓慢推近",
            "wipe": "横向擦除",
            "average": "平均脸结尾",
        }
        effect_name = effect_names.get(stats.get("effect", ""), "视频")
        if stats.get("effect") == "morph":
            trans_text = (
                f"形变 {stats.get('morph_pairs', 0)} 段 · "
                f"回退过渡 {stats.get('fade_pairs', 0)} 段"
            )
        else:
            trans_text = f"过渡 {stats.get('fade_pairs', 0)} 段"
        text = (
            f"{effect_name} · {mode_label} · {stats.get('size', '')} · "
            f"编码 {stats.get('encoder', '')} · "
            f"时长 {stats.get('seconds', 0)} 秒 · {stats.get('frames', 0)} 帧 · "
            f"{stats.get('photos', 0)} 张照片\n{trans_text}"
        )
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle("生成完成")
        box.setText("视频已生成")
        box.setInformativeText(f"{output}\n\n{text}")
        open_video = box.addButton("打开视频", QMessageBox.ButtonRole.AcceptRole)
        open_dir = box.addButton("打开文件夹", QMessageBox.ButtonRole.ActionRole)
        box.addButton("关闭", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is open_video:
            self._open_path(output)
        elif box.clickedButton() is open_dir:
            self._open_path(os.path.dirname(output))

    def _open_output_folder(self) -> None:
        out = self.output_edit.text().strip()
        folder = os.path.dirname(out) if out else str(config.OUTPUT_DIR)
        os.makedirs(folder, exist_ok=True)
        self._open_path(folder)

    @staticmethod
    def _open_path(path: str) -> None:
        try:
            os.startfile(path)
        except OSError as exc:
            QMessageBox.warning(None, "无法打开", str(exc))

    # ------------------------------------------------------------------ misc

    def _cancel_current(self) -> None:
        for worker in (self.analyze_worker, self.render_worker, self.ref_worker):
            if worker is not None and worker.isRunning() and hasattr(worker, "cancel"):
                worker.cancel()
                self.status_label.setText("正在取消…")
                return

    def _set_busy(self, busy: bool, message: str | None = None) -> None:
        self._busy = busy
        if message is not None:
            self.status_label.setText(message)
        self.btn_cancel.setVisible(busy)
        if busy:
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
        self._update_controls()

    def _update_controls(self) -> None:
        ref_mode = self.mode_ref.isChecked()
        self.btn_folder.setEnabled(not self._busy)
        self.analyze_device.setEnabled(not self._busy)
        self.btn_refs.setEnabled(ref_mode and not self._busy)
        self.mode_ref.setEnabled(not self._busy)
        self.mode_cluster.setEnabled(not self._busy)
        self.cluster_combo.setEnabled(
            (not ref_mode) and bool(self.clusters) and not self._busy
        )
        self.match_spin.setEnabled(ref_mode and not self._busy)
        self.cluster_spin.setEnabled(
            (not ref_mode) and bool(self.photos) and not self._busy
        )
        for w in (
            self.sort_combo,
            self.effect_combo,
            self.frame_combo,
            self.encode_combo,
            self.hold_spin,
            self.trans_spin,
            self.dedupe_combo,
            self.date_check,
            self.name_check,
            self.btn_browse,
        ):
            w.setEnabled(not self._busy)
        self.btn_analyze.setEnabled(bool(self.folder) and not self._busy)
        self.btn_generate.setEnabled(bool(self.photos) and not self._busy)

    def _reset_results(self) -> None:
        self.photos = []
        self.clusters = []
        self.ref_embeddings = []
        self.cluster_combo.blockSignals(True)
        self.cluster_combo.clear()
        self.cluster_combo.addItem("分析后选择人物", None)
        self.cluster_combo.blockSignals(False)
        self._thumb_timer.stop()
        self._thumb_queue.clear()
        self.list.clear()
        self._clear_preview()
        self.count_label.setText("尚未分析")
        self._last_removed = 0
        self.progress.setValue(0)

    def _show_help(self) -> None:
        QMessageBox.information(
            self,
            "使用说明",
            "1. 选择照片文件夹，点击“开始分析”。\n\n"
            "2. 参考照片模式：先选 1~5 张目标人物照片；\n"
            "   自动聚类模式：分析后从下拉框选择人物。\n\n"
            "3. 选择排序依据；去重粒度可选天/周/月/季/年，\n"
            "   同一时段只保留质量最高的一张（按清晰度、大小、正脸程度打分）。\n\n"
            "4. 画面范围默认“整张照片（face-movie 风格，叠加式）”；\n"
            "   也可以切换成“人脸特写”。视频效果固定为 face-movie 人脸形变。\n"
            "   “在视频中显示文件名”默认关闭，勾选后左上角显示这张照片的文件名。\n\n"
            "5. 过渡建议 1.0~1.5 秒、停留 0.2~0.8 秒，点击“生成视频”。\n"
            "   过渡越长，两张脸的重影持续越久，一般不要超过 2 秒。\n\n"
            "提示：再次打开或重新选择文件夹会自动读取历史记录；\n"
            "发现新照片时会提示增量分析。参考照片最好包含小时候和成年后的正脸；\n"
            "匹配阈值越低越宽松，聚类阈值越低越容易合并成一个人。",
        )

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            "关于",
            f"{config.APP_TITLE}\n\n"
            "从一堆照片里找出同一个人的成长轨迹，合成视频。\n"
            "人脸检测 YuNet · 特征 SFace · 68 点 LBF · ffmpeg",
        )

    def closeEvent(self, event) -> None:
        if self._busy:
            ans = QMessageBox.question(
                self,
                "正在处理",
                "任务还没有完成，确定要退出吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        self._save_settings()
        self._thumb_timer.stop()
        for worker in (self.analyze_worker, self.render_worker, self.ref_worker):
            if worker is not None and worker.isRunning():
                if hasattr(worker, "cancel"):
                    worker.cancel()
                worker.wait(5000)
        event.accept()
