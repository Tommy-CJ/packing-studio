import json
from collections import Counter
from math import prod
from pathlib import Path
from time import monotonic

from PySide6.QtCore import QSettings, QSignalBlocker, QSize, Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractSpinBox, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
    QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow,
    QMenu, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter,
    QStackedWidget, QTabBar, QToolButton, QVBoxLayout, QWidget, QWidgetAction,
)

from .appearance import STYLE, icon
from .camera_preview import CameraPreview
from .container_plan import CONTAINERS, carton_from_plan, load_cartons, save_cartons
from .models import load_items, trash_item
from .viewport import Viewport
from .wifi_link import phone_address
from .workers import LIVE_SOURCES, ContainerWorker, PlanningWorker, ScanWorker


def label(text, role=None):
    widget = QLabel(text)
    if role:
        widget.setProperty('role', role)
    return widget


def wrapped(text, role=None):
    widget = label(text, role)
    widget.setWordWrap(True)
    return widget


def button(text, handler, primary=False):
    widget = QPushButton(text)
    widget.clicked.connect(handler)
    if primary:
        widget.setProperty('primary', True)
    return widget


def panel(name=None):
    frame = QFrame()
    frame.setProperty('panel', True)
    if name:
        frame.setObjectName(name)
    return frame


def task_page(title):
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(14, 15, 14, 14)
    layout.setSpacing(12)
    layout.addWidget(label(title, 'heading'))
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    settings = QWidget()
    settings.setObjectName('taskFields')
    fields = QVBoxLayout(settings)
    fields.setContentsMargins(0, 1, 0, 1)
    fields.setSpacing(9)
    scroll.setWidget(settings)
    layout.addWidget(scroll, 1)
    actions = QVBoxLayout()
    actions.setSpacing(7)
    layout.addLayout(actions)
    return page, fields, actions


def task_feedback(layout, text, progress_name):
    frame = panel('feedback')
    feedback = QVBoxLayout(frame)
    feedback.setContentsMargins(10, 9, 10, 9)
    feedback.setSpacing(5)
    message = wrapped(text, 'hint')
    message.setTextFormat(Qt.TextFormat.PlainText)
    feedback.addWidget(message)
    progress = progress_widgets(feedback, progress_name)
    layout.addWidget(frame)
    return message, progress


def spinner(value, minimum, maximum):
    widget = QSpinBox()
    widget.setRange(minimum, maximum)
    widget.setValue(value)
    widget.setSingleStep(10)
    widget.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
    widget.setSuffix(' mm')
    return widget


def collision_spinner(value, name):
    widget = QDoubleSpinBox()
    widget.setRange(0., 100.)
    widget.setSingleStep(0.5)
    widget.setSuffix(' %')
    widget.setValue(value)
    widget.setAccessibleName(name)
    return widget


def progress_widgets(layout, name):
    caption = wrapped('', 'hint')
    bar = QProgressBar()
    bar.setAccessibleName(name)
    bar.setTextVisible(False)
    for widget in (caption, bar):
        layout.addWidget(widget)
        widget.hide()
    return caption, bar


def show_progress(widgets, percent, message):
    caption, bar = widgets
    caption.setText(message)
    bar.setRange(0, 0 if percent < 0 else 100)
    if percent >= 0:
        bar.setValue(percent)
    caption.show()
    bar.show()


def finish_progress(widgets):
    if widgets[1].value() != 100:
        hide_progress(widgets)


def hide_progress(widgets):
    for widget in widgets:
        widget.hide()


def step_button(symbol, description, handler):
    step = button(symbol, handler)
    step.setFixedWidth(25)
    step.setProperty('stepper', True)
    step.setAccessibleName(description)
    step.setAutoRepeat(True)
    return step


def stepped_field(editor, caption):
    editor.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
    editor.setAccessibleName(caption)
    field = QWidget()
    field.setFocusProxy(editor)
    layout = QHBoxLayout(field)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)
    decrease = step_button('−', f'减小{caption}', editor.stepDown)
    increase = step_button('+', f'增大{caption}', editor.stepUp)
    layout.addWidget(decrease)
    layout.addWidget(editor, 1)
    layout.addWidget(increase)

    def update_steps(value):
        decrease.setEnabled(value > editor.minimum())
        increase.setEnabled(value < editor.maximum())

    editor.valueChanged.connect(update_steps)
    update_steps(editor.value())
    return field


def quantity_row(list_widget, text, quantity, maximum, changed):
    row = QListWidgetItem(list_widget)
    widget = QWidget()
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(5, 0, 2, 0)
    layout.setSpacing(4)
    caption = wrapped(text)
    caption.setTextFormat(Qt.TextFormat.PlainText)
    caption.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    caption.setToolTip(text)
    layout.addWidget(caption, 1)
    count = QSpinBox()
    count.setRange(0, maximum)
    count.setValue(quantity)
    count.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
    count.setAlignment(Qt.AlignmentFlag.AlignCenter)
    count.setFixedWidth(52)
    count.setProperty('stepper', True)
    count.setAccessibleName(text)
    count.valueChanged.connect(changed)
    layout.addWidget(step_button('−', f'减少数量 · {text}', count.stepDown))
    layout.addWidget(count)
    layout.addWidget(step_button('+', f'增加数量 · {text}', count.stepUp))
    row.setSizeHint(QSize(0, 55 if '\n' in text else 39))
    list_widget.setItemWidget(row, widget)


def toggle_section(button, section, checked):
    section.setVisible(checked)
    button.setText('建模设置  ⌄' if checked else '建模设置  ›')


class PackingWindow(QMainWindow):
    def __init__(self, data_dir):
        super().__init__()
        self.data_dir = data_dir
        self.items, failed = load_items(data_dir)
        try:
            self.cartons = load_cartons(data_dir)
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.cartons, self.carton_error = [], str(error)
        else:
            self.carton_error = None
        self.item_quantities = {item.key: 1 for item in self.items}
        self.settings = QSettings(str(data_dir / '.packing-settings.ini'), QSettings.Format.IniFormat)
        self.collision_percent = self.settings.value('collision/global', 0., type=float)
        self.collision_overrides = self.settings.value('collision/items', {})
        self.carton_quantities = {carton.key: 1 for carton in self.cartons}
        self.scanner = None
        self.planner = None
        self.plan = None
        self.container_plan = None
        self.camera_sequence = 0
        self.camera_image = None
        self.camera_capture = None
        self.target_phase = False
        self.offline_phase = False
        self.frozen_capture = None
        self.target_request = 0
        self.overlay_image = None
        self.overlay_updated = 0.
        self.displayed_frames = 0
        self.last_rate_update = 0.
        self.surface_faces = 0
        self.setWindowTitle('异形货物装箱工作台')
        self.setWindowIcon(icon('box', 'white', 36, '#0a70ed'))
        self.setMinimumSize(960, 620)
        self.resize(1440, 820)
        self.setStyleSheet(STYLE)
        self.build()
        self.refresh_items()
        self.refresh_cartons()
        self.sync_controls()
        if failed:
            self.statusBar().showMessage(f'{len(failed)} 条货物记录读取失败', 10000)

    def build(self):
        content = QWidget()
        content.setObjectName('workspace')
        self.setCentralWidget(content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QFrame()
        header.setObjectName('header')
        header_layout = QGridLayout(header)
        header_layout.setContentsMargins(20, 12, 20, 12)
        header_layout.setColumnStretch(0, 1)
        header_layout.setColumnStretch(2, 1)
        brand = QHBoxLayout()
        brand.setSpacing(10)
        mark = QLabel()
        mark.setPixmap(self.windowIcon().pixmap(QSize(36, 36), self.devicePixelRatioF()))
        brand.addWidget(mark)
        brand.addWidget(label('装箱工作台', 'title'))
        brand.addStretch()
        header_layout.addLayout(brand, 0, 0)
        self.tabs = QTabBar()
        self.tabs.setAccessibleName('工作流程')
        self.tabs.setDrawBase(False)
        self.tabs.setExpanding(False)
        self.tabs.setIconSize(QSize(17, 17))
        for symbol, title in (('scan', '扫描'), ('box', '装箱'), ('container', '集装箱')):
            self.tabs.addTab(icon(symbol), title)
        header_layout.addWidget(self.tabs, 0, 1, Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(header)

        workspace = QHBoxLayout()
        workspace.setContentsMargins(16, 14, 16, 14)
        workspace.setSpacing(12)
        layout.addLayout(workspace, 1)

        library = panel()
        library.setFixedWidth(180)
        library_layout = QVBoxLayout(library)
        library_layout.setContentsMargins(12, 14, 12, 12)
        library_layout.setSpacing(10)
        library_header = QHBoxLayout()
        library_header.addWidget(label('货物库', 'heading'), 1)
        self.item_count = label('0', 'count')
        self.item_count.setAccessibleName('货物总数')
        library_header.addWidget(self.item_count)
        library_layout.addLayout(library_header)
        self.item_list = QListWidget()
        self.item_list.setObjectName('library')
        self.item_list.setAccessibleName('货物库')
        self.item_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.item_list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.item_list.currentRowChanged.connect(self.select_item)
        library_layout.addWidget(self.item_list, 1)
        self.item_size = wrapped('', 'hint')
        self.item_size.setTextFormat(Qt.TextFormat.PlainText)
        details = panel('feedback')
        detail_layout = QVBoxLayout(details)
        detail_layout.setContentsMargins(9, 8, 9, 8)
        detail_layout.addWidget(self.item_size)
        library_layout.addWidget(details)
        self.delete_item_button = button('删除货物', self.delete_item)
        self.delete_item_button.setProperty('destructive', True)
        library_layout.addWidget(self.delete_item_button)
        workspace.addWidget(library)

        self.split = QSplitter(Qt.Orientation.Horizontal)
        self.camera_panel = panel()
        camera_layout = QVBoxLayout(self.camera_panel)
        camera_layout.setContentsMargins(10, 9, 10, 9)
        camera_header = QHBoxLayout()
        camera_header.addWidget(label('相机画面', 'section'), 1)
        self.show_overlay = button('网格叠加', self.change_preview_mode)
        self.show_overlay.setCheckable(True)
        self.show_overlay.setChecked(True)
        self.show_overlay.setToolTip('在生成网格的同一相机帧上显示目标表面')
        camera_header.addWidget(self.show_overlay)
        camera_layout.addLayout(camera_header)
        self.camera_view = CameraPreview()
        self.camera_view.picked.connect(self.pick_target)
        self.camera_view.extended.connect(self.extend_target)
        self.camera_view.reduced.connect(lambda position: self.submit_target(position, edit='remove'))
        self.camera_view.boxed.connect(self.submit_target)
        self.camera_view.selection_started.connect(self.freeze_target_frame)
        camera_layout.addWidget(self.camera_view, 1)
        self.target_controls = QWidget()
        target_row = QHBoxLayout(self.target_controls)
        target_row.setContentsMargins(0, 0, 0, 0)
        self.confirm_target_button = button('确认目标', self.confirm_target, primary=True)
        self.refresh_target_button = button('换一帧', self.refresh_target)
        self.camera_view.setToolTip('Shift 点击补选，Ctrl 点击或拖框减选。')
        target_row.addWidget(self.confirm_target_button)
        target_row.addWidget(self.refresh_target_button)
        camera_layout.addWidget(self.target_controls)
        self.target_controls.hide()
        self.camera_rate = label('等待视频流', 'hint')
        camera_layout.addWidget(self.camera_rate)
        self.split.addWidget(self.camera_panel)
        self.camera_panel.hide()

        view_panel = panel()
        view_layout = QVBoxLayout(view_panel)
        view_layout.setContentsMargins(10, 9, 10, 9)
        view_layout.setSpacing(8)
        view_header = QHBoxLayout()
        view_header.setSpacing(6)
        self.view_title = label('3D 预览', 'section')
        view_header.addWidget(self.view_title, 1)
        self.view_settings = QToolButton()
        self.view_settings.setText('显示')
        self.view_settings.setAccessibleName('视图显示设置')
        self.view_settings.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.view_settings)
        self.view_settings.setMenu(menu)
        settings_action = QWidgetAction(menu)
        model_controls = QWidget()
        point_controls = QFormLayout(model_controls)
        point_controls.setContentsMargins(12, 10, 12, 10)
        self.point_size = QSpinBox()
        self.point_size.setRange(1, 14)
        self.point_size.setValue(4)
        self.point_size.setSuffix(' px')
        self.point_density = QSpinBox()
        self.point_density.setRange(5, 100)
        self.point_density.setSingleStep(5)
        self.point_density.setValue(100)
        self.point_density.setSuffix('%')
        self.point_shape = QComboBox()
        self.point_shape.addItem('圆点', True)
        self.point_shape.addItem('方点', False)
        self.model_mode = QComboBox()
        self.model_mode.addItem('实测贴图', 'observed')
        self.model_mode.addItem('闭合网格', 'model')
        self.model_mode.addItem('点云', 'points')
        point_controls.addRow('模型显示', self.model_mode)
        point_controls.addRow('点大小', stepped_field(self.point_size, '点大小'))
        point_controls.addRow('显示密度', stepped_field(self.point_density, '显示密度'))
        point_controls.addRow('点形状', self.point_shape)
        settings_action.setDefaultWidget(model_controls)
        menu.addAction(settings_action)
        view_header.addWidget(self.view_settings)
        self.fit_button = button('', lambda: self.view.fit())
        self.fit_button.setIcon(icon('fit'))
        self.fit_button.setAccessibleName('适应视图')
        self.fit_button.setToolTip('适应视图')
        view_header.addWidget(self.fit_button)
        view_layout.addLayout(view_header)
        view_frame = panel('viewerFrame')
        stage_layout = QVBoxLayout(view_frame)
        stage_layout.setContentsMargins(1, 1, 1, 1)
        self.stage = QStackedWidget()
        stage_layout.addWidget(self.stage)
        self.view = Viewport(self.stage)
        self.stage.addWidget(self.view)
        self.empty_stage = QWidget()
        empty_layout = QVBoxLayout(self.empty_stage)
        empty_layout.setSpacing(7)
        empty_layout.addStretch()
        empty_icon = QLabel()
        empty_icon.setPixmap(icon('scan', '#1764bd', 54, '#deebfb').pixmap(QSize(54, 54), self.devicePixelRatioF()))
        empty_layout.addWidget(empty_icon, 0, Qt.AlignmentFlag.AlignHCenter)
        empty_layout.addWidget(label('暂无货物预览', 'heading'), 0, Qt.AlignmentFlag.AlignHCenter)
        empty_caption = wrapped('开始扫描后，生成的模型会显示在这里。', 'hint')
        empty_caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(empty_caption)
        empty_layout.addStretch()
        self.stage.addWidget(self.empty_stage)
        for control in (self.point_size, self.point_density):
            control.valueChanged.connect(self.update_point_style)
        self.point_shape.currentIndexChanged.connect(self.update_point_style)
        self.model_mode.currentIndexChanged.connect(self.change_model_mode)
        view_layout.addWidget(view_frame, 1)
        self.view_hint = wrapped('拖动旋转 · 滚轮缩放', 'hint')
        self.view_hint.setContentsMargins(4, 0, 4, 2)
        view_layout.addWidget(self.view_hint)
        self.split.addWidget(view_panel)
        self.split.setStretchFactor(0, 1)
        self.split.setStretchFactor(1, 2)
        self.split.setChildrenCollapsible(False)
        workspace.addWidget(self.split, 1)

        inspector = panel()
        inspector.setFixedWidth(304)
        inspector_layout = QVBoxLayout(inspector)
        inspector_layout.setContentsMargins(0, 0, 0, 0)
        self.task = QStackedWidget()
        self.task.addWidget(self.build_scan_tab())
        self.task.addWidget(self.build_plan_tab())
        self.task.addWidget(self.build_container_tab())
        inspector_layout.addWidget(self.task)
        self.tabs.currentChanged.connect(self.change_tab)
        workspace.addWidget(inspector)

        self.camera_timer = QTimer(self)
        self.camera_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.camera_timer.setInterval(16)
        self.camera_timer.timeout.connect(self.paint_camera)

    def build_scan_tab(self):
        page, fields, actions = task_page('扫描货物')
        self.source = QComboBox()
        self.source.addItem('iPhone 实拍 · Record3D USB', 'phone')
        self.source.addItem('iPhone 实拍 · Record3D Wi-Fi', 'wifi')
        self.source.addItem('模拟示例 · L 形货物', 'L')
        self.source.addItem('模拟示例 · 小货物', 'small')
        self.source.addItem('回放所选货物的扫描', 'replay')
        self.source.currentIndexChanged.connect(self.source_changed)
        self.wifi_address = QLineEdit()
        self.wifi_address.setPlaceholderText('例如 192.168.1.100')
        self.wifi_address.textChanged.connect(self.sync_controls)
        self.item_name = QLineEdit()
        self.item_name.setPlaceholderText('例如 蓝色 L 形件')
        self.item_name.setMaxLength(50)
        self.capture_width = spinner(480, 160, 1500)
        self.fusion_voxel = QDoubleSpinBox()
        self.fusion_voxel.setRange(3., 12.)
        self.fusion_voxel.setDecimals(1)
        self.fusion_voxel.setSingleStep(.5)
        self.fusion_voxel.setValue(3.0)
        self.fusion_voxel.setSuffix(' mm')
        self.fusion_voxel_field = stepped_field(self.fusion_voxel, '融合体素')
        self.consistency = QComboBox()
        self.consistency.addItem('保留细节 · 1 帧', 1)
        self.consistency.addItem('平衡 · 2 帧', 2)
        self.consistency.addItem('严格 · 3 帧', 3)
        self.consistency.setCurrentIndex(1)
        self.offline_quality = QComboBox()
        self.offline_quality.addItem('快速 · 最多 48 帧', 48)
        self.offline_quality.addItem('均衡 · 最多 80 帧', 80)
        self.offline_quality.addItem('完整 · 全部关键帧', 0)
        self.offline_quality.setCurrentIndex(1)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        form.setVerticalSpacing(7)
        form.addRow('采集来源', self.source)
        form.addRow('手机地址', self.wifi_address)
        form.setRowVisible(self.wifi_address, False)
        self.scan_form = form
        form.addRow('货物名称', self.item_name)
        fields.addLayout(form)
        advanced = QWidget()
        parameters = QFormLayout(advanced)
        parameters.setContentsMargins(0, 0, 0, 0)
        parameters.setVerticalSpacing(7)
        parameters.addRow('取景宽度', self.capture_width)
        parameters.addRow('融合体素', self.fusion_voxel_field)
        parameters.addRow('深度一致性', self.consistency)
        parameters.addRow('建模质量', self.offline_quality)
        disclosure = button('建模设置  ›', lambda checked: toggle_section(disclosure, advanced, checked))
        disclosure.setCheckable(True)
        fields.addWidget(disclosure)
        fields.addWidget(advanced)
        advanced.hide()
        fields.addStretch()
        self.capture_button = button('连接并开始扫描', self.start_scan, primary=True)
        self.finish_button = button('完成扫描并保存', self.finish_scan, primary=True)
        self.cancel_button = button('取消扫描', self.cancel_scan)
        self.scan_status, self.scan_progress = task_feedback(
            actions, '将货物放在平整桌面，在相机画面中选中它，再绕拍侧面和顶部。', '建模进度',
        )
        for control in (self.capture_button, self.finish_button, self.cancel_button):
            actions.addWidget(control)
        return page

    def build_plan_tab(self):
        page, fields, actions = task_page('装箱规划')
        fields.addWidget(label('容器内尺寸（mm）', 'section'))
        self.dimensions = [spinner(value, 10, 2500) for value in (260, 230, 180)]
        form = QGridLayout()
        form.setVerticalSpacing(5)
        for column, (title, widget) in enumerate(zip(('长 X', '宽 Y', '高 Z'), self.dimensions)):
            widget.setSuffix('')
            widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            caption = label(title, 'hint')
            caption.setBuddy(widget)
            widget.setAccessibleName(title)
            form.addWidget(caption, 0, column)
            form.addWidget(widget, 1, column)
            form.setColumnStretch(column, 1)
            widget.valueChanged.connect(self.container_changed)
        fields.addLayout(form)
        fields.addSpacing(5)
        self.collision_button = button('', self.edit_collision_tolerance)
        self.update_collision_caption()
        fields.addWidget(self.collision_button)
        fields.addWidget(label('货物数量', 'section'))
        fields.addWidget(label('数量设为 0 可跳过该货物', 'hint'))
        self.plan_quantities = QListWidget()
        self.plan_quantities.setAccessibleName('货物数量')
        self.plan_quantities.setMinimumHeight(144)
        self.plan_quantities.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        self.plan_quantities.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        fields.addWidget(self.plan_quantities, 2)
        self.plan_items = QListWidget()
        self.plan_items.setAccessibleName('装箱结果明细')
        self.plan_items.setMinimumHeight(62)
        self.plan_items.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        self.plan_results_heading = label('结果明细', 'section')
        fields.addWidget(self.plan_results_heading)
        fields.addWidget(self.plan_items, 1)
        self.plan_button = button('计算装箱方案', self.start_plan, primary=True)
        self.auto_box_button = button('自动生成最小箱子', self.start_auto_plan)
        self.export_button = button('导出 JSON', self.export_plan)
        self.play_plan_button = button('播放装入动画', self.view.play_loading)
        self.save_carton_button = button('保存为装柜箱型', self.save_current_carton)
        self.plan_status, self.plan_progress = task_feedback(actions, '设置箱体尺寸与货物数量。', '装箱规划进度')
        actions.addWidget(self.plan_button)
        actions.addWidget(self.auto_box_button)
        actions.addWidget(self.play_plan_button)
        result_actions = QHBoxLayout()
        result_actions.addWidget(self.save_carton_button)
        result_actions.addWidget(self.export_button)
        actions.addLayout(result_actions)
        return page

    def build_container_tab(self):
        page, fields, actions = task_page('装柜规划')
        fields.addWidget(label('标准集装箱', 'section'))
        self.container_model = QComboBox()
        self.container_model.setAccessibleName('标准集装箱型号')
        for code, (name, _) in CONTAINERS.items():
            self.container_model.addItem(f'{code} · {name}', code)
        self.container_model.currentIndexChanged.connect(self.invalidate_container)
        fields.addWidget(self.container_model)
        self.container_size = wrapped('', 'hint')
        fields.addWidget(self.container_size)
        fields.addSpacing(5)
        fields.addWidget(label('打包箱数量', 'section'))
        fields.addWidget(label('数量设为 0 可跳过该箱型', 'hint'))
        self.carton_list = QListWidget()
        self.carton_list.setAccessibleName('打包箱数量')
        self.carton_list.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        self.carton_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        fields.addWidget(self.carton_list)
        self.container_button = button('计算装柜方案', self.compute_container, primary=True)
        self.play_container_button = button('播放装柜动画', self.play_container)
        self.export_container_button = button('导出 JSON', self.export_container)
        self.inspect_carton = QSpinBox()
        self.inspect_carton.setRange(0, 0)
        self.inspect_carton.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.inspect_carton.setSpecialValueText('全部打包箱')
        self.inspect_carton.valueChanged.connect(self.inspect_container)
        self.inspect_caption = label('查看箱内货物', 'section')
        self.inspect_caption.setBuddy(self.inspect_carton)
        self.inspect_carton.setAccessibleName('查看箱内货物')
        fields.addWidget(self.inspect_caption)
        self.inspect_controls = QWidget()
        inspect_layout = QHBoxLayout(self.inspect_controls)
        inspect_layout.setContentsMargins(0, 0, 0, 0)
        inspect_layout.addWidget(step_button('‹', '上一箱', self.inspect_carton.stepDown))
        inspect_layout.addWidget(self.inspect_carton, 1)
        inspect_layout.addWidget(step_button('›', '下一箱', self.inspect_carton.stepUp))
        fields.addWidget(self.inspect_controls)
        self.container_results = QListWidget()
        self.container_results.setAccessibleName('装柜结果明细')
        self.container_results.setMinimumHeight(62)
        self.container_results.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        self.container_results_heading = label('结果明细', 'section')
        fields.addWidget(self.container_results_heading)
        fields.addWidget(self.container_results)
        fields.addStretch()
        self.container_status, self.container_progress = task_feedback(
            actions, '在装箱页保存一个打包箱后，即可装柜。', '装柜规划进度',
        )
        actions.addWidget(self.container_button)
        result_actions = QHBoxLayout()
        result_actions.addWidget(self.play_container_button)
        result_actions.addWidget(self.export_container_button)
        actions.addLayout(result_actions)
        return page

    def refresh_items(self, selection=None):
        self.item_list.blockSignals(True)
        self.item_list.clear()
        for item in self.items:
            name = f'{item.name} · 需重建' if item.needs_rebuild else item.name
            row = QListWidgetItem(icon('box'), name)
            row.setToolTip(name)
            self.item_list.addItem(row)
        if self.items:
            self.item_list.setCurrentRow(len(self.items) - 1 if selection is None else min(selection, len(self.items) - 1))
        self.item_list.blockSignals(False)
        self.item_count.setText(str(len(self.items)))
        self.plan_quantities.clear()
        for item in self.items:
            if not item.needs_rebuild:
                count = self.item_quantities.setdefault(item.key, 1)
                quantity_row(self.plan_quantities, item.name, count, 999,
                             lambda value, key=item.key: self.change_quantity(key, value))
        self.update_collision_caption()
        self.select_item(self.item_list.currentRow())

    def change_quantity(self, key, value):
        self.item_quantities[key] = value
        self.container_changed()

    def update_collision_caption(self):
        count = sum(item.key in self.collision_overrides for item in self.items if not item.needs_rebuild)
        caption = f'碰撞阈值 · 全局 {self.collision_percent:g}%'
        self.collision_button.setText(caption + (f' · {count} 种单独设置' if count else ''))

    def edit_collision_tolerance(self):
        dialog = QDialog(self)
        dialog.setWindowTitle('装箱碰撞阈值')
        dialog.resize(530, 450)
        layout = QVBoxLayout(dialog)
        layout.addWidget(wrapped('按较小货物的占用体素数计算重叠比例，两件之间取较大的阈值。'
                                 '两件均为 0% 时禁止重叠。箱壁始终按原尺寸检查。', 'hint'))
        global_form = QFormLayout()
        global_percent = collision_spinner(self.collision_percent, '全局碰撞阈值')
        global_form.addRow('全局碰撞阈值', global_percent)
        layout.addLayout(global_form)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        overrides = QWidget()
        form = QFormLayout(overrides)
        editors = {}
        for item in self.items:
            if item.needs_rebuild:
                continue
            inherited = item.key not in self.collision_overrides
            follow_global = QCheckBox('跟随全局')
            follow_global.setAccessibleName(f'{item.name} 跟随全局阈值')
            follow_global.setChecked(inherited)
            percent = collision_spinner(self.collision_overrides.get(item.key, self.collision_percent),
                                        f'{item.name} 碰撞阈值')
            percent.setEnabled(not inherited)
            follow_global.toggled.connect(percent.setDisabled)
            follow_global.toggled.connect(
                lambda checked, editor=percent: editor.setValue(global_percent.value()) if checked else None,
            )
            global_percent.valueChanged.connect(
                lambda value, follow=follow_global, editor=percent: editor.setValue(value) if follow.isChecked() else None,
            )
            row = QHBoxLayout()
            row.addWidget(follow_global)
            row.addWidget(percent)
            name = wrapped(item.name)
            name.setTextFormat(Qt.TextFormat.PlainText)
            form.addRow(name, row)
            editors[item.key] = follow_global, percent
        if not editors:
            form.addRow(label('添加货物后可设置单件阈值。', 'hint'))
        scroll.setWidget(overrides)
        layout.addWidget(scroll, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        percent = global_percent.value()
        new_overrides = {key: value for key, value in self.collision_overrides.items() if key not in editors}
        new_overrides.update((key, editor.value()) for key, (follow, editor) in editors.items() if not follow.isChecked())
        if (percent, new_overrides) == (self.collision_percent, self.collision_overrides):
            return
        self.collision_percent, self.collision_overrides = percent, new_overrides
        self.settings.setValue('collision/global', percent)
        self.settings.setValue('collision/items', new_overrides)
        self.settings.sync()
        self.update_collision_caption()
        self.container_changed()

    def refresh_cartons(self):
        self.carton_list.clear()
        self.carton_list.setFixedHeight(max(68, min(4, len(self.cartons)) * 57 + 12))
        for carton in self.cartons:
            name = f'{carton.name}\n{" × ".join(map(str, carton.box_mm))} mm'
            quantity_row(self.carton_list, name, self.carton_quantities[carton.key], 10000,
                         lambda value, key=carton.key: self.change_carton_quantity(key, value))
        self.invalidate_container()

    def change_carton_quantity(self, key, value):
        self.carton_quantities[key] = value
        self.invalidate_container()

    def select_item(self, row):
        item = self.items[row] if row >= 0 else None
        if item is not None:
            size = ('需要回放重建' if item.needs_rebuild else
                    '货物尺寸\n' + ' × '.join(map(str, item.size_mm)) + ' mm')
            self.item_size.setText(size)
            if not self.scanner and self.tabs.currentIndex() == 0:
                try:
                    self.stage.setCurrentWidget(self.view)
                    self.view.show_item(item)
                except ValueError as error:
                    self.stage.setCurrentWidget(self.empty_stage)
                    self.scan_status.setText(str(error))
        else:
            self.item_size.setText('完成扫描后，货物会出现在这里。')
            if self.tabs.currentIndex() == 0 and not self.scanner:
                self.view.reset_scene()
                self.stage.setCurrentWidget(self.empty_stage)
                self.view.render()
        self.sync_controls()

    def delete_item(self):
        row = self.item_list.currentRow()
        item = self.current_item()
        if item is None or self.scanner is not None or self.planner is not None:
            return
        dialog = QMessageBox(self)
        dialog.setWindowTitle('删除货物')
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setText(f'将「{item.name}」及其扫描移到项目回收目录？')
        delete = dialog.addButton('删除货物', QMessageBox.ButtonRole.DestructiveRole)
        cancel = dialog.addButton('取消', QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(cancel)
        dialog.exec()
        if dialog.clickedButton() != delete:
            return
        try:
            trash_item(self.data_dir, item)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, '删除失败', str(error))
            return
        self.items.pop(row)
        self.refresh_items(row)
        self.invalidate_plan()
        if self.tabs.currentIndex() == 1:
            self.view.show_box(self.box_mm())
        self.statusBar().showMessage('货物已移到项目回收目录。', 5000)

    def current_item(self):
        row = self.item_list.currentRow()
        return self.items[row] if row >= 0 else None

    def packing_items(self):
        return [item for item in self.items if not item.needs_rebuild
                for _ in range(self.item_quantities.get(item.key, 0))]

    def container_lots(self):
        return [(carton, count) for carton in self.cartons if (count := self.carton_quantities.get(carton.key, 0))]

    def source_changed(self):
        source = self.source.currentData()
        self.capture_button.setText({
            'phone': '连接并开始扫描', 'wifi': '无线连接并扫描',
            'L': '扫描示例', 'small': '扫描示例', 'replay': '开始回放',
        }[source])
        self.scan_form.setRowVisible(self.wifi_address, source == 'wifi')
        if source in ('L', 'small'):
            self.capture_width.setValue(480 if source == 'L' else 300)
        elif source == 'replay' and self.current_item() is not None:
            metadata = json.loads((self.current_item().folder / 'item.json').read_text(encoding='utf-8'))
            self.capture_width.setValue(round(metadata.get('capture_width', .48) * 1000))
        self.sync_controls()

    def sync_controls(self):
        scanning, planning = self.scanner is not None, self.planner is not None
        busy = scanning or planning
        self.tabs.setEnabled(not busy)
        self.item_list.setEnabled(not busy)
        for control in (
            self.source, self.wifi_address, self.item_name, self.capture_width, self.fusion_voxel_field,
            self.consistency, self.offline_quality, *self.dimensions,
        ):
            control.setEnabled(not busy)
        item = self.current_item()
        self.delete_item_button.setEnabled(not busy and item is not None)
        can_replay = item is not None and (item.folder / 'frames').is_dir()
        source = self.source.currentData()
        available = (source != 'replay' or can_replay) and (source != 'wifi' or self.wifi_address.text().strip())
        self.capture_button.setEnabled(not busy and bool(available))
        self.capture_button.setVisible(not scanning)
        capturing = scanning and not self.scanner.stop.is_set()
        self.finish_button.setEnabled(capturing and not self.target_phase)
        self.finish_button.setVisible(capturing)
        self.cancel_button.setEnabled(capturing or (scanning and self.offline_phase and not self.scanner.cancel.is_set()))
        self.cancel_button.setText('取消建模' if self.offline_phase else '取消扫描')
        self.cancel_button.setVisible(scanning)
        has_scene = self.stage.currentWidget() is self.view
        self.fit_button.setEnabled(has_scene)
        self.view_settings.setVisible(not scanning)
        self.view_settings.setEnabled(has_scene)
        self.model_mode.setEnabled(self.tabs.currentIndex() == 0)
        can_plan = bool(self.packing_items()) and not busy
        self.plan_button.setEnabled(can_plan)
        self.auto_box_button.setEnabled(can_plan)
        self.collision_button.setEnabled(not busy)
        self.export_button.setEnabled(self.plan is not None and not busy)
        self.export_button.setVisible(self.plan is not None)
        self.plan_results_heading.setVisible(self.plan is not None)
        self.plan_items.setVisible(self.plan is not None)
        packed = self.plan is not None and bool(self.plan.placed)
        self.play_plan_button.setEnabled(packed and not busy)
        self.play_plan_button.setVisible(packed)
        self.save_carton_button.setEnabled(packed and not busy and not self.carton_error)
        self.save_carton_button.setVisible(packed)
        self.plan_quantities.setEnabled(not busy)
        self.carton_list.setEnabled(not busy)
        self.container_model.setEnabled(not busy)
        self.container_button.setEnabled(bool(self.container_lots()) and not busy)
        self.export_container_button.setEnabled(self.container_plan is not None and not busy)
        self.export_container_button.setVisible(self.container_plan is not None)
        self.container_results_heading.setVisible(self.container_plan is not None)
        self.container_results.setVisible(self.container_plan is not None)
        loaded = self.container_plan is not None and bool(self.container_plan.placed)
        self.play_container_button.setEnabled(loaded and not busy)
        self.play_container_button.setVisible(loaded)
        self.inspect_controls.setEnabled(loaded and not busy)
        self.inspect_caption.setVisible(loaded)
        self.inspect_controls.setVisible(loaded)

    def change_tab(self, index):
        self.task.setCurrentIndex(index)
        self.camera_panel.setVisible(index == 0 and not self.camera_view.frame.isNull())
        self.view_title.setText(('3D 预览', '箱体预览', '集装箱预览')[index])
        self.view_hint.setText('拖动旋转 · 滚轮缩放')
        if index == 1:
            self.stage.setCurrentWidget(self.view)
            self.view.show_box(self.box_mm(), self.plan)
        elif index == 2:
            self.stage.setCurrentWidget(self.view)
            self.inspect_container()
        else:
            self.select_item(self.item_list.currentRow())
            return
        self.sync_controls()

    def box_mm(self):
        return tuple(control.value() for control in self.dimensions)

    def invalidate_plan(self):
        self.plan = None
        hide_progress(self.plan_progress)
        self.plan_items.clear()
        self.plan_status.setText('设置箱体尺寸与货物数量。' if self.plan_quantities.count()
                                 else '先在扫描页添加可装箱的货物。')
        self.sync_controls()

    def container_changed(self):
        self.invalidate_plan()
        if self.tabs.currentIndex() == 1:
            self.view.show_box(self.box_mm())

    def start_scan(self):
        source = self.source.currentData()
        item = self.current_item()
        if source == 'replay' and not item:
            return
        if source == 'wifi':
            try:
                phone_address(self.wifi_address.text())
            except ValueError as error:
                self.scan_status.setText(str(error))
                return
        default_name = {
            'L': '示例 L 形货物', 'small': '示例小货物',
            'phone': f'货物 {len(self.items) + 1}', 'wifi': f'货物 {len(self.items) + 1}',
        }
        fallback = f'{item.name}（回放）' if source == 'replay' else default_name[source]
        recording = item.folder / 'frames' if source == 'replay' else None
        width = self.capture_width.value() / 1000
        name = self.item_name.text().strip() or fallback
        self.stage.setCurrentWidget(self.view)
        self.view.reset_scene()
        self.camera_panel.show()
        self.split.setSizes([320, 540])
        self.camera_view.set_frame(None)
        self.camera_image = None
        self.camera_capture = None
        self.frozen_capture = None
        self.target_phase = source in LIVE_SOURCES or (source == 'replay' and item.source == 'phone')
        self.target_request += 1
        self.target_controls.setVisible(self.target_phase)
        self.confirm_target_button.setEnabled(False)
        self.refresh_target_button.setEnabled(False)
        self.camera_view.set_selectable(self.target_phase)
        self.overlay_image = None
        self.overlay_updated = 0.
        self.camera_sequence = 0
        self.displayed_frames = 0
        self.last_rate_update = monotonic()
        self.surface_faces = 0
        self.camera_rate.setText('等待视频流')
        self.view_title.setText('3D 重建')
        self.view_hint.setText('等待有效视角')
        self.scan_status.setText('正在连接手机…' if source in LIVE_SOURCES else '等待首帧…')
        show_progress(self.scan_progress, -1, '等待相机和目标')
        self.scanner = ScanWorker(
            source, self.data_dir, name, width, recording, item.source if item else 'phone', self,
            voxel_mm=self.fusion_voxel.value(), consistency=self.consistency.currentData(),
            wifi_address=self.wifi_address.text(),
            frame_limit=self.offline_quality.currentData(),
        )
        self.scanner.status.connect(self.scan_status.setText)
        self.scanner.preview.connect(self.render_scan)
        self.scanner.overlay_preview.connect(self.render_overlay)
        self.scanner.progress.connect(self.update_scan_progress)
        self.scanner.target_preview.connect(self.render_target)
        self.scanner.target_confirmed.connect(self.start_fusion)
        self.scanner.offline_started.connect(self.start_offline)
        self.scanner.saved.connect(self.saved_scan)
        self.scanner.failed.connect(self.scan_status.setText)
        self.scanner.finished.connect(self.scan_finished)
        self.scanner.start()
        self.camera_timer.start()
        self.sync_controls()

    def render_scan(self, vertices, triangles, message):
        if self.scanner is None or self.scanner.cancel.is_set():
            return
        self.view.update_scan_mesh(vertices, triangles)
        self.surface_faces = len(triangles)
        self.scan_status.setText(message)

    def update_scan_progress(self, percent, message):
        if self.scanner is not None and (not self.scanner.cancel.is_set() or percent == 100):
            show_progress(self.scan_progress, percent, message)

    def freeze_target_frame(self):
        if not self.target_phase or self.scanner is None or self.camera_capture is None:
            return
        if self.frozen_capture is None:
            self.frozen_capture = self.camera_capture
            self.scanner.warm_target(self.frozen_capture[1])
        _, frame = self.frozen_capture
        self.camera_view.set_frame(frame.camera_rgb if frame.camera_rgb is not None else frame.rgb)
        self.target_request += 1
        self.confirm_target_button.setEnabled(False)

    def pick_target(self, image_x, image_y):
        self.submit_target((image_x, image_y))

    def extend_target(self, image_x, image_y):
        self.submit_target((image_x, image_y), edit='add')

    def submit_target(self, position, edit=None):
        if not self.target_phase or self.scanner is None or self.frozen_capture is None:
            return
        sequence, frame = self.frozen_capture
        self.target_request += 1
        self.confirm_target_button.setEnabled(False)
        self.scan_status.setText('正在识别轮廓和桌面…')
        self.scanner.choose_target(self.target_request, sequence, frame, position, edit)

    def render_target(self, request, rgb, ready, message):
        if request != self.target_request or not self.target_phase:
            return
        self.camera_view.set_frame(rgb)
        self.camera_view.set_selectable(True)
        self.refresh_target_button.setEnabled(True)
        self.confirm_target_button.setEnabled(ready)
        self.scan_status.setText(message)

    def confirm_target(self):
        self.confirm_target_button.setEnabled(False)
        self.refresh_target_button.setEnabled(False)
        self.camera_view.set_selectable(False)
        self.scanner.confirm_target(self.target_request)

    def refresh_target(self):
        self.target_request += 1
        self.confirm_target_button.setEnabled(False)
        self.refresh_target_button.setEnabled(False)
        self.frozen_capture = None
        self.camera_capture = None
        self.camera_view.clear_selection()
        self.camera_view.set_frame(None)
        self.scanner.feed.discard_through(self.camera_sequence)
        self.scan_status.setText('请在左侧新画面拖框或点选物体。')

    def start_fusion(self):
        self.target_phase = False
        self.frozen_capture = None
        self.target_controls.hide()
        self.camera_view.set_selectable(False)
        self.change_preview_mode()
        self.sync_controls()

    def render_overlay(self, rgb, triangles):
        if self.scanner is None or self.scanner.cancel.is_set():
            return
        had_overlay = self.overlay_image is not None
        self.overlay_image = rgb if triangles else None
        self.overlay_updated = monotonic()
        if self.show_overlay.isChecked() and not self.target_phase:
            if triangles:
                self.camera_view.set_frame(rgb)
                self.displayed_frames += 1
            elif had_overlay:
                self.camera_view.set_frame(self.camera_image if self.camera_image is not None else rgb)

    def start_offline(self):
        self.offline_phase = True
        self.camera_timer.stop()
        self.view_hint.setText('正在完成建模')
        self.sync_controls()

    def change_preview_mode(self):
        if self.target_phase:
            return
        overlay = self.overlay_image if self.show_overlay.isChecked() else None
        self.camera_view.set_frame(self.camera_image if overlay is None else overlay)

    def paint_camera(self):
        if self.scanner is None:
            return
        live = self.scanner.source in LIVE_SOURCES
        sequence, frame, raw_fps, fusion_fps = self.scanner.feed.snapshot(live=live)
        now = monotonic()
        expired = self.overlay_image is not None and now - self.overlay_updated > .35 and not self.offline_phase
        if expired:
            self.overlay_image = None
        if frame is not None and (sequence != self.camera_sequence or expired):
            self.camera_sequence = sequence
            self.camera_image = frame.camera_rgb if frame.camera_rgb is not None else frame.rgb
            using_overlay = self.show_overlay.isChecked() and self.overlay_image is not None and not self.target_phase
            if not using_overlay and self.frozen_capture is None:
                self.camera_capture = sequence, frame
                self.refresh_target_button.setEnabled(self.target_phase)
                self.camera_view.set_frame(self.camera_image)
                self.displayed_frames += 1
        elapsed = now - self.last_rate_update
        if elapsed >= .5:
            source = {'phone': 'USB 回调', 'wifi': 'Wi-Fi 视频'}.get(self.scanner.source, '回放')
            self.camera_rate.setText(f'{source} {raw_fps:.0f} FPS · 画面 {self.displayed_frames / elapsed:.0f} FPS')
            self.view_hint.setText(f'网格跟踪 {fusion_fps:.1f} 帧/秒  ·  {self.surface_faces:,} 个三角面')
            self.last_rate_update = now
            self.displayed_frames = 0

    def update_point_style(self):
        self.view.set_point_style(self.point_size.value(), self.point_density.value(), self.point_shape.currentData())

    def change_model_mode(self):
        self.view.model_mode = self.model_mode.currentData()
        if self.scanner is None:
            self.change_tab(self.tabs.currentIndex())

    def finish_scan(self):
        self.scanner.stop.set()
        self.sync_controls()

    def cancel_scan(self):
        self.scanner.cancel.set()
        self.scanner.stop.set()
        self.scan_status.setText('建模已取消' if self.offline_phase else '扫描已取消')
        self.sync_controls()

    def saved_scan(self, item):
        self.items.append(item)
        self.invalidate_plan()
        self.item_name.clear()
        self.refresh_items()
        if (item.folder / 'model.obj').is_file():
            self.scan_status.setText(f'已保存「{item.name}」的实测贴图、闭合网格和占用体素。')
        elif (item.folder / 'observed.obj').is_file():
            self.scan_status.setText(f'已保存「{item.name}」的实测贴图和录像。补扫缺口后可重新生成闭合网格。')
        else:
            self.scan_status.setText(f'已保存「{item.name}」的彩色点云和录像。补扫缺口边缘后可重新生成闭合网格。')

    def scan_finished(self):
        self.paint_camera()
        self.camera_timer.stop()
        self.target_phase = False
        self.offline_phase = False
        self.frozen_capture = None
        self.target_controls.hide()
        self.camera_view.set_selectable(False)
        finish_progress(self.scan_progress)
        self.scanner.deleteLater()
        self.scanner = None
        self.camera_panel.setVisible(not self.camera_view.frame.isNull())
        self.view_title.setText('3D 预览')
        self.view_hint.setText('拖动旋转 · 滚轮缩放')
        self.select_item(self.item_list.currentRow())

    def start_plan(self):
        self.compute_plan(self.box_mm())

    def start_auto_plan(self):
        self.compute_plan(None)

    def compute_plan(self, box_mm):
        self.invalidate_plan()
        self.view.show_box(self.box_mm())
        status = '正在生成箱体并搜索三维摆放…' if box_mm is None else '正在搜索三维姿态和紧凑摆放位置…'
        self.plan_status.setText(status)
        show_progress(self.plan_progress, 0, '准备装箱规划')
        self.planner = PlanningWorker(self.packing_items(), box_mm, self,
                                      collision_percent=self.collision_percent,
                                      collision_overrides=self.collision_overrides)
        self.planner.result.connect(self.show_plan)
        self.planner.failed.connect(self.plan_status.setText)
        self.planner.progress.connect(self.update_plan_progress)
        self.planner.finished.connect(self.plan_finished)
        self.planner.start()
        self.sync_controls()

    def plan_finished(self):
        hide_progress(self.plan_progress)
        hide_progress(self.container_progress)
        self.planner.deleteLater()
        self.planner = None
        self.sync_controls()

    def update_plan_progress(self, percent, message):
        show_progress(self.plan_progress, percent, message)

    def update_container_progress(self, percent, message):
        show_progress(self.container_progress, percent, message)

    def show_plan(self, plan):
        try:
            self.view.show_box(plan.box_mm, plan)
        except ValueError as error:
            self.plan_status.setText(str(error))
            return
        for control, value in zip(self.dimensions, plan.box_mm):
            with QSignalBlocker(control):
                control.setMaximum(max(control.maximum(), value))
                control.setValue(value)
        self.plan = plan
        skipped = sum(item.needs_rebuild for item in self.items)
        summary = (
            f'已装入 {len(plan.placed)} / {len(plan.placed) + len(plan.unplaced)} 件 · 估算利用率 {plan.utilization:.1%}'
            f'\n{plan.grid_mm} mm 体素 · 已检查从箱口平移进入'
        )
        summary += f'\n箱体容积 {prod(plan.box_mm) / 1_000_000:.3f} L'
        overrides = dict(plan.collision_overrides)
        if any(overrides.get(p.item.key, plan.collision_percent) for p in plan.placed):
            summary += '\n已启用重叠容差 · 利用率按各件估算体积相加'
        if skipped:
            summary += f'\n{skipped} 件需要重建'
        self.plan_status.setText(summary)
        self.plan_items.clear()
        for status, names in (('已装入', (p.item.name for p in plan.placed)),
                              ('未装入', (item.name for item in plan.unplaced))):
            for name, count in Counter(names).items():
                self.plan_items.addItem(f'{status} · {name} × {count}')

    def export_plan(self):
        self.export_json(self.plan, 'packing-plan.json')

    def save_current_carton(self):
        dialog = QDialog(self)
        dialog.setWindowTitle('保存为装柜箱型')
        form = QFormLayout(dialog)
        name = QLineEdit(f'打包箱 {len(self.cartons) + 1}')
        name.setMaxLength(60)
        form.addRow('箱型名称', name)
        edges = [spinner(edge, edge, max(edge, 15000)) for edge in self.plan.box_mm]
        for caption, control in zip(('外长 X', '外宽 Y', '外高 Z'), edges):
            form.addRow(caption, control)
        form.addRow(wrapped('外尺寸默认等于规划箱尺寸。有箱壁时请填实测外尺寸。', 'hint'))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        carton = carton_from_plan(name.text().strip() or f'打包箱 {len(self.cartons) + 1}', self.plan,
                                  (edge.value() for edge in edges))
        try:
            save_cartons(self.data_dir, [*self.cartons, carton])
        except OSError as error:
            QMessageBox.warning(self, '保存失败', str(error))
            return
        self.cartons.append(carton)
        self.carton_quantities[carton.key] = 1
        self.refresh_cartons()
        self.tabs.setCurrentIndex(2)

    def container_dimensions(self):
        return CONTAINERS[self.container_model.currentData()][1]

    def invalidate_container(self):
        hide_progress(self.container_progress)
        self.container_plan = None
        self.container_results.clear()
        with QSignalBlocker(self.inspect_carton):
            self.inspect_carton.setRange(0, 0)
        self.container_size.setText('内尺寸  ' + ' × '.join(map(str, self.container_dimensions())) + ' mm')
        if self.carton_error:
            self.container_status.setText(f'打包箱记录读取失败\n{self.carton_error}')
        elif self.cartons:
            self.container_status.setText('设置箱数后计算装柜方案。')
        else:
            self.container_status.setText('在装箱页保存一个打包箱后，即可装柜。')
        if self.tabs.currentIndex() == 2:
            self.inspect_container()
        self.sync_controls()

    def inspect_container(self):
        self.view.show_container(self.container_dimensions(), self.container_plan,
                                 inspect=self.inspect_carton.value(), items=self.items)

    def compute_container(self):
        self.invalidate_container()
        self.container_status.setText('正在比较箱体朝向和堆叠方案…')
        show_progress(self.container_progress, 0, '准备装柜规划')
        self.planner = ContainerWorker(self.container_model.currentData(), self.container_lots(), self)
        self.planner.result.connect(self.show_container_plan)
        self.planner.failed.connect(self.container_status.setText)
        self.planner.progress.connect(self.update_container_progress)
        self.planner.finished.connect(self.plan_finished)
        self.planner.start()
        self.sync_controls()

    def show_container_plan(self, plan):
        self.container_plan = plan
        with QSignalBlocker(self.inspect_carton):
            self.inspect_carton.setRange(0, len(plan.placed))
        self.inspect_container()
        loaded = len(plan.placed)
        total = loaded + sum(count for _, count in plan.unplaced)
        self.container_status.setText(f'已装入 {loaded:,} / {total:,} 箱 · 内部容积利用率 {plan.utilization:.1%}')
        for name, count in Counter(p.carton.name for p in plan.placed).items():
            self.container_results.addItem(f'已装入 · {name} × {count:,}')
        for carton, count in plan.unplaced:
            self.container_results.addItem(f'未装入 · {carton.name} × {count:,}')

    def play_container(self):
        self.inspect_carton.setValue(0)
        self.view.play_loading()

    def export_container(self):
        self.export_json(self.container_plan, 'container-plan.json')

    def export_json(self, plan, filename):
        destination, _ = QFileDialog.getSaveFileName(self, '保存方案', filename, 'JSON (*.json)')
        if not destination:
            return
        try:
            Path(destination).write_text(json.dumps(plan.as_json(), ensure_ascii=False, indent=2), encoding='utf-8')
        except OSError as error:
            QMessageBox.warning(self, '保存失败', str(error))
        else:
            self.statusBar().showMessage('已导出装箱方案', 5000)

    def closeEvent(self, event):
        if self.scanner is not None:
            self.scanner.cancel.set()
            self.scanner.stop.set()
            if not self.scanner.wait(2500):
                event.ignore()
                return
        if self.planner is not None and not self.planner.wait(2500):
            event.ignore()
            return
        self.view.close()
        super().closeEvent(event)
