from __future__ import annotations

import random
import sys

import numpy as np
import torch
from medmnist import ChestMNIST
from PIL import Image
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from torchvision.transforms import Compose, Grayscale, Normalize, ToTensor

from .model import ChestResNet18
from .utils import get_model

LABELS = (
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural thickening",
    "Hernia",
)

APP_STYLE = """
QMainWindow, QWidget {
    background: #f7f4f1;
    color: #39434a;
    font-family: "Segoe UI";
    font-size: 14px;
}
QLabel#title { font-size: 26px; font-weight: 700; color: #435b64; }
QLabel#subtitle { color: #718087; font-size: 13px; }
QLabel { background: transparent; }
QFrame#card {
    background: #fffdfb;
    border: 1px solid #e8e1dc;
    border-radius: 16px;
}
QSplitter::handle:horizontal {
    background: #e8e1dc;
    width: 8px;
    margin: 8px 1px;
    border-radius: 4px;
}
QSplitter::handle:horizontal:hover { background: #b9d8cd; }
QLabel#predictionTitle { color: #718087; font-size: 12px; font-weight: 700; }
QLabel#predictionMain {
    background: #e8f1ed;
    color: #435b64;
    font-size: 19px;
    font-weight: 700;
    padding: 14px;
    border-radius: 12px;
}
QLabel#predictionDetails { color: #5b686e; }
QLabel#disclaimer { color: #8a817b; font-size: 11px; }
QLabel#predictionHint { color: #718087; font-size: 12px; }
QLabel#scoreLabel { color: #495960; font-size: 12px; font-weight: 600; }
QLabel#scoreValue { color: #64737a; font-size: 12px; }
QProgressBar {
    background: #f0eeeb;
    border: none;
    border-radius: 4px;
    min-height: 8px;
    max-height: 8px;
    text-align: center;
}
QProgressBar::chunk { background: #9bc8b8; border-radius: 4px; }
QPushButton {
    background: #dcebe6;
    border: 1px solid #c8ddd6;
    border-radius: 10px;
    padding: 10px 18px;
    color: #405c55;
    font-weight: 600;
}
QPushButton:hover { background: #cfe2da; }
QPushButton:disabled { background: #ece9e6; color: #aaa39e; }
QSlider::groove:horizontal {
    height: 7px;
    background: #e6dfda;
    border-radius: 3px;
}
QSlider::sub-page:horizontal { background: #b9d8cd; border-radius: 3px; }
QSlider::handle:horizontal {
    background: #8bb9a9;
    border: 2px solid #fffdfb;
    width: 18px;
    height: 18px;
    margin: -7px 0;
    border-radius: 10px;
}
"""

TRANSFORM = Compose(
    [
        Grayscale(num_output_channels=3),
        ToTensor(),
        Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


class _WorkerSignals(QObject):
    model_loaded = Signal(object, object)
    prediction_ready = Signal(object)
    status = Signal(str)
    failed = Signal(str)


class _LoadWorker(QRunnable):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.signals = _WorkerSignals()

    def run(self) -> None:
        try:
            self.signals.status.emit("Loading saved ResNet18 weights — no training…")
            checkpoint = get_model() / "resnet18_weights.pth"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Model checkpoint not found: {checkpoint}")
            model = ChestResNet18(pretrained=False).to(self.device)
            state_dict = torch.load(
                checkpoint, map_location=self.device, weights_only=True
            )
            model.load_state_dict(state_dict)
            model.eval()
            self.signals.status.emit("Preparing ChestMNIST images…")
            dataset = ChestMNIST(split="test", download=True)
            self.signals.model_loaded.emit(model, dataset)
        except Exception as exc:
            self.signals.failed.emit(str(exc))


class _PredictionWorker(QRunnable):
    def __init__(
        self,
        model: ChestResNet18,
        device: torch.device,
        index: int,
        raw_image,
    ) -> None:
        super().__init__()
        self.model = model
        self.device = device
        self.index = index
        self.raw_image = raw_image
        self.signals = _WorkerSignals()

    def run(self) -> None:
        try:
            image = np.asarray(self.raw_image, dtype=np.uint8)
            rgb_image = np.repeat(image[:, :, np.newaxis], 3, axis=2)
            pil_image = Image.fromarray(image)
            image_tensor = TRANSFORM(pil_image).unsqueeze(0).to(self.device)

            activations: list[torch.Tensor] = []
            gradients: list[torch.Tensor] = []
            target_layer = self.model.model.layer4[-1]
            handle = target_layer.register_forward_hook(
                lambda _module, _inputs, output: activations.append(output)
            )
            try:
                with torch.enable_grad():
                    self.model.zero_grad(set_to_none=True)
                    logits = self.model(image_tensor)
                    probabilities = torch.sigmoid(logits[0])
                    target_index = int(torch.argmax(probabilities).item())
                    activations[0].register_hook(
                        lambda gradient: gradients.append(gradient)
                    )
                    logits[0, target_index].backward()

                activation = activations[0].detach()
                gradient = gradients[0].detach()
                weights = gradient.mean(dim=(2, 3), keepdim=True)
                cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))
                cam = torch.nn.functional.interpolate(
                    cam, size=(28, 28), mode="bilinear", align_corners=False
                )[0, 0]
                maximum = cam.max()
                if maximum > 0:
                    cam = cam / maximum

                scores = probabilities.detach().cpu().numpy()
                ranked_scores = sorted(
                    (
                        (LABELS[i], float(score))
                        for i, score in enumerate(scores)
                    ),
                    key=lambda item: item[1],
                    reverse=True,
                )
                result = (
                    rgb_image,
                    _make_overlay(rgb_image, cam.cpu().numpy()),
                    target_index,
                    float(scores[target_index]),
                    ranked_scores,
                )
            finally:
                handle.remove()
                self.model.zero_grad(set_to_none=True)

            self.signals.prediction_ready.emit(result)
        except Exception as exc:
            self.signals.failed.emit(str(exc))


def _qimage_from_rgb(image: np.ndarray) -> QImage:
    height, width, _ = image.shape
    return QImage(
        image.data,
        width,
        height,
        image.strides[0],
        QImage.Format.Format_RGB888,
    ).copy()


def _make_overlay(image: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    intensity = np.clip(heatmap, 0, 1)
    colors = np.stack(
        [
            np.clip(1.6 * intensity, 0, 1),
            np.clip(1.5 - 1.5 * np.abs(2 * intensity - 1), 0, 1),
            np.clip(1 - 1.7 * intensity, 0, 1),
        ],
        axis=-1,
    )
    alpha = (0.48 * intensity)[..., np.newaxis]
    return np.clip(
        image.astype(np.float32) * (1 - alpha) + colors * 255 * alpha,
        0,
        255,
    ).astype(np.uint8)


class ComparisonView(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(360, 300)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setToolTip("Drag the divider to compare the original X-ray and Grad-CAM")
        self._original: QImage | None = None
        self._overlay: QImage | None = None
        self._position = 50
        self._dragging = False

    def set_images(self, original: np.ndarray, overlay: np.ndarray) -> None:
        self._original = _qimage_from_rgb(original)
        self._overlay = _qimage_from_rgb(overlay)
        self.update()

    def set_position(self, position: int) -> None:
        self._position = max(0, min(100, position))
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._set_position_from_mouse(event.position().x())

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._dragging:
            self._set_position_from_mouse(event.position().x())

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False

    def _set_position_from_mouse(self, x: float) -> None:
        if self._original is None:
            return
        image_rect = self.rect().adjusted(4, 4, -4, -4)
        if image_rect.width() <= 0:
            return
        original_pixmap = QPixmap.fromImage(self._original).scaled(
            image_rect.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        image_left = image_rect.x() + (image_rect.width() - original_pixmap.width()) // 2
        image_right = image_left + original_pixmap.width()
        if image_right > image_left:
            position = round((x - image_left) / (image_right - image_left) * 100)
            self.set_position(position)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor("#ece8e4"))

        if self._original is None or self._overlay is None:
            painter.setPen(QColor("#718087"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Loading X-ray…")
            return

        image_rect = self.rect().adjusted(4, 4, -4, -4)
        original_pixmap = QPixmap.fromImage(self._original).scaled(
            image_rect.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        overlay_pixmap = QPixmap.fromImage(self._overlay).scaled(
            image_rect.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        x = image_rect.x() + (image_rect.width() - original_pixmap.width()) // 2
        y = image_rect.y() + (image_rect.height() - original_pixmap.height()) // 2
        drawn_rect = original_pixmap.rect().translated(x, y)

        painter.drawPixmap(drawn_rect, original_pixmap)
        divider_x = drawn_rect.left() + round(drawn_rect.width() * self._position / 100)
        painter.save()
        painter.setClipRect(
            divider_x,
            drawn_rect.top(),
            drawn_rect.right() - divider_x + 1,
            drawn_rect.height(),
        )
        painter.drawPixmap(drawn_rect, overlay_pixmap)
        painter.restore()

        painter.setPen(QPen(QColor("#fffdfb"), 2))
        painter.drawLine(divider_x, drawn_rect.top(), divider_x, drawn_rect.bottom())
        handle_center_y = drawn_rect.top() + drawn_rect.height() // 2
        painter.setBrush(QColor("#fffdfb"))
        painter.setPen(QPen(QColor("#6f9e8d"), 2))
        painter.drawEllipse(divider_x - 12, handle_center_y - 12, 24, 24)
        painter.setPen(QPen(QColor("#6f9e8d"), 2))
        painter.drawLine(divider_x - 5, handle_center_y, divider_x + 5, handle_center_y)

        label_font = QFont()
        label_font.setPointSize(9)
        label_font.setBold(True)
        painter.setFont(label_font)
        painter.setPen(QColor("#ffffff"))
        painter.drawText(
            drawn_rect.adjusted(8, 8, -8, -8),
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
            "ORIGINAL",
        )
        painter.drawText(
            drawn_rect.adjusted(8, 8, -8, -8),
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight,
            "GRAD-CAM",
        )


class XRayClassifierWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Chest X-ray Explorer")
        self.resize(1200, 850)
        self.setMinimumSize(800, 560)
        self.setStyleSheet(APP_STYLE)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.thread_pool = QThreadPool.globalInstance()
        self.dataset: ChestMNIST | None = None
        self.model: ChestResNet18 | None = None
        self.history: list[int] = []
        self.history_position = -1
        self._active_worker: QRunnable | None = None

        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        content_splitter = QSplitter(Qt.Orientation.Horizontal)
        content_splitter.setChildrenCollapsible(False)
        content_splitter.setHandleWidth(10)

        image_card = QFrame()
        image_card.setObjectName("card")
        image_layout = QVBoxLayout(image_card)
        image_layout.setContentsMargins(4, 4, 4, 4)
        self.image_view = ComparisonView()
        image_layout.addWidget(self.image_view, 1)
        image_card.setMinimumWidth(360)
        content_splitter.addWidget(image_card)

        prediction_card = QFrame()
        prediction_card.setObjectName("card")
        prediction_layout = QVBoxLayout(prediction_card)
        prediction_layout.setContentsMargins(20, 15, 20, 15)
        prediction_heading = QLabel("MODEL PREDICTION")
        prediction_heading.setObjectName("predictionTitle")
        self.prediction_main = QLabel("Starting…")
        self.prediction_main.setObjectName("predictionMain")
        self.prediction_hint = QLabel("Highest-scoring findings")
        self.prediction_hint.setObjectName("predictionHint")
        self.score_rows = QVBoxLayout()
        self.score_rows.setSpacing(10)
        disclaimer = QLabel("For educational use only — not a medical diagnosis.")
        disclaimer.setObjectName("disclaimer")
        prediction_layout.addWidget(prediction_heading)
        prediction_layout.addWidget(self.prediction_main)
        prediction_layout.addWidget(self.prediction_hint)
        prediction_layout.addLayout(self.score_rows)
        prediction_layout.addStretch(1)
        prediction_layout.addWidget(disclaimer)
        prediction_card.setMinimumWidth(260)
        content_splitter.addWidget(prediction_card)
        content_splitter.setStretchFactor(0, 4)
        content_splitter.setStretchFactor(1, 2)
        content_splitter.setSizes([800, 400])
        layout.addWidget(content_splitter, 1)

        navigation = QHBoxLayout()
        self.previous_button = QPushButton("←  Previous")
        self.previous_button.setEnabled(False)
        self.previous_button.clicked.connect(self.show_previous)
        self.next_button = QPushButton("Next random X-ray  →")
        self.next_button.clicked.connect(self.show_next)
        navigation.addWidget(self.previous_button)
        navigation.addStretch()
        navigation.addWidget(self.next_button)
        layout.addLayout(navigation)

        self.prediction_main.setText("Starting…")
        self.next_button.setEnabled(False)
        worker = _LoadWorker(self.device)
        worker.signals.status.connect(self.prediction_main.setText)
        worker.signals.model_loaded.connect(self._on_model_loaded)
        worker.signals.failed.connect(self._on_worker_failed)
        self._active_worker = worker
        self.thread_pool.start(worker)

    def _on_model_loaded(self, model: object, dataset: object) -> None:
        assert isinstance(model, ChestResNet18)
        assert isinstance(dataset, ChestMNIST)
        self.model = model
        self.dataset = dataset
        self.history = [random.randrange(len(dataset))]
        self.history_position = 0
        self.next_button.setEnabled(True)
        self._show_current()

    def _on_prediction_ready(self, result: object) -> None:
        original, overlay, top_index, top_score, scores = result
        self.image_view.set_images(original, overlay)
        self.prediction_main.setText(f"{LABELS[top_index]}  ·  {top_score:.1%}")
        self._set_prediction_details(scores)
        self.previous_button.setEnabled(self.history_position > 0)
        self.next_button.setEnabled(True)
        self._active_worker = None

    def _set_prediction_details(self, scores: list[tuple[str, float]]) -> None:
        while self.score_rows.count():
            item = self.score_rows.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        for label, score in scores[:5]:
            row = QWidget()
            row_layout = QVBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(4)

            title_row = QHBoxLayout()
            label_widget = QLabel(label)
            label_widget.setObjectName("scoreLabel")
            value_widget = QLabel(f"{score:.0%}")
            value_widget.setObjectName("scoreValue")
            title_row.addWidget(label_widget)
            title_row.addStretch(1)
            title_row.addWidget(value_widget)

            progress = QProgressBar()
            progress.setRange(0, 100)
            progress.setValue(round(score * 100))
            progress.setTextVisible(False)
            row_layout.addLayout(title_row)
            row_layout.addWidget(progress)
            self.score_rows.addWidget(row)

    def _on_worker_failed(self, error: str) -> None:
        self._active_worker = None
        self.prediction_main.setText("Could not load or process the X-ray.")
        self.next_button.setEnabled(self.dataset is not None)
        self.previous_button.setEnabled(
            self.dataset is not None and self.history_position > 0
        )
        QMessageBox.critical(self, "Chest X-ray Explorer", error)

    def _show_current(self) -> None:
        assert self.dataset is not None
        assert self.model is not None
        index = self.history[self.history_position]
        self.prediction_main.setText("Generating prediction and Grad-CAM…")
        self._set_prediction_details([])
        self.previous_button.setEnabled(False)
        self.next_button.setEnabled(False)
        worker = _PredictionWorker(
            self.model, self.device, index, self.dataset.imgs[index]
        )
        worker.signals.prediction_ready.connect(self._on_prediction_ready)
        worker.signals.failed.connect(self._on_worker_failed)
        self._active_worker = worker
        self.thread_pool.start(worker)

    def show_next(self) -> None:
        assert self.dataset is not None
        if self.history_position < len(self.history) - 1:
            self.history = self.history[: self.history_position + 1]
        next_index = random.randrange(len(self.dataset))
        if len(self.dataset) > 1:
            while next_index == self.history[-1]:
                next_index = random.randrange(len(self.dataset))
        self.history.append(next_index)
        self.history_position += 1
        self._show_current()

    def show_previous(self) -> None:
        if self.history_position > 0:
            self.history_position -= 1
            self._show_current()


def main() -> None:
    app = QApplication(sys.argv)
    window = XRayClassifierWindow()
    window.showMaximized()
    sys.exit(app.exec())
