"""One optional scene reference carried from the new-chat composer into the project."""

from pathlib import Path

from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import QFileDialog, QMessageBox, QPushButton

from ..assets import reference_jpeg
from ..scene import SceneReference


class ReferenceButton(QPushButton):
    def __init__(self):
        super().__init__()
        self.setObjectName("composerModel")
        self.setMaximumWidth(150)
        self.setAccessibleName("Scene reference image")
        self.clicked.connect(self.choose)
        self.set_image(None)

    def set_image(self, attachment):
        self.attachment = attachment
        thumbnail = QPixmap()
        if attachment:
            thumbnail.loadFromData(attachment[1], "JPEG")
            thumbnail = thumbnail.scaledToHeight(22, Qt.TransformationMode.SmoothTransformation)
        self.setIcon(QIcon(thumbnail))
        self.setText("Reference…" if attachment is None else "Remove image")
        self.setToolTip("Attach a scene photo or sketch" if attachment is None else attachment[0])

    def choose(self):
        if self.attachment:
            self.set_image(None)
            return
        file, _ = QFileDialog.getOpenFileName(
            self, "Scene reference", "", "Images (*.jpg *.jpeg *.png *.webp)"
        )
        if file:
            try:
                self.set_image((Path(file).name, reference_jpeg(file)))
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                QMessageBox.warning(self, "Could not read image", str(error))

    def store(self, assets):
        if self.attachment:
            filename, data = self.attachment
            ref = assets.add(data, "image/jpeg")
            return SceneReference(**ref.model_dump(), filename=filename)
        return None
