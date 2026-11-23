"""Search OpenRouter's live public catalog from the native model dialog."""

import json

from PySide6.QtCore import Qt, QUrl
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

CATALOG = "https://openrouter.ai/api/v1/models?output_modalities=all"


class ModelCatalog(QDialog):
    def __init__(self, current: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Choose an OpenRouter model")
        self.resize(820, 540)
        self.selected_id = current
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search by model name or ID…")
        row.addWidget(self.search, 1)
        self.refresh = QPushButton("Refresh")
        row.addWidget(self.refresh)
        layout.addLayout(row)
        self.models = QTreeWidget()
        self.models.setRootIsDecorated(False)
        self.models.setUniformRowHeights(True)
        self.models.setHeaderLabels(["Model", "Model ID", "Workshop support"])
        self.models.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.models.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.models.header().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.models, 1)
        self.status = QLabel()
        layout.addWidget(self.status)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.choose = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.choose.setText("Use model")
        self.choose.setEnabled(False)
        buttons.accepted.connect(self._choose)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.models.itemSelectionChanged.connect(self._selection_changed)
        self.models.itemActivated.connect(self._choose)
        self.search.textChanged.connect(self._filter)
        self.network = QNetworkAccessManager(self)
        self.network.finished.connect(self._received)
        self.refresh.clicked.connect(self._fetch)
        self._fetch()

    def _fetch(self):
        self.refresh.setEnabled(False)
        self.status.setText("Loading OpenRouter models…")
        request = QNetworkRequest(QUrl(CATALOG))
        request.setTransferTimeout(15000)
        self.network.get(request)

    def _received(self, reply):
        self.refresh.setEnabled(True)
        try:
            if reply.error() != QNetworkReply.NetworkError.NoError:
                raise ValueError(reply.errorString())
            rows = json.loads(bytes(reply.readAll()))["data"]
            self._populate(rows)
        except (KeyError, ValueError, TypeError) as error:
            self.status.setText(f"Could not refresh the catalog. {error}")
        finally:
            reply.deleteLater()

    def _populate(self, rows):
        items = {}
        for model in rows:
            identifier = model["id"]
            architecture = model.get("architecture") or {}
            chat = all(
                "text" in (architecture.get(key) or [])
                for key in ("input_modalities", "output_modalities")
            )
            tools = "tools" in (model.get("supported_parameters") or [])
            support = (
                "Chat and tools" if chat and tools else "Chat only" if chat else "No text chat"
            )
            item = QTreeWidgetItem([model.get("name") or identifier, identifier, support])
            if not chat or not tools:
                item.setToolTip(2, "Workshop agent tasks require text chat and tool calling.")
            items[identifier] = item
        current = self.models.currentItem()
        selected = current.text(1) if current else self.selected_id
        self.models.clear()
        self.models.addTopLevelItems(list(items.values()))
        self.models.sortItems(0, Qt.SortOrder.AscendingOrder)
        if selected in items:
            self.models.setCurrentItem(items[selected])
        self._filter()

    def _filter(self):
        query = self.search.text().strip().casefold()
        visible = 0
        for index in range(self.models.topLevelItemCount()):
            item = self.models.topLevelItem(index)
            match = query in f"{item.text(0)} {item.text(1)}".casefold()
            item.setHidden(not match)
            visible += match
        self.status.setText(f"{visible} of {self.models.topLevelItemCount()} models")
        self._selection_changed()

    def _selection_changed(self):
        item = self.models.currentItem()
        self.choose.setEnabled(bool(item and not item.isHidden()))

    def _choose(self):
        item = self.models.currentItem()
        if item and not item.isHidden():
            self.selected_id = item.text(1)
            self.accept()
