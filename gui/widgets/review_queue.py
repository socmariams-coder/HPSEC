"""Bandeja de decisions de l'assistent."""
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QLabel, QTreeWidget,
                               QTreeWidgetItem, QDialogButtonBox)
from hpsec_workflow import same_sequence

from hpsec_review import queue, reason_text

LABELS = {"verify": "Verificar", "analyze": "Analitzar", "quantify": "Quantificar"}


class ReviewDialog(QDialog):
    def __init__(self, data, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Revisió de la seqüència")
        self.resize(840, 390)
        self.setStyleSheet("""
            QDialog {background: #f4f7fa;}
            QLabel {color: #193550;}
            QTreeWidget {background: white; color: #23384a; border: 1px solid #d6e0e6;
                         alternate-background-color: #f7fafc; outline: none;}
            QHeaderView::section {background: #e4edf2; color: #34516a; padding: 8px; border: none;}
            QTreeWidget::item {padding: 7px;}
            QTreeWidget::item:selected {background: #cdeee9; color: #114742;}
            QPushButton {border-radius: 4px; background: #e1e9ee; color: #23435a; padding: 7px 16px;}
            QPushButton#go {background: #086c66; color: white; font-weight: bold;}
            QPushButton:disabled {background: #d3dae0; color: #637586;}
            QPushButton:hover {border: 1px solid #0b625d;}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20,18,20,16)
        layout.setSpacing(12)
        from pathlib import Path
        name = Path(data.get("seq_path") or "").name
        heading = QLabel("Revisió DOC  ·  " + name)
        heading.setStyleSheet("font-size: 18px; font-weight: bold;")
        layout.addWidget(heading)
        self.tasks = queue(data)
        notes = sum(t.advisory for t in self.tasks)
        layout.addWidget(QLabel(f"{len(self.tasks)-notes} decisions pendents  ·  {notes} suggeriments de forma"))
        self.tree = QTreeWidget()
        self.tree.setRootIsDecorated(False)
        self.tree.setAlternatingRowColors(True)
        self.tree.setHeaderLabels(["Etapa", "Mostra", "Motiu"])
        for task in self.tasks:
            reason = ("Suggeriment · " if task.advisory else "") + reason_text(task.reason)
            row = QTreeWidgetItem([LABELS[task.stage], task.sample or "Seqüència", reason])
            row.setToolTip(2, task.reason)
            self.tree.addTopLevelItem(row)
        for col in range(2):
            self.tree.setColumnWidth(col, 123)
        layout.addWidget(self.tree)
        buttons = QDialogButtonBox(QDialogButtonBox.Open | QDialogButtonBox.Close)
        buttons.button(QDialogButtonBox.Open).setObjectName("go")
        buttons.button(QDialogButtonBox.Open).setText("Anar a l'etapa")
        buttons.button(QDialogButtonBox.Open).setEnabled(bool(self.tasks))
        buttons.button(QDialogButtonBox.Close).setText("Tancar")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.tree.itemActivated.connect(self.accept)
        if self.tasks:
            self.tree.setCurrentItem(self.tree.topLevelItem(0))
        layout.addWidget(buttons)


def open_queue(wizard):
    window = wizard.main_window
    data = getattr(window, "processed_data", None)
    if not data or not same_sequence(data.get("seq_path"), window.seq_path):
        window.set_status("Cal analitzar la seqüència activa", 4000)
        return
    dlg = ReviewDialog(data, wizard)
    try:
        if not dlg.exec() or window.processed_data is not data or not same_sequence(data.get("seq_path"), window.seq_path):
            return
        i = dlg.tree.indexOfTopLevelItem(dlg.tree.currentItem())
        if i < 0:
            return
        task = dlg.tasks[i]
        return focus_task(wizard, task)
    finally:
        dlg.deleteLater()



def focus_task(wizard,task):
    window=wizard.main_window
    panel = {"analyze": wizard.analyze_panel, "quantify": wizard.quantify_panel,
             "verify": wizard.calibrate_panel}[task.stage]
    idx = wizard.tab_widget.indexOf(panel)
    if not wizard.tab_widget.isTabEnabled(idx):
        window.set_status("Completa primer l'etapa anterior", 4000)
        return
    wizard.tab_widget.setCurrentWidget(panel)
    if task.stage == "analyze" and task.sample in getattr(panel, "_sample_row_map", {}):
        panel._pending_cb.setChecked(False)
        panel._only_issues_cb.setChecked(False)
        row = panel._sample_row_map[task.sample]
        panel._samples_table.selectRow(row)
        panel._show_review(task.sample)
    elif task.stage=="verify" and task.sample:
        data=wizard.verified_calibration() or window.processed_data
        if not data:
            window.set_status("Torna a obrir la seqüència activa.",4000)
            return
        from gui.models.calibration_review import local_controls
        ctrl=local_controls(data,window.seq_path).get(task.sample) or {}
        for i,entry in enumerate(panel.overview.entries):
            if ctrl.get("cal_id") and entry.get("cal_id")==ctrl["cal_id"]:
                panel.overview.table.setCurrentCell(i,0)
                return panel
        for cal in panel._all_calibrations or []:
            if ctrl.get("cal_id") and cal.get("cal_id")==ctrl["cal_id"]:
                idx=panel.condition_combo.findData(cal.get("condition_key"))
                if idx>=0:
                    panel.condition_combo.setCurrentIndex(idx)
                break
        else:
            window.set_status("Tria el patró "+task.sample+" a Verificar.",6000)
    elif task.stage=="quantify" and task.sample:
        for i in range(panel._table.rowCount()):
            if panel._table.item(i,0) and panel._table.item(i,0).text()==task.sample:
                panel._table.selectRow(i)
                break
    return panel
