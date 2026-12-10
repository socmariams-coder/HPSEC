"""
Taula de procedència fitxer ↔ injecció (Verificar i Analitzar).

Font única: hpsec_import.manifest_provenance_rows (llegeix l'import_manifest.json i
comprova les empremtes amb verify_manifest_files). Mostra, per rèplica, d'on surt
cada senyal: files del MasterFile (DOC), fitxer UIB i fitxer DAD, amb l'estat de
cada fitxer respecte a la importació (OK / canviat / falta). A sobre: fitxers
orfes i ambigus de la importació.
"""

import json
import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

_COLS = ["Mostra", "Rèp", "Línia", "DOC (MasterFile)", "UIB", "DAD", "Font DAD"]
_STATUS_COLOR = {
    "changed": QColor("#f8d7da"),
    "missing": QColor("#f8d7da"),
    "sense empremta": QColor("#fff3cd"),
}
_STATUS_TEXT = {
    "changed": "CANVIAT després d'importar",
    "missing": "NO TROBAT",
    "sense empremta": "manifest antic: sense empremta (reimporta per tenir-la)",
}


class ProvenanceTable(QWidget):
    """Taula de procedència d'una SEQ (només lectura)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._seq_path = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        top = QHBoxLayout()
        self.summary_label = QLabel("")
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        top.addWidget(self.summary_label, 1)
        self.refresh_btn = QPushButton("Actualitzar")
        self.refresh_btn.setToolTip("Torna a llegir el manifest i a comprovar els fitxers")
        self.refresh_btn.clicked.connect(lambda: self.load(self._seq_path))
        top.addWidget(self.refresh_btn)
        lay.addLayout(top)

        self.table = QTableWidget(0, len(_COLS))
        self.table.setHorizontalHeaderLabels(_COLS)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setStretchLastSection(True)
        self.table.setMinimumHeight(160)
        lay.addWidget(self.table, 1)

    # ------------------------------------------------------------------ #
    def load(self, seq_path):
        """Omple la taula des del manifest de la SEQ. Retorna nº de files."""
        self._seq_path = seq_path
        self.table.setRowCount(0)
        man_path = os.path.join(seq_path or "", "CHECK", "data", "import_manifest.json")
        if not seq_path or not os.path.isfile(man_path):
            self.summary_label.setText("Sense importació (no hi ha manifest).")
            return 0
        try:
            with open(man_path, encoding="utf-8") as fh:
                man = json.load(fh)
            from hpsec_import import manifest_provenance_rows, verify_manifest_files
            changes = verify_manifest_files(man, seq_path)
            rows = manifest_provenance_rows(man, seq_path, changes=changes)
        except Exception as e:  # la taula és informativa: mai ha de tombar el panell
            self.summary_label.setText(f"No s'ha pogut llegir la procedència: {e}")
            return 0

        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            cells = [
                (r["sample"], ""), (r["replica"], ""),
                ("" if r["line"] is None else str(r["line"]), ""),
                (r["doc_rows"], r["status_doc"]),
                (r["uib_file"], r["status_uib"]),
                (r["dad_file"], r["status_dad"]),
                (r["dad_source"], ""),
            ]
            for j, (text, status) in enumerate(cells):
                it = QTableWidgetItem(text or "—")
                tip = []
                if status in _STATUS_TEXT:
                    tip.append(_STATUS_TEXT[status])
                    it.setBackground(_STATUS_COLOR[status])
                fp = r.get("uib_fingerprint") if j == 4 else r.get("dad_fingerprint") if j == 5 else None
                if fp:
                    tip.append(f"mida {fp.get('size')} B · mtime {fp.get('mtime')}\nsha256 {fp.get('sha256')}")
                if tip:
                    it.setToolTip("\n".join(tip))
                self.table.setItem(i, j, it)

        orphans = man.get("orphan_files") or {}
        n_orf = sum(len(v or []) for v in orphans.values())
        amb = [w for w in man.get("warnings_structured", []) or []
               if w.get("code") == "IMP_AMBIGUOUS_FILE"]
        parts = [f"{len(rows)} rèpliques"]
        if changes:
            parts.append(f"<b style='color:#b00020'>{len(changes)} fitxer(s) canviat(s)/no trobat(s) "
                         f"després d'importar: cal reimportar</b>")
        if amb:
            parts.append(f"<b style='color:#b00020'>{len(amb)} fitxer(s) ambigu(s) sense assignar</b>")
        if n_orf:
            noms = ", ".join(f for v in orphans.values() for f in (v or []))
            parts.append(f"orfes (no assignats a cap mostra): {noms}")
        parada = [f for v in (man.get("parada_files") or {}).values() for f in (v or [])]
        if parada:
            parts.append(f"de la PARADA (no s'importen): {', '.join(parada)}")
        self.summary_label.setText(" · ".join(parts))
        return len(rows)
