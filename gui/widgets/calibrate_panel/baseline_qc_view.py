# -*- coding: utf-8 -*-
"""Verificar: recuadre «Línia base i carboni inorgànic» i el seu històric.

Càlcul: hpsec_qc_linia_base.compute_sequence (només lectura). Obrir Verificar el calcula en
un fil a partir de les dades importades i de la calibració local ja desada: no recalcula la
calibració ni escriu res. L'històric (REGISTRY/<baseline_qc.history_filename>) només
s'escriu quan el worker es llança des del botó Verificar (register=True).
"""
import logging
import os

from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QGroupBox, QHeaderView, QLabel, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

logger = logging.getLogger(__name__)

_GROUP_STYLE = ("QGroupBox { font-weight: bold; color: #1D4ED8; border: 2px solid #2563EB; "
                "border-radius: 6px; margin-top: 8px; padding-top: 12px; }"
                "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }")
_WARN_BG = QColor("#FEF3C7")
_JUMP_BG = QColor("#FDE2E2")


class BaselineQCWorker(QThread):
    """Calcula el QC de línia base + IC d'una SEQ (fil). register=True només des del botó."""
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(self, imported_data, seq_path, calibration=None, register=False):
        super().__init__()
        self.imported_data = imported_data
        self.seq_path = seq_path
        self.calibration = calibration
        self.register = register

    def run(self):
        try:
            import time
            import hpsec_qc_linia_base as ql
            from hpsec_calibrate import load_local_calibrations
            t0 = time.time()
            imp = self.imported_data
            if imp is None:
                from hpsec_import import import_from_manifest
                imp = import_from_manifest(self.seq_path, load_data=False)
            if imp and imp.get("data_deferred"):
                from hpsec_import import ensure_data_loaded
                ensure_data_loaded(imp)
            if not imp or not imp.get("bp_alignment"):
                self.failed.emit("Sense continu del Sievers (bp_alignment): no es pot calcular.")
                return
            if not any(p.get("t_hplc") is not None for p in imp["bp_alignment"].get("per_injection") or []):
                # El continu no hi situa cap injecció (abans de B2 passava a 287/288/291 pel
                # 1-HPLC-SEQ desplaçat a G-L; ara es corregeix en carregar). No s'inventa res; es diu.
                self.failed.emit("Les dades carregades no situen cap injecció al continu "
                                 "(bp_alignment.per_injection buit): sense injeccions no hi ha "
                                 "indicadors. Reimportar la SEQ ho refà.")
                return
            cal = ql.pick_calibration(load_local_calibrations(self.seq_path)) or self.calibration or {}
            res = ql.compute_sequence(imp, cal, seq_path=self.seq_path)
            res["temps_s"] = round(time.time() - t0, 1)
            if self.register:
                path = ql.history_path()
                ok = ql.register_history(ql.history_entry(res["resum"]), path)
                res["registrat"] = path if ok else None
            self.finished_ok.emit(res)
        except Exception as e:  # el recuadre diu l'error; la resta de Verificar segueix
            import traceback
            logger.warning("QC línia base: %s", e)
            self.failed.emit("%s\n%s" % (e, traceback.format_exc()[-600:]))


def _fmt(v, n=3):
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "sí" if v else ""
    if isinstance(v, float):
        return ("%." + str(n) + "f") % v
    return str(v)


TABLE_COLS = [
    ("ordre", "#"), ("mostra", "Mostra"), ("replica", "R"), ("tipus", "Tipus"),
    ("bc_base", "Base (ppb)"), ("bc_noise", "Soroll"), ("bc_ripple_p95_p5", "Arrissat"),
    ("deriva_qc_ppm_eq", "Deriva (ppm eq.)"), ("incertesa_ppm_eq", "Incertesa (ppm eq.)"),
    ("llindar_qc_ppm_eq", "Llindar"), ("ppm_regla_avui", "ppm"), ("avis_linia_base", "Avís"),
    ("ratio_base_vs_anterior", "Base ÷ anterior"), ("ic_tram_previ_ppb", "IC previ (ppb)"),
    ("ic_max_tall_ppb", "IC màx. tall"), ("posicio", "Primera/última"),
    ("motiu_sense_indicador", "Sense indicador"),
]


def summary_text(res):
    """Línia de resum de la SEQ (text pla; també la fan servir els tests)."""
    s = res["resum"]
    ic = res.get("ic") or {}
    parts = []
    if s.get("k_area_per_ppm") is None:
        parts.append("<b>Sense referència d'àrea per ppm</b> (ni KHP vàlid ni recta): "
                     "no hi ha indicadors en ppm eq.")
    parts.append("Base %s ppb (mediana; màx. %s)" % (_fmt(s.get("bc_base_mediana"), 1), _fmt(s.get("bc_base_max"), 1)))
    parts.append("deriva %s / %s ppm eq. (mediana / màx.)" % (_fmt(s.get("deriva_qc_ppm_eq_mediana")),
                                                              _fmt(s.get("deriva_qc_ppm_eq_max"))))
    parts.append("incertesa %s / %s ppm eq." % (_fmt(s.get("incertesa_ppm_eq_mediana")),
                                               _fmt(s.get("incertesa_ppm_eq_max"))))
    parts.append("avisen %d de %d injeccions (llindar %s)" % (s.get("n_avis") or 0, s.get("n_injeccions") or 0,
                                                             s.get("llindar")))
    parts.append("salts de nivell: %d" % (s.get("n_salts_nivell") or 0))
    if ic.get("disponible"):
        parts.append("IC %s ppb (mediana; màx. %s), IC/TC %s" % (_fmt(s.get("ic_mediana_ppb"), 2),
                                                                 _fmt(s.get("ic_max_ppb"), 2),
                                                                 _fmt(s.get("ic_tc_mediana"), 4)))
    else:
        parts.append("IC: no disponible (%s)" % (", ".join(ic.get("falten") or []) or ic.get("motiu") or "—"))
    flows = []
    for key, lab in (("acid", "àcid"), ("oxidizer", "oxidant"), ("flush", "flush")):
        v = s.get(key)
        if v:
            flows.append("%s %s%s" % (lab, "/".join(_fmt(x, 1) for x in v),
                                      " (canvia)" if s.get(key + "_canvia") else ""))
    if flows:
        parts.append("cabals: " + ", ".join(flows))
    parts.append("k = %s àrea/ppm (%s)" % (_fmt(s.get("k_area_per_ppm"), 1), s.get("k_font") or "—"))
    return "; ".join(parts) + "."


class BaselineQCBox(QGroupBox):
    """Recuadre amb el resum de la SEQ i la taula per injecció."""

    def __init__(self, parent=None):
        super().__init__("Línia base i carboni inorgànic", parent)
        self.setStyleSheet(_GROUP_STYLE)
        lay = QVBoxLayout(self)
        self.summary = QLabel("—")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        self.summary.setStyleSheet("font-size: 11px; font-weight: normal; color: #222; padding: 4px;")
        lay.addWidget(self.summary)
        self.table = QTableWidget(0, len(TABLE_COLS))
        self.table.setHorizontalHeaderLabels([c[1] for c in TABLE_COLS])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.setMinimumHeight(160)
        self.table.setMaximumHeight(360)
        self.table.setToolTip(
            "Deriva i incertesa en ppm equivalents (k = àrea del pic del KHP per ppm de la SEQ).\n"
            "Incertesa = |base regla d'avui − mediana del tram previ| × D ÷ k.\n"
            "Deriva = BP: |zona final − zona inici del tall| × D ÷ 2 ÷ k; COLUMN: |final − base| × D ÷ 2 ÷ k.\n"
            "Avís (groc) si alguna supera el llindar: avisa, no exclou. Vermell: salt de nivell del Sievers.")
        lay.addWidget(self.table)
        self.result = None

    def set_running(self):
        self.result = None
        self.summary.setText("Calculant la línia base i el carboni inorgànic…")
        self.table.setRowCount(0)

    def set_error(self, msg):
        self.result = None
        self.summary.setText("No s'ha pogut calcular: %s" % str(msg).splitlines()[0])
        self.table.setRowCount(0)

    def set_result(self, res):
        self.result = res
        self.summary.setText(summary_text(res))
        rows = res.get("rows") or []
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            pos = "primera" if r.get("primera") else "última" if r.get("ultima") else ""
            for j, (key, _lab) in enumerate(TABLE_COLS):
                v = pos if key == "posicio" else r.get(key)
                if key == "avis_linia_base" and v:
                    v = "⚠ " + "+".join(x for x, f in (("incertesa", r.get("avis_incertesa")),
                                                         ("deriva", r.get("avis_deriva"))) if f)
                it = QTableWidgetItem(_fmt(v, 1 if key in ("bc_base",) else 3))
                if r.get("avis_linia_base"):
                    it.setBackground(_WARN_BG)
                if key == "ratio_base_vs_anterior" and r.get("salt_nivell"):
                    it.setBackground(_JUMP_BG)
                self.table.setItem(i, j, it)


HIST_SERIES = [("bc_base_mediana", "Nivell base (ppb, mediana)"),
               ("deriva_qc_ppm_eq_mediana", "Deriva (ppm eq., mediana)"),
               ("incertesa_ppm_eq_mediana", "Incertesa (ppm eq., mediana)"),
               ("ic_mediana_ppb", "IC (ppb, mediana)")]


def history_points(entries, current=None):
    """Punts de l'històric per mode: {mode: [(data, seq, {clau: valor})]}; la SEQ oberta
    (current = resum calculat ara) substitueix la seva entrada si n'hi ha."""
    by = dict(entries or {})
    if current and current.get("seq"):
        by[current["seq"]] = current
    out = {"BP": [], "COLUMN": []}
    for seq, e in by.items():
        if not e.get("data"):
            continue
        out.setdefault(e.get("mode") or "COLUMN", []).append((e["data"], seq, e))
    for k in out:
        out[k].sort()
    return out


class BaselineHistoryWidget(QWidget):
    """Històric per SEQ: base, deriva, incertesa i IC davant la data; BP i COLUMN separats,
    règims marcats (línies verticals), SEQ oberta ressaltada."""

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.title = QLabel("Línia base i carboni inorgànic per seqüència")
        self.title.setStyleSheet("font-size: 11px; font-weight: bold; color: #333;")
        lay.addWidget(self.title)
        self.info = QLabel("")
        self.info.setStyleSheet("font-size: 10px; color: #666;")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        self.points = {}
        self._canvas = None
        try:
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
            from matplotlib.figure import Figure
            self._fig = Figure(figsize=(10, 4.6), dpi=100)
            self._fig.set_facecolor("#FAFAFA")
            self._canvas = FigureCanvas(self._fig)
            self._canvas.setMinimumHeight(380)
            lay.addWidget(self._canvas)
        except ImportError:
            pass

    def load(self, entries, current_resum=None, source=None):
        from datetime import datetime
        self.points = history_points(entries, current_resum)
        n = sum(len(v) for v in self.points.values())
        cur = (current_resum or {}).get("seq")
        self.info.setText("%d seqüències (%s). Punt gran = SEQ oberta%s." % (
            n, source or "sense històric desat", " (%s)" % cur if cur else ""))
        if self._canvas is None:
            return
        try:
            from hpsec_calibrate import get_regimes
            regs = [r for r in (get_regimes() or []) if r.get("start_date")]
        except Exception:
            regs = []
        fig = self._fig
        fig.clear()
        modes = [m for m in ("BP", "COLUMN") if self.points.get(m)] or ["BP", "COLUMN"]
        axes = fig.subplots(len(modes), len(HIST_SERIES), squeeze=False)
        for i, mode in enumerate(modes):
            pts = self.points.get(mode) or []
            for j, (key, lab) in enumerate(HIST_SERIES):
                ax = axes[i][j]
                xs, ys, hi = [], [], None
                for d, seq, e in pts:
                    v = e.get(key)
                    if v is None:
                        continue
                    x = datetime.strptime(str(d)[:10], "%Y-%m-%d")
                    xs.append(x)
                    ys.append(v)
                    if seq == cur:
                        hi = (x, v)
                ax.plot(xs, ys, "o", ms=3, color="#2563EB" if mode == "BP" else "#0F766E")
                if hi:
                    ax.plot([hi[0]], [hi[1]], "o", ms=9, mfc="none", mec="#DC2626", mew=2)
                for r in regs:
                    try:
                        ax.axvline(datetime.strptime(r["start_date"][:10], "%Y-%m-%d"),
                                   color="#9333EA", lw=0.8, ls="--")
                    except ValueError:
                        pass
                ax.set_title("%s — %s" % (mode, lab), fontsize=7)
                ax.tick_params(labelsize=6)
                for t in ax.get_xticklabels():
                    t.set_rotation(30)
        fig.tight_layout()
        self._canvas.draw_idle()
