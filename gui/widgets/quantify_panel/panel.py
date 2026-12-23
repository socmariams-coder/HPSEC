"""
HPSEC Suite — Quantify Panel (Pas 4)
=====================================

Aplica la recta de calibració global al resultat d'Analitzar i mostra:
- Header: info de la recta vigent + botó d'aplicar + status.
- Split horitzontal: taula (ppm + estadística per mostra) | detall de la
  mostra seleccionada (per rèplica + fraccions).
- Secció col·lapsable a sota: vista global agregada.

Resultat únic, mitjana concordant o revisió. Les ppm provisionals queden separades.
"""

from __future__ import annotations

import json
import logging
import os

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFrame, QGroupBox, QHBoxLayout,
    QHeaderView, QLabel, QPushButton, QScrollArea, QSizePolicy, QSplitter,
    QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

logger = logging.getLogger(__name__)

try:
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


# Colors per fraccions (consistents amb resta de Suite)
FRACTION_COLORS = {
    "BioP": "#E74C3C", "HS": "#F39C12", "BB": "#27AE60",
    "SB": "#3498DB", "LMW": "#95A5A6",
}


# ============================================================================
# Panell
# ============================================================================


class QuantifyPanel(QWidget):
    """Panell del pas Quantificar."""

    quantification_completed = Signal(dict)

    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self._analysis_result = None
        self._quantification_result = None
        self._worker = None
        self._selected_sample = None
        self._setup_ui()

    # ───────────────────────────────────────────────────────────── UI ─────

    def _setup_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.NoFrame)
        outer.addWidget(self._scroll)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        # ─── Empty state ───
        self.empty_state = QLabel(
            "Cal revisar les mostres.\n"
            "Comprova la recta abans de calcular les concentracions."
        )
        self.empty_state.setStyleSheet(
            "color: #6c757d; padding: 40px; background: #f8f9fa; "
            "border: 1px solid #dee2e6; border-radius: 6px; font-size: 12px;")
        self.empty_state.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.empty_state)

        # ─── Header: recta + accions + status ───
        self._header_frame = QFrame()
        self._header_frame.setVisible(False)
        self._header_frame.setStyleSheet(
            "QFrame { background: #f8f9fa; border: 1px solid #dee2e6;"
            " border-radius: 4px; }")
        header_layout = QVBoxLayout(self._header_frame)
        header_layout.setContentsMargins(10, 8, 10, 8)
        header_layout.setSpacing(6)

        self._cal_info_label = QLabel()
        self._cal_info_label.setTextFormat(Qt.RichText)
        self._cal_info_label.setWordWrap(True)
        self._cal_info_label.setStyleSheet("font-size: 12px;color:#163b51;border:0;padding:4px")
        self._cal_info_label.linkActivated.connect(self._goto_global_calibration)
        header_layout.addWidget(self._cal_info_label)

        actions_row = QHBoxLayout()
        actions_row.setSpacing(6)
        self._apply_btn = QPushButton("Quantificar")
        self._apply_btn.setObjectName("primary")
        self._apply_btn.clicked.connect(self._run_quantify)
        actions_row.addWidget(self._apply_btn)
        self._curves=QPushButton("Rectes de calibració…")
        self._curves.clicked.connect(lambda: self.open_curves())
        actions_row.addWidget(self._curves)
        self._retro = QPushButton("Confirma recta posterior…")
        self._retro.hide()
        self._retro.clicked.connect(self._confirm_retro)
        actions_row.addWidget(self._retro)
        from ..incidents_dialog import open_incidents
        self._incidents = QPushButton("Incidències…")
        self._incidents.clicked.connect(lambda: open_incidents(self, self.main_window, self))
        actions_row.addWidget(self._incidents)

        self._pdf_btn = QPushButton("Informe HTML")
        for control in (self._retro,self._incidents,self._pdf_btn):
            control.setObjectName("quiet")
        self._pdf_btn.setEnabled(False)
        self._pdf_btn.clicked.connect(self._open_report)
        actions_row.addWidget(self._pdf_btn)

        actions_row.addStretch()
        self._status_label = QLabel()
        self._status_label.setTextFormat(Qt.RichText)
        self._status_label.setStyleSheet("font-size: 11px; color: #555;")
        actions_row.addWidget(self._status_label)
        header_layout.addLayout(actions_row)
        layout.addWidget(self._header_frame)

        # ─── Split principal: taula | detall ───
        self._main_splitter = QSplitter(Qt.Horizontal)
        self._main_splitter.setVisible(False)
        self._main_splitter.setChildrenCollapsible(False)
        self._main_splitter.setHandleWidth(4)

        # Taula esquerra (dins un contenidor amb el filtre a sobre)
        self._table_container = QWidget()
        _tc_layout = QVBoxLayout(self._table_container)
        _tc_layout.setContentsMargins(0, 0, 0, 0)
        _tc_layout.setSpacing(4)

        self._aux=QCheckBox("Inclou blancs i altres controls")
        self._aux.toggled.connect(lambda _: self._apply_issue_filter())
        _tc_layout.addWidget(self._aux)
        self._only_issues_cb = QCheckBox("Només mostres amb avisos")
        self._only_issues_cb.setStyleSheet("font-size: 11px; padding: 2px;")
        self._only_issues_cb.toggled.connect(lambda _: self._apply_issue_filter())
        _tc_layout.addWidget(self._only_issues_cb)

        self._table = QTableWidget()
        self._table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SingleSelection)
        self._table.setAlternatingRowColors(True)
        self._table.setStyleSheet(
            "QTableWidget { font-size: 11px; }"
            "QHeaderView::section { background: #f1f3f5; padding: 4px;"
            " border: 1px solid #dee2e6; font-weight: bold; }"
        )
        self._table.setMinimumWidth(420)
        self._table.verticalHeader().hide()
        self._table.itemSelectionChanged.connect(self._on_table_selection)
        _tc_layout.addWidget(self._table)
        self._main_splitter.addWidget(self._table_container)

        # Detall dret amb tabs
        self._detail_frame = QFrame()
        self._detail_frame.setStyleSheet(
            "QFrame { border: 1px solid #dee2e6; border-radius: 4px;"
            " background: white; }")
        self._detail_frame.setMinimumWidth(380)
        detail_layout = QVBoxLayout(self._detail_frame)
        detail_layout.setContentsMargins(8, 8, 8, 8)
        detail_layout.setSpacing(6)

        self._detail_title = QLabel("Selecciona una mostra a l'esquerra")
        self._detail_title.setStyleSheet(
            "font-size: 12px; font-weight: bold; color: #2c3e50; padding-bottom: 4px;")
        detail_layout.addWidget(self._detail_title)

        self._detail_tabs = QTabWidget()
        self._detail_tabs.setDocumentMode(True)
        self._detail_tabs.setStyleSheet(
            "QTabBar::tab { padding: 4px 12px; font-size: 11px; }"
            "QTabBar::tab:selected { font-weight: bold; }")

        # Tab 1: Per rèplica (bar chart + estadística)
        tab_rep = QWidget()
        rep_layout = QVBoxLayout(tab_rep)
        rep_layout.setContentsMargins(0, 4, 0, 0)
        if HAS_MATPLOTLIB:
            self._rep_figure = Figure(figsize=(5, 3), dpi=100)
            self._rep_figure.set_facecolor("#FAFAFA")
            self._rep_canvas = FigureCanvas(self._rep_figure)
            self._rep_canvas.setMinimumHeight(240)
            rep_layout.addWidget(self._rep_canvas, 1)
        self._rep_stats = QLabel("—")
        self._rep_stats.setTextFormat(Qt.RichText)
        self._rep_stats.setStyleSheet(
            "font-size: 11px; padding: 6px; background: #f8f9fa;"
            " border: 1px solid #e9ecef; border-radius: 3px;")
        self._rep_stats.setWordWrap(True)
        rep_layout.addWidget(self._rep_stats)
        self._detail_tabs.addTab(tab_rep, "Per rèplica")

        # Tab 2: Fraccions (només COLUMN)
        tab_frac = QWidget()
        frac_layout = QVBoxLayout(tab_frac)
        frac_layout.setContentsMargins(0, 4, 0, 0)
        self._frac_table = QTableWidget()
        self._frac_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._frac_table.setStyleSheet(
            "QTableWidget { font-size: 11px; }"
            "QHeaderView::section { background: #f1f3f5; padding: 3px;"
            " border: 1px solid #dee2e6; font-weight: bold; }")
        note = QLabel("ppm segons el % d’àrea total. Les subzones ja formen part del pare. "
                      "Exterior i entre finestres són àrees mesurades. Els buits interns no s’integren.")
        note.setWordWrap(True)
        frac_layout.addWidget(note)
        frac_layout.addWidget(self._frac_table)
        self._detail_tabs.addTab(tab_frac, "Fraccions")
        self._frac_tab_idx = 1

        detail_layout.addWidget(self._detail_tabs, 1)
        self._main_splitter.addWidget(self._detail_frame)

        self._main_splitter.setSizes([520, 600])
        self._main_splitter.setStretchFactor(0, 45)
        self._main_splitter.setStretchFactor(1, 55)
        layout.addWidget(self._main_splitter, 1)

        # ─── Vista global col·lapsable ───
        self._global_collapsible = self._build_collapsible("Vista global de la seqüència")
        self._global_collapsible["frame"].setVisible(False)

        if HAS_MATPLOTLIB:
            # Bar chart agregat
            self._global_fig = Figure(figsize=(10, 3.5), dpi=100)
            self._global_fig.set_facecolor("#FAFAFA")
            self._global_canvas = FigureCanvas(self._global_fig)
            self._global_canvas.setMinimumHeight(260)
            self._global_collapsible["content_layout"].addWidget(self._global_canvas)
        layout.addWidget(self._global_collapsible["frame"])

        layout.addStretch()
        self._scroll.setWidget(content)

    def _build_collapsible(self, title):
        """Frame col·lapsable amb header clicable."""
        frame = QFrame()
        frame.setStyleSheet(
            "QFrame { border: 1px solid #E0E0E0; border-radius: 4px; }")
        fl = QVBoxLayout(frame)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.setSpacing(0)

        btn = QPushButton(f"▶ {title}")
        btn.setStyleSheet(
            "QPushButton { border: none; text-align: left; padding: 6px 10px;"
            " font-size: 11px; font-weight: bold; color: #555;"
            " background: #F5F5F5; border-radius: 4px; }"
            "QPushButton:hover { background: #E8E8E8; }")
        fl.addWidget(btn)

        content = QWidget()
        content.setVisible(False)
        cl = QVBoxLayout(content)
        cl.setContentsMargins(6, 6, 6, 6)
        fl.addWidget(content)

        def _toggle():
            vis = not content.isVisible()
            content.setVisible(vis)
            btn.setText(f"{'▼' if vis else '▶'} {title}")

        btn.clicked.connect(_toggle)
        return {"frame": frame, "toggle_btn": btn,
                "content": content, "content_layout": cl}

    # ─────────────────────────────────────────────────────────── API ─────

    def reset(self):
        """Buida el panell en canviar de SEQ (no ha de quedar res de l'anterior)."""
        self._analysis_result = None
        self._quantification_result = None
        self._selected_sample = None
        self.main_window._quant_job = None
        self._apply_btn.setEnabled(True)
        self._table.setRowCount(0)
        self._aux.setChecked(False)
        self._only_issues_cb.setChecked(False)
        self._frac_table.setRowCount(0)
        self._detail_title.setText("Selecciona una mostra a l'esquerra")
        self._rep_stats.setText("—")
        self._status_label.setText("")
        self._cal_info_label.setText("")
        self._pdf_btn.setEnabled(False)
        for fig_attr, canvas_attr in (("_rep_figure", "_rep_canvas"),
                                      ("_global_fig", "_global_canvas")):
            fig = getattr(self, fig_attr, None)
            if fig is not None:
                fig.clear()
                getattr(self, canvas_attr).draw_idle()
        self.empty_state.setVisible(True)
        self._header_frame.setVisible(False)
        self._main_splitter.setVisible(False)
        self._global_collapsible["frame"].setVisible(False)

    def load(self, analysis_result: dict):
        """Carrega el resultat d'Analitzar i prepara la UI."""
        self.reset()
        self._analysis_result = analysis_result
        if not analysis_result or not analysis_result.get("samples_grouped"):
            self.empty_state.setVisible(True)
            self._header_frame.setVisible(False)
            self._main_splitter.setVisible(False)
            self._global_collapsible["frame"].setVisible(False)
            return

        self.empty_state.setVisible(False)
        self._header_frame.setVisible(True)
        self._main_splitter.setVisible(True)
        self._global_collapsible["frame"].setVisible(True)

        from hpsec_results import invalidate_stale
        invalidate_stale(analysis_result, self.main_window.seq_path)
        self._update_cal_info()

        # Si la quantificació ja s'havia fet, mostrar directament
        if not analysis_result.get("quantification_pending", True):
            self._quantification_result = analysis_result
            self._pdf_btn.setEnabled(True)
            self._render_results()
        else:
            # Encara no s'ha quantificat — mostrar taula amb àrees + ppm pendent
            # Regla 3: ppm «pendent» fins que es prem Quantificar (o «Processar tot»)
            self._render_pending()

    # ────────────────────────────────────────────────── Header (recta) ────

    def _curve(self):
        from hpsec_results import curve_context
        result = self._analysis_result
        return curve_context(self.main_window.seq_path, result.get("method") or "COLUMN",
                             approval=(result.get("curve_context") or {}).get("approval"))

    def _update_cal_info(self):
        from html import escape
        ctx = self._curve()
        self._retro.setVisible(ctx["status"] == "review")
        from hpsec_incidents import history
        try:
            active = [x for x in history() if x["sequence"] == ctx["sequence"]
                      and x["status"] in ("observed","suspected")]
            self._incidents.setText(f"Incidències ({len(active)})…" if active else "Incidències…")
            self._incidents.setToolTip("\n".join(x["observation"] for x in active))
        except OSError:
            self._incidents.setToolTip("Registre no disponible")
        self._apply_btn.setEnabled(ctx["status"] != "blocked")
        groups=self._analysis_result["samples_grouped"]
        real=[g for g in groups.values() if g.get("sample_type")=="SAMPLE"]
        count=sum(bool((g.get("quantification") or {}).get("valid")) for g in real)
        header={"review":"Recta posterior pendent de confirmació","blocked":"Quantificació bloquejada",
                "applicable":"Recta vigent","retrospective":"Aplicació retrospectiva confirmada"}[ctx["status"]]
        self._apply_btn.setText("Previsualitza ppm" if ctx["status"]=="review" else "Quantificar")
        details = [ctx["mode"].upper(), ctx.get("acquired"), "Règim de resposta analítica", ctx.get("regime_id"),
                   ctx.get("id"), ctx["reason"]]
        if ctx.get("id"):
            details.extend([f"Vigent des de {ctx['valid_from']}", f"Pendent {ctx['rf']:.2f}",
                            f"intercept {ctx['intercept']:.2f}"])
        from hpsec_results import source_control
        lines=[f"<b>{escape(ctx.get('sequence') or '')} · {header}</b>   ·   {count} de {len(real)} mostres amb ppm finals",
               " · ".join(escape(str(s)) for s in details if s)]
        if ctx.get("sources"):
            lines.append("Origen · "+escape(", ".join(ctx["sources"])))
        controls=[]
        for name,g in self._analysis_result["samples_grouped"].items():
            if g.get("sample_type")!="KHP":
                continue
            q=g.get("quantification") or {}
            recovery=q.get("recovery_pct")
            status=("Origen de la recta. Sense recuperació independent." if source_control(ctx)
                    else f"Recuperació {recovery:.1f} %" if recovery is not None
                    else "Sense recuperació disponible")
            controls.append(escape(name)+" · "+status)
        if controls:
            lines.append("   |   ".join(controls))
        self._cal_info_label.setText("<br>".join(lines))

    def _confirm_retro(self):
        from PySide6.QtWidgets import QInputDialog
        from hpsec_results import approval_for
        ctx = self._curve()
        if ctx["status"] != "review":
            self._update_cal_info()
            return
        reason, ok = QInputDialog.getText(self, "Aplicació retrospectiva només a aquesta seqüència",
            f"{ctx['id']} · {ctx['mode']} · {ctx['regime_id']}\\n"
            f"Adquisició {ctx['acquired']} · Vigència des de {ctx['valid_from']}\\n"
            "Justifica l'aplicació retrospectiva. No es modifica el registre global.")
        if ok and reason.strip():
            self._run_quantify(approval=approval_for(ctx, reason))

    def _goto_global_calibration(self, _link=None):
        self.open_curves()

    def open_curves(self,run=None):
        from ..curve_mix import CurveMix
        from hpsec_results import curve_context, invalidate_stale
        from hpsec_workflow import same_sequence
        w=self.main_window
        data=run or self._analysis_result
        if not data or w.busy() or not same_sequence(data.get("seq_path"),w.seq_path):
            return
        path=w.seq_path
        mode=data["method"]
        ctx=curve_context(path,mode) if run else self._curve()
        dlg=CurveMix(self,path,mode,ctx)
        dlg.exec()
        result=dlg.published
        dlg.deleteLater()
        if path!=w.seq_path:
            return
        if result:
            if w.processed_data:
                invalidate_stale(w.processed_data,path)
            w.set_status("Recta desada · "+result,7000)
        if not run and self._analysis_result is w.processed_data:
            self.load(w.processed_data)

    def _run_quantify(self, *, approval=None):
        if self._worker and self._worker.isRunning():
            self._status_label.setText("Espera que acabi el càlcul en curs.")
            return
        if not self._analysis_result or self._analysis_result is not self.main_window.processed_data:
            self._on_quantify_error("Cal passar per Revisar primer.")
            return
        self._apply_btn.setEnabled(False)
        self._status_label.setText("Quantificant…")
        seq_path = getattr(self.main_window, "seq_path", None) \
            or self._analysis_result.get("seq_path")
        method = self._analysis_result.get("method", "COLUMN")
        mode = "BP" if method.upper() == "BP" else "COLUMN"
        from .worker import QuantifyWorker
        self._worker = QuantifyWorker(
            self._analysis_result, seq_path=seq_path, mode=mode)
        self._worker.approval = approval or (self._analysis_result.get("curve_context") or {}).get("approval")
        self._worker.completed.connect(self._on_quantify_completed)
        self._worker.error.connect(self._on_quantify_error)
        self._worker.progress.connect(self._on_quantify_progress)
        self._worker.launch(self.main_window)

    @Slot(str, int)
    def _on_quantify_progress(self, msg: str, pct: int):
        from hpsec_workflow import current_job
        if current_job(self.main_window, self.sender()):
            self._status_label.setText(f"{msg} ({pct}%)")

    @Slot(dict)
    def _on_quantify_completed(self, result: dict):
        from hpsec_workflow import commit_job
        try:
            result = commit_job(self.main_window, self.sender(), result)
        except Exception as exc:
            logger.exception("Quantificació no desada")
            self._on_quantify_error(f"No s'ha pogut desar. Torna a quantificar. {exc}")
            return
        if result is None:
            return
        self._quantification_result = result
        if result.get("curve_context"):
            self._update_cal_info()
        self._apply_btn.setEnabled((result.get("curve_context") or {}).get("status") != "blocked")
        self._pdf_btn.setEnabled(True)
        n = sum(1 for sg in result.get("samples_grouped", {}).values()
                if sg.get("sample_type")=="SAMPLE" and (sg.get("quantification") or {}).get("concentration_ppm_direct") is not None)
        self._status_label.setText(
            f"<span style='color:#22C55E'>✓ Quantificat ({n} mostres)</span>")
        if result.get("needs_review"):
            self._status_label.setText(f"Revisió pendent · {n} amb ppm finals")
        # Regla 3: l'índex de mostres s'actualitza en executar l'etapa (botó)
        try:
            from hpsec_samples_db import register_samples_from_analysis
            register_samples_from_analysis(result)
        except Exception as _e:
            logger.warning("Samples_Index: %s", _e)
        self._render_results()
        self.quantification_completed.emit(result)

    @Slot(str)
    def _on_quantify_error(self, msg: str):
        from hpsec_workflow import current_job
        from PySide6.QtCore import QThread
        if isinstance(self.sender(), QThread) and not current_job(self.main_window, self.sender()):
            return
        self.main_window._quant_job = None
        self._pdf_btn.setEnabled(False)
        wizard = getattr(self.main_window, "process_panel", None)
        if wizard:
            wizard._process_all = False
            wizard._set_tab_state(3, "error")
        self._apply_btn.setEnabled(bool(self._analysis_result) and self._curve()["status"]!="blocked")
        self._status_label.setText(
            f"<span style='color:#EF4444'>✗ Error: {msg}</span>")

    def _open_report(self):
        wizard=getattr(self.main_window,"process_panel",None)
        if wizard and hasattr(wizard,"export_panel"):
            wizard.export_panel.open_report()
        else:
            from ..export_panel import ExportPanel
            panel=ExportPanel(self.main_window)
            panel.open_report()
            panel.deleteLater()

    def _render_pending(self):
        """Estat pre-quantificació: mostra taula amb àrees, ppm en blanc."""
        self._populate_table(pending=True)


    def _render_results(self):
        self._populate_table(pending=False)
        # Si hi havia selecció prèvia, mantenir-la; sinó la primera
        if self._table.rowCount() > 0 and not self._detail_frame.isHidden():
            if not self._table.currentItem():
                groups=self._analysis_result.get("samples_grouped",{})
                first=next((i for i in range(self._table.rowCount())
                            if self._table.item(i,0) and groups.get(self._table.item(i,0).text(),{}).get("sample_type")=="SAMPLE"),0)
                self._table.selectRow(first)
        self._render_global_chart()

    def _is_bp(self):
        method = (self._analysis_result or {}).get("method", "COLUMN") if self._analysis_result else "COLUMN"
        return method.upper() == "BP"

    def _populate_table(self, pending=False):
        samples = (self._analysis_result or {}).get("samples_grouped", {})
        # Filtrar mostres no-KHP
        rows = [(name, sg) for name, sg in samples.items()
                if sg.get("sample_type") != "KHP"]

        headers = ["Mostra", "n", "ppm final", "RSD%", "Origen", "Provisional", "DAD", "Àrea DOC"]
        self._table.setColumnCount(len(headers))
        self._table.setHorizontalHeaderLabels(headers)
        self._table.setRowCount(len(rows))

        for r, (name, sg) in enumerate(rows):
            q = sg.get("quantification") or {}
            stats = q.get("statistics") or {}
            sd = stats.get("direct") or {}

            if pending:
                q, sd = {}, {}
                if sg.get("sample_type")=="SAMPLE":
                    from hpsec_results import resolve_signal
                    q=resolve_signal(sg,self._analysis_result["method"])
            final = q.get("concentration_ppm_direct")
            preview = q.get("provisional_ppm")
            from hpsec_display import ppm as fmt
            rsd = sd.get("rsd_pct")
            rsd_txt = "—" if rsd is None else f"{rsd:.1f}".replace(".",",")
            origin = {"mean": "Mitjana", "composed": "Composta", "excluded": "Exclosa",
                      "single": f"R{q.get('selected_replica')}", "pending": "Revisa"}
            label = origin.get(q.get("decision"), "Pendent" if pending else "Històric")
            estat_color = "#b45309" if final is None else "#13705a"
            cells = [name, sd.get("n", "—"), fmt(final), rsd_txt, label,
                     fmt(preview), (sg.get("selected") or {}).get("dad") or "—"]
            area=(q.get("doc_areas") or {}).get("total")
            cells.append(f"{area:.2f}".replace(".",",") if area is not None else "—")
            for c, val in enumerate(cells):
                item = QTableWidgetItem(str(val))
                if c == 4:
                    item.setForeground(QBrush(QColor(estat_color)))
                item.setToolTip(q.get("reason", ""))
                # Marca RSD alt
                if c == 3 and rsd_txt not in ("—",):
                    try:
                        rsd_v = float(rsd)
                        if rsd_v > 10:
                            item.setForeground(QBrush(QColor("#EF4444")))
                        elif rsd_v > 5:
                            item.setForeground(QBrush(QColor("#d4a017")))
                    except ValueError:
                        pass
                if c >= 1:
                    item.setTextAlignment(Qt.AlignCenter)
                self._table.setItem(r, c, item)

        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        for i in range(1, len(headers)):
            header.setSectionResizeMode(i, QHeaderView.ResizeToContents)

        # Habilitar/deshabilitar tab Fraccions segons mètode
        if self._is_bp():
            self._detail_tabs.setTabEnabled(self._frac_tab_idx, False)
        else:
            self._detail_tabs.setTabEnabled(self._frac_tab_idx, True)

        self._apply_issue_filter()

    # --- Filtre "només mostres amb avisos" -------------------------------
    def _flagged_sample_names(self) -> set:
        """Mostres amb warning/blocker (anomalies d'anàlisi) o quantificació no vàlida."""
        flagged = set()
        try:
            from hpsec_warnings import collect_sample_issues, samples_with_issues
            data = self._analysis_result or {}
            flagged |= samples_with_issues(collect_sample_issues(data), "warning")
        except Exception:
            pass
        for name, sg in (self._analysis_result or {}).get("samples_grouped", {}).items():
            q = sg.get("quantification") or {}
            if q.get("valid") is False or q.get("provisional_ppm") is not None:
                flagged.add(name)
        return flagged

    def _apply_issue_filter(self):
        table = getattr(self, "_table", None)
        if table is None:
            return
        on = getattr(self, "_only_issues_cb", None) is not None and self._only_issues_cb.isChecked()
        flagged = self._flagged_sample_names() if on else set()
        groups=(self._analysis_result or {}).get("samples_grouped",{})
        visible=[]
        for row in range(table.rowCount()):
            item=table.item(row,0)
            if not item:
                continue
            name=item.text()
            aux=groups.get(name,{}).get("sample_type")!="SAMPLE"
            hidden=(on and name not in flagged) or (aux and not self._aux.isChecked())
            table.setRowHidden(row,hidden)
            if not hidden:
                visible.append(row)
        self._detail_frame.setVisible(bool(visible))
        if visible and table.currentRow() not in visible:
            table.setCurrentCell(visible[0],0)
        elif visible:
            self._on_table_selection()

    def set_flagged_samples(self, names):
        self._flagged_samples = set(names or [])

    def toggle_issue_filter(self):
        if getattr(self, "_only_issues_cb", None) is not None:
            self._only_issues_cb.setChecked(not self._only_issues_cb.isChecked())

    def _on_table_selection(self):
        items = self._table.selectedItems()
        if not items:
            return
        row = items[0].row()
        name_item = self._table.item(row, 0)
        if not name_item:
            return
        name = name_item.text()
        self._selected_sample = name
        self._render_detail(name)

    def _render_detail(self, sample_name: str):
        sg = (self._analysis_result or {}).get("samples_grouped", {}).get(sample_name)
        if not sg:
            return
        self._detail_title.setText(sample_name)
        q = {} if self._analysis_result.get("quantification_pending") else sg.get("quantification") or {}
        per_rep = q.get("per_replica") or {}
        stats = q.get("statistics") or {}

        # ─── Tab 1: per rèplica ───
        bars = {k: v for k, v in per_rep.items() if v.get("ppm_direct") is not None}
        if HAS_MATPLOTLIB and bars:
            self._draw_replica_bars(bars, sample_data=sg,
                                     selected=q.get("selected_replica"))
        elif HAS_MATPLOTLIB:
            self._rep_figure.clear()
            ax = self._rep_figure.add_subplot(111)
            ax.text(0.5, 0.5, "Sense rèpliques quantificades",
                    ha="center", va="center", color="#888",
                    transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            self._rep_canvas.draw_idle()

        # Estadística
        if stats:
            sd = stats.get("direct") or {}
            parts = []
            from html import escape
            from hpsec_display import ppm as format_ppm
            if sd.get("mean") is not None:
                rsd = sd.get("rsd_pct")
                rsd_txt = f"&nbsp;&nbsp;<i>RSD={rsd:.1f}%</i>".replace(".",",") if rsd is not None else ""
                parts.append(
                    f"<b>Mitjana descriptiva</b> · {escape(format_ppm(sd['mean']))} ± {escape(format_ppm(sd.get('sd')))} "
                    f"(n={sd.get('n', 0)}){rsd_txt}")
            from hpsec_review import reason_text
            parts.append(escape(reason_text(q.get("reason") or "")))
            for key, entry in per_rep.items():
                global_val = entry.get("ppm_direct")
                local_val = entry.get("local_ppm")
                text = f"R{key} · global " + (format_ppm(global_val) if global_val is not None else "—")
                text += " · local de control " + (format_ppm(local_val) if local_val is not None else "—")
                parts.append(escape(text))
            for key, reason in (q.get("excluded_replicas") or {}).items():
                parts.append(escape(f"R{key} · {reason}"))
            sel_rep = q.get("selected_replica")
            if sel_rep:
                parts.append(f"<i>Rèplica final: R{sel_rep}</i>")
            self._rep_stats.setText("<br>".join(parts) if parts else "—")
        else:
            self._rep_stats.setText("Sense estadística disponible")

        # ─── Tab 2: fraccions ───
        if not self._is_bp():
            self._populate_fractions_table(dict(sg, quantification=q))

    def _draw_replica_bars(self, per_rep: dict, sample_data: dict = None,
                            selected: str = None):
        """Bar stacked: alçada = ppm Direct total, segments per fracció
        (proporcionals a les àrees integrades).

        Per BP (sense fraccions), una sola barra plena en color BB-blau.
        """
        self._rep_figure.clear()
        ax = self._rep_figure.add_subplot(111)

        keys = sorted(per_rep.keys(),
                      key=lambda x: (int(x) if str(x).isdigit() else 999))
        if not keys:
            ax.text(0.5, 0.5, "Sense rèpliques quantificades",
                    ha="center", va="center", color="#888", transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([])
            self._rep_canvas.draw_idle()
            return

        # Fer servir exclusivament el repartiment calculat pel motor.
        from hpsec_config import get_config
        order = [name for name, _ in get_config().get_all_fractions()]
        is_bp = self._is_bp()

        labels = []
        ppm_direct_total = []
        # Per cada fracció, llista de ppm per cada rèplica (mateix ordre que keys)
        frac_ppm = {fn: [] for fn in order}
        residual, unavailable = [], []
        exterior, between = [], []

        for k in keys:
            v = per_rep[k] or {}
            sib = v.get("source_label", "")
            labels.append(f"R{k}[{sib}]" if sib else f"R{k}")
            p_d = v.get("ppm_direct") or 0
            ppm_direct_total.append(p_d)

            if not is_bp:
                balance = v.get("fraction_balance")
                for fn in order:
                    frac_ppm[fn].append((v.get("fractions") or {}).get(fn, 0) if balance else 0)
                outside = (balance or {}).get("outside_ppm") or {}
                exterior.append(outside.get("before",0)+outside.get("after",0))
                between.append(outside.get("between",0))
                residual.append(balance["unassigned_ppm"] if balance and not outside else 0)
                unavailable.append(0 if balance else p_d)

        x = list(range(len(labels)))
        w = 0.55

        # Stacked bars per fracció — colors del FRACTION_COLORS
        bottom = [0] * len(x)
        bars_per_frac = {}
        if is_bp:
            # BP: una sola barra plena, no stacked
            bars_per_frac["BP"] = ax.bar(x, ppm_direct_total, w,
                                          color="#2563EB", alpha=0.85,
                                          label="DOC (BP)")
        else:
            for fn, vals in [*frac_ppm.items(), ("Exterior", exterior),
                             ("Entre finestres", between), ("Sense assignar", residual),
                             ("Sense desglossament", unavailable)]:
                if not any(vals):
                    continue
                bars = ax.bar(x, vals, w, bottom=bottom,
                              color=FRACTION_COLORS.get(fn, "#888"),
                              alpha=0.88, label=fn,
                              edgecolor="white", linewidth=0.5)
                bars_per_frac[fn] = bars
                bottom = [b + v for b, v in zip(bottom, vals)]

        # Etiqueta ppm Direct total a sobre de cada barra
        for i, ptot in enumerate(ppm_direct_total):
            if ptot:
                ax.text(i, ptot * 1.02, f"{ptot:.2f}",
                        ha="center", va="bottom", fontsize=9,
                        fontweight="bold", color="#2c3e50")

        # Marca rèplica seleccionada amb un fons subtil
        if selected and str(selected) in keys:
            sel_idx = keys.index(str(selected))
            ax.axvspan(sel_idx - w/2 - 0.05, sel_idx + w/2 + 0.05,
                       alpha=0.06, color="#2563EB", zorder=0)
            # I etiqueta sota la barra
            ax.text(sel_idx, -max(ppm_direct_total) * 0.05 if ppm_direct_total else 0,
                    "★ sel", ha="center", va="top",
                    fontsize=8, color="#2563EB", style="italic")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("ppm DOC", fontsize=9)
        if not ((sample_data or {}).get("quantification") or {}).get("valid"):
            ax.set_title("Rèpliques · valors provisionals", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(True, axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Llegenda compacta: fraccions principals
        handles, leg_labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, leg_labels, fontsize=7, loc="upper center",
                      bbox_to_anchor=(0.5,-0.14),frameon=False,ncol=min(len(handles), 4))
        self._rep_figure.subplots_adjust(left=.16,right=.96,bottom=.28 if handles else .14,top=.83)
        self._rep_canvas.draw_idle()

    def _populate_fractions_table(self, sg: dict):
        """Les rèpliques són diagnòstiques. El resultat ve de la decisió DOC."""
        q = sg.get("quantification") or {}
        per_rep = q.get("per_replica") or {}
        final = q.get("doc_areas") or {}
        replicas_full = sg.get("replicas") or {}
        from hpsec_config import get_config
        config = get_config()
        order = [name for name, _ in config.get_all_fractions()]
        parents = {name: parent for name, (parent, _, _) in config.get_all_subzones().items()}
        fields = set(final)
        for key in per_rep:
            fields.update(((replicas_full.get(key) or {}).get("areas") or {}).get("DOC") or {})
        frac_keys = [name for name in order if name in fields]
        frac_keys += [name for name in parents if name in fields]
        balance = q.get("fraction_balance") if q.get("valid") else None
        windows = final.get("window_balance")
        outside = {"Exterior anterior":"before", "Exterior posterior":"after",
                   "Entre finestres":"between"} if windows else {}
        values = {}
        if balance:
            values.update(q["fractions"])
            values.update(balance["subzones"])
            values["Total"] = q["concentration_ppm_direct"]
            if windows:
                values.update({k:balance["outside_ppm"][code] for k,code in outside.items()})
            else:
                values["Sense assignar"] = balance["unassigned_ppm"]
                frac_keys.append("Sense assignar")
        if windows or balance:
            frac_keys.extend([*outside, "Total"])

        rep_keys = sorted(per_rep.keys(), key=lambda x: (int(x) if x.isdigit() else 999))
        headers = ["Fracció"] + [f"R{k}" for k in rep_keys] + ["Àrea final", "% total / pare", "Cobertura", "Buit intern (s)", "DOC (ppm)"]
        self._frac_table.setColumnCount(len(headers))
        self._frac_table.setHorizontalHeaderLabels(headers)
        self._frac_table.setRowCount(len(frac_keys))

        for r, fk in enumerate(frac_keys):
            # Indentar subzones per claredat visual
            display_name = f"  └─ {fk}" if fk in parents else fk
            name_item = QTableWidgetItem(display_name)
            if fk in order:
                color = FRACTION_COLORS.get(fk, "#555")
                f = QFont(); f.setBold(True)
                name_item.setFont(f)
                name_item.setForeground(QBrush(QColor(color)))
            elif fk in parents:
                parent = parents.get(fk)
                color = FRACTION_COLORS.get(parent, "#888")
                name_item.setForeground(QBrush(QColor(color)))
            self._frac_table.setItem(r, 0, name_item)

            for c, rk in enumerate(rep_keys, start=1):
                rd = replicas_full.get(rk) or {}
                areas = per_rep[rk].get("doc_areas") or (rd.get("areas") or {}).get("DOC") or {}

                v = areas.get("total" if fk == "Total" else fk)
                if fk in outside:
                    v = (areas.get("window_balance") or {}).get(outside[fk])
                if fk == "Sense assignar":
                    v = (per_rep[rk].get("fraction_balance") or {}).get("unassigned_area")
                txt = f"{v:.1f}" if v is not None else "—"
                item = QTableWidgetItem(txt)
                item.setTextAlignment(Qt.AlignCenter)
                self._frac_table.setItem(r, c, item)

            area = final.get(fk)
            pct = final.get(f"{fk}_pct")
            coverage = gap = "—"
            if windows and fk in windows["bounds"]:
                left, right = windows["bounds"][fk]
                duration = windows["measured_min"][fk]
                coverage = f"{100*duration/(right-left):.1f}%"
                gap = f'{60*windows["missing_internal_min"][fk]:.1f}'
            if fk in outside:
                area = windows[outside[fk]]
                pct = 100*area/final["total"] if final["total"] else None
            elif fk == "Sense assignar":
                area, pct = balance["unassigned_area"], balance["unassigned_pct"]
            elif fk == "Total":
                area, pct = final["total"], 100.
            elif fk in (final.get("excluded_fractions") or ()):
                pct = None
            area_txt = f"{area:.1f}" if area is not None else "—"
            pct_txt = f"{pct:.1f}%" if pct is not None else "—"
            m_item = QTableWidgetItem(area_txt)
            m_item.setTextAlignment(Qt.AlignCenter)
            p_item = QTableWidgetItem(pct_txt)
            p_item.setTextAlignment(Qt.AlignCenter)
            from hpsec_display import ppm
            ppm_item = QTableWidgetItem(ppm(values.get(fk)))
            ppm_item.setTextAlignment(Qt.AlignCenter)
            self._frac_table.setItem(r, len(headers) - 5, m_item)
            self._frac_table.setItem(r, len(headers) - 4, p_item)
            for col, text in [(-3,coverage),(-2,gap)]:
                cell = QTableWidgetItem(text)
                cell.setTextAlignment(Qt.AlignCenter)
                self._frac_table.setItem(r, len(headers)+col, cell)
            self._frac_table.setItem(r, len(headers) - 1, ppm_item)

        header = self._frac_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        for i in range(1, len(headers)):
            header.setSectionResizeMode(i, QHeaderView.ResizeToContents)

    # ─────────────────────────────────────────── Global aggregate chart ───

    def _render_global_chart(self):
        if not HAS_MATPLOTLIB or not self._quantification_result:
            return
        self._global_fig.clear()
        ax = self._global_fig.add_subplot(111)
        samples = self._quantification_result.get("samples_grouped", {})
        names, means, sds = [], [], []
        for name, sg in samples.items():
            if sg.get("sample_type") != "SAMPLE":
                continue
            q = sg.get("quantification") or {}
            stats = (q.get("statistics") or {}).get("direct") or {}
            m = q.get("concentration_ppm_direct")
            if m is None:
                continue
            names.append(name[:18])
            means.append(m)
            sds.append((stats.get("sd") or 0) if q.get("decision") == "mean" else 0)
        if not names:
            ax.text(0.5, 0.5, "Sense mostres quantificades",
                    ha="center", va="center", color="#888", transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([])
        else:
            x = list(range(len(names)))
            ax.bar(x, means, yerr=sds, capsize=3,
                   color="#2563EB", alpha=0.85, ecolor="#1D4ED8")
            ax.set_xticks(x)
            ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
            ax.set_ylabel("ppm DOC final (SD si mitjana)", fontsize=9)
            ax.grid(True, axis="y", alpha=0.3)
            ax.tick_params(labelsize=8)
        try:
            self._global_fig.tight_layout()
        except Exception:
            pass
        self._global_canvas.draw_idle()
