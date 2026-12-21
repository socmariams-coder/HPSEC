"""Edició explícita d'un tram del DOC Direct d'una rèplica."""
import numpy as np
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QComboBox,
                               QCheckBox,QPushButton,QLabel,QLineEdit)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from hpsec_flank import edit, preview, flank_applied
from hpsec_temporal import limits


class FlankDialog(QDialog):
    def __init__(self,name,group,mode,parent=None):
        super().__init__(parent)
        self.group,self.mode = group,mode
        self.setWindowTitle(f"{name} · Flanc DOC Direct")
        self.resize(900,550)
        layout = QVBoxLayout(self)
        self.selector = QComboBox()
        for k,r in group["replicas"].items():
            if r.get("t_doc") is not None and r.get("y_doc_net") is not None:
                self.selector.addItem(f"R{k}",k)
        options = QHBoxLayout()
        layout.addLayout(options)
        self.smooth = QCheckBox("Suavitza localment (PCHIP)")
        self.pair = QCheckBox("Dos flancs")
        for w in (self.selector,self.smooth,self.pair):
            options.addWidget(w)
        help_text = QLabel("Amplia el flanc, desactiva el zoom i marca dos punts sans. "
            "Per a dos flancs marca dues parelles. Cada tram substitueix només els punts interiors. Un clic més reinicia la selecció. "
            "PCHIP utilitza també el punt exterior de cada costat. Evita incloure el cim. Els avisos es mantenen.")
        help_text.setWordWrap(True)
        layout.addWidget(help_text)
        self.canvas = FigureCanvasQTAgg(Figure(layout="constrained"))
        self.ax = self.canvas.figure.subplots()
        self.toolbar = NavigationToolbar2QT(self.canvas,self)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas,1)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.reason = QLineEdit()
        self.reason.setPlaceholderText("Motiu de la correcció")
        layout.addWidget(self.reason)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.apply_btn = QPushButton("Aplica al flanc")
        self.undo_btn = QPushButton("Desfés el flanc")
        cancel = QPushButton("Cancel·la")
        for btn in (self.undo_btn,cancel,self.apply_btn):
            btn.setAutoDefault(False)
            row.addWidget(btn)
        cancel.clicked.connect(self.reject)
        self.undo_btn.clicked.connect(lambda: self.commit(True))
        self.apply_btn.clicked.connect(lambda: self.commit(False))
        self.reason.textChanged.connect(self.enable)
        self.canvas.mpl_connect("button_press_event",self.pick)
        self.selector.currentIndexChanged.connect(self.reset)
        self.pair.toggled.connect(self.reset)
        self.smooth.toggled.connect(self.reset)
        self.reset()

    def enable(self):
        self.apply_btn.setEnabled(self.valid and bool(self.reason.text().strip()))

    def reset(self):
        self.valid = False
        self.anchors = []
        self.reason.clear()
        self.enable()
        self.ax.clear()
        self.rep = self.group["replicas"].get(self.selector.currentData(),{})
        self.undo_btn.setEnabled(flank_applied(self.rep))
        self.status.setText("Marca els dos extrems del tram.")
        self.markers = []
        if not self.rep:
            self.status.setText("No hi ha traça DOC.")
            return
        if self.rep.get("y_doc_net_original") is not None:
            self.status.setText("Desfés la reparació activa abans de fer-ne una altra.")
        from hpsec_native import source
        try:
            t,y = source(self.rep)
        except ValueError as exc:
            self.status.setText(str(exc))
            self.rep = {}
            return
        gaps=np.flatnonzero(np.diff(t)>limits()["gap_factor"]*np.median(np.diff(t)))+1
        t,y = np.insert(t,gaps,np.nan),np.insert(y,gaps,np.nan)
        self.ax.plot(t,y,color="#185779",lw=1.2)
        self.ax.set(xlabel="Temps local (min)",ylabel="DOC net natiu")
        self.toolbar.update()
        self.canvas.draw_idle()

    def pick(self,event):
        if (self.toolbar.mode or event.inaxes!=self.ax or event.button!=1
                or not self.rep or self.rep.get("y_doc_net_original") is not None):
            return
        if len(self.anchors)==(4 if self.pair.isChecked() else 2):
            for line in self.markers:
                line.remove()
            self.markers.clear()
            self.anchors.clear()
        t = np.asarray(self.rep["t_doc"])
        self.valid = False
        self.enable()
        if not t[0]<=event.xdata<=t[-1]:
            return
        x = float(t[np.argmin(abs(t-event.xdata))])
        self.anchors.append(x)
        self.markers.append(self.ax.axvline(x,color="#a4410c",ls=":"))
        self.valid = False
        self.status.setText(f"{x:.4f} min · Marca l’altre extrem.")
        if len(self.anchors)==2 and self.pair.isChecked():
            self.status.setText("Marca ara els dos extrems de l’altre flanc.")
        if len(self.anchors)==(4 if self.pair.isChecked() else 2):
            self.first = sorted(self.anchors[:2])
            self.second = sorted(self.anchors[2:]) or None
            try:
                values,_,info = preview(self.rep,*self.first,self.mode,
                                        smooth=self.smooth.isChecked(),second=self.second)
                for section in [info]+([info["second"]] if self.second else []):
                    inside = (t>=section["anchor_left"][0]) & (t<=section["anchor_right"][0])
                    self.markers.extend(self.ax.plot(t[inside],values[inside],"o-",ms=4,color="#cf550c",lw=2))
                intervals = " · ".join(f"{a:.4f} – {b:.4f}" for a,b in
                                        [self.first]+([self.second] if self.second else []))
                a,b = info["area_before"],info["area_after"]
                self.status.setText(f"{intervals} min · "
                    f"{info['points']} punts · Àrea de la rèplica {a:.4f} → {b:.4f} (Δ {b-a:+.4f})")
                self.valid = True
            except ValueError as exc:
                self.status.setText(str(exc))
        self.enable()
        self.canvas.draw_idle()

    def commit(self,undo):
        try:
            edit(self.group,self.selector.currentData(),self.mode,
                 None if undo else self.first,self.reason.text(),smooth=self.smooth.isChecked(),
                 second=None if undo else self.second)
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.accept()
