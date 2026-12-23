"""Gestió de les rectes Direct de Quantificar."""
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,
                               QInputDialog,QMessageBox,QTableWidgetItem,QHeaderView,QCheckBox)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
import hpsec_curve_mix as mix
from .workdesk import table
from .calibration_review import number


class ReadPoints(QThread):
    ready=Signal(list,str)

    def run(self):
        try:
            self.ready.emit(mix.catalog(*self.args),"")
        except Exception as exc:
            self.ready.emit([],str(exc))


class CurveMix(QDialog):
    def __init__(self,parent,path,mode,ctx,points=None):
        super().__init__(parent)
        self.setWindowTitle("Quantificar · Rectes de calibració")
        self.resize(1170,790)
        self.ctx=ctx
        self.mode=mode
        self.rid=ctx.get("regime_id")
        self.ref=mix.hc.load_calibration_reference() or {}
        self.rows=[]
        self.published=None
        self.fit=None
        self.reader=None
        box=QVBoxLayout(self)
        box.setContentsMargins(18,14,18,14)
        def label(value,style=""):
            w=QLabel(value)
            w.setTextFormat(Qt.PlainText)
            w.setWordWrap(True)
            w.setStyleSheet(style)
            box.addWidget(w)
            return w
        label(f"Rectes de calibració   ·   {mode}   ·   {self.rid or 'Sense règim'}   ·   {ctx.get('sequence') or ''}",
              "background:#163b51;color:white;padding:11px;font-size:17px;font-weight:bold")
        label("Marca els punts que vols combinar. Cada fila aporta una àrea de KHP Direct. Els punts de l’estudi només permeten simulacions.")
        self.grid=table(["Tria","Seqüència","Data","Tipus","ppm C","µL","µg C","Rèpliques","Àrea DOC","Error %","Rec. sim. %","Origen"])
        self.grid.verticalHeader().setDefaultSectionSize(30)
        self.grid.horizontalHeader().setSectionResizeMode(1,QHeaderView.Stretch)
        self.grid.horizontalHeader().setSectionResizeMode(11,QHeaderView.ResizeToContents)
        self.grid.horizontalHeader().setMinimumSectionSize(64)
        self.grid.setMinimumHeight(190)
        self.grid.itemChanged.connect(self.update_fit)
        box.addWidget(self.grid,4)
        self.overlay=QCheckBox("Superposa la recta de cada seqüència amb els punts marcats")
        self.overlay.toggled.connect(lambda _:self.update_fit())
        box.addWidget(self.overlay)
        self.summary=label("Llegint els patrons de Verificar…","color:#07594e;font-size:15px;font-weight:bold")
        self.plot=FigureCanvasQTAgg(Figure(figsize=(8,2.4),layout="constrained"))
        self.plot.setMinimumHeight(165)
        box.addWidget(self.plot,3)
        label("Ajust per mínims quadrats amb intercept lliure. Error de concentració respecte del valor nominal. Recuperació simulada només per a seqüències externes dins del tram ajustat.")
        self.note=label("","background:#e6eff3;color:#193e51;padding:8px")
        bar=QHBoxLayout()
        box.addLayout(bar)
        def btn(name,fn):
            w=QPushButton(name)
            w.clicked.connect(fn)
            bar.addWidget(w)
            return w
        self.clear_btn=btn("Desmarca-ho tot",lambda:self.select([]))
        self.restore_btn=btn("Recupera esborrany",self.restore)
        self.save_btn=btn("Desa esborrany",self.save)
        bar.addStretch()
        self.activate=btn("Activa la recta…",self.publish)
        self.activate.setObjectName("primary")
        self.close_btn=btn("Tanca",self.reject)
        for w in self.findChildren(QPushButton):
            w.setAutoDefault(False)
        self.activate.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.restore_btn.setEnabled(False)
        if points is not None or not self.rid:
            self.fill(points or [],"")
        else:
            self.reader=ReadPoints(self)
            self.reader.args=mode,self.rid,self.ref
            self.reader.ready.connect(self.fill)
            self.reader.start()

    def done(self,result):
        if self.reader and self.reader.isRunning():
            self.reader.wait()
        super().done(result)

    def fill(self,points,error):
        self.rows=points
        self.grid.blockSignals(True)
        self.grid.setRowCount(len(points))
        for i,p in enumerate(points):
            kind="CAL" if "CAL" in p["seq"].upper().split("_") else "Control"
            values=["",p["seq"],p["date"],kind,number(p["ppm"]),number(p["volume"],0),
                    number(p["volume"]*p["ppm"]/1000,3)," + ".join("R"+str(x) for x in p["replicas"]),
                    number(p["area"]),"—","—","Estudi" if p.get("study") else "Verificar"]
            for j,value in enumerate(values):
                item=QTableWidgetItem(value)
                if j==0:
                    item.setFlags(Qt.ItemIsEnabled|Qt.ItemIsUserCheckable)
                    item.setCheckState(Qt.Unchecked)
                self.grid.setItem(i,j,item)
        self.grid.blockSignals(False)
        self.restore_btn.setEnabled(bool(points) and mix.draft_file(self.mode,self.rid).exists())
        self.update_fit()
        if not points:
            self.summary.setText(error or ("Sense règim únic per a aquesta data." if not self.rid
                                  else "Cap patró disponible. Comprova les seleccions a Verificar."))

    def select(self,points):
        self.grid.blockSignals(True)
        for i,p in enumerate(self.rows):
            self.grid.item(i,0).setCheckState(Qt.Checked if p in points else Qt.Unchecked)
        self.grid.blockSignals(False)
        self.update_fit()

    def save(self):
        try:
            mix.save_selection(self.chosen,self.mode,self.rid)
            self.restore_btn.setEnabled(True)
            self.note.setText("Esborrany desat per a aquest règim i mètode. La recta vigent es conserva.")
        except (OSError,ValueError) as exc:
            QMessageBox.warning(self,"Esborrany",str(exc))

    def restore(self):
        try:
            self.select(mix.restore_selection(self.rows,self.mode,self.rid))
        except (OSError,ValueError,TypeError,AttributeError) as exc:
            QMessageBox.warning(self,"Esborrany",str(exc))

    def update_fit(self,item=None):
        if item is not None and item.column()!=0:
            return
        self.chosen=[p for i,p in enumerate(self.rows) if self.grid.item(i,0).checkState()==Qt.Checked]
        self.save_btn.setEnabled(bool(self.chosen))
        self.fit=None
        self.activate.setEnabled(False)
        self.plot.figure.clear()
        ax=self.plot.figure.subplots()
        ax.set(xlabel="Carboni injectat (µg C)",ylabel="Àrea DOC")
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",color="#e2ecef")
        colors=["#08776e","#ce6724","#6358ab","#307fb1","#99566f"]
        for i,seq in enumerate(sorted({p["seq"] for p in self.chosen})):
            pts=[p for p in self.chosen if p["seq"]==seq]
            color=colors[i%len(colors)]
            if self.overlay.isChecked():
                try:
                    line=mix.proposal(pts,self.mode,self.rid,self.ref)
                except ValueError:
                    line=None
                if line:
                    masses=[p["ug_doc"] for p in line["points"]]
                    xs=[min(masses),max(masses)]
                    ax.plot(xs,[x*line["rf_mass_cal"]+line["intercept"] for x in xs],ls="--",color=color,lw=1.3)
            ax.scatter([p["ppm"]*p["volume"]/1000 for p in pts],[p["area"] for p in pts],
                       color=colors[i%len(colors)],label=seq,zorder=3)
        try:
            fit=self.fit=mix.proposal(self.chosen,self.mode,self.rid,self.ref)
            a,b=fit["rf_mass_cal"],fit["intercept"]
            masses=[p["ug_doc"] for p in fit["points"]]
            xs=[min(masses),max(masses)]
            ax.plot(xs,[x*a+b for x in xs],color="#173a52",label="Proposta")
            outside=[p for p in self.rows if mix.simulated_recovery(p,fit) is not None]
            if outside:
                ax.scatter([p["ppm"]*p["volume"]/1000 for p in outside],[p["area"] for p in outside],
                           marker="D",edgecolors="#974265",facecolors="none",label="Fora de l’ajust")
            if self.ctx.get("rf"):
                ax.plot(xs,[x*self.ctx["rf"]+self.ctx["intercept"] for x in xs],
                        color="#8595a3",ls="--",label=self.ctx["id"])
            quality="Només dues masses" if fit["n_levels"]==2 else "R² "+number(fit["r2"],5)
            self.summary.setText(f"{len(masses)} punts · {fit['n_levels']} masses · Àrea = {number(a)} × µg C {'−' if b<0 else '+'} {number(abs(b))}   ·   {quality}")
            reasons=mix.restrictions(fit,self.ref)
            if self.ctx.get("sequence") in fit["source"]["seq_references"]:
                reasons.append("La seqüència oberta és origen de la proposta.")
            self.note.setText(" ".join(reasons) or "Proposta sense activar. Es conservaran les rèpliques, les àrees i les dates d’origen.")
            self.activate.setEnabled(not mix.restrictions(fit,self.ref))
        except ValueError as exc:
            self.summary.setText(f"{len(self.chosen)} punts   ·   {exc}")
            self.note.setText(self.ctx.get("reason",""))
        for i,p in enumerate(self.rows):
            d=(self.fit or {}).get("diagnostics",{}).get(mix.key(p),{})
            self.grid.item(i,9).setText(number(d.get("bias_pct"),1))
            self.grid.item(i,10).setText(number(mix.simulated_recovery(p,self.fit),1))
            self.grid.item(i,10).setToolTip("Recuperació simulada només per a altres seqüències dins del tram ajustat.")
        if self.chosen:
            ax.legend(frameon=False,fontsize=8,ncol=2)
        self.plot.draw_idle()

    def publish(self):
        if not self.fit or not self.activate.isEnabled():
            return
        src=self.fit["source"]
        start,ok=QInputDialog.getText(self,"Vigència","Primer dia de vigència (AAAA-MM-DD)",text=src["acquired"])
        if not ok:
            return
        reason,ok=QInputDialog.getText(self,"Activar la recta","Motiu de l’activació")
        if not ok:
            return
        message=(f"{self.mode} · {self.rid} · {start}\n{self.summary.text()}\n"
                 f"Origen · {', '.join(src['seq_references'])}\n"
                 "Aquesta alta substituirà la referència vigent del mètode i règim des de la data indicada. "
                 "Les seqüències anteriors requereixen confirmació individual. Vols continuar?")
        if QMessageBox.question(self,"Confirma l’activació",message,QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:
            return
        try:
            self.published=mix.publish(self.chosen,self.mode,self.rid,start.strip(),reason)
        except (ValueError,OSError) as exc:
            QMessageBox.warning(self,"Recta sense activar",str(exc))
            return
        self.accept()
