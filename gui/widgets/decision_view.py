"""Revisió de la seqüència en el mateix espai de treball, sense diàlegs modals."""
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QComboBox,QLineEdit,
                              QSplitter,QMessageBox,QHeaderView,QInputDialog,QProgressDialog)
from gui.models.decisions import (ORIGIN,STAGES,snapshot,tasks,display_trace,candidate,commit)
from hpsec_results import resolve_signal
from hpsec_review import reason_text
from hpsec_warnings import classify_anomalies
from .studio import text,button,card,row,scroll,GREEN,INK,MUTED
from .workdesk import table,cell


def fmt(value,n=2):
    return "—" if value is None else f"{value:.{n}f}".replace(".",",")


class ReadAlignment(QThread):
    progress=Signal(int,str)

    def __init__(self,parent,source,task):
        super().__init__(parent)
        self.source=source
        self.task=task
        self.error=""
        self.result=None

    def run(self):
        from copy import deepcopy
        try:
            from hpsec_import import ensure_data_loaded
            data=deepcopy(self.source)
            data["data_deferred"]=True
            ensure_data_loaded(data,progress_callback=self.progress.emit)
            if data.get("bp_alignment"):
                self.result=data
            else:
                self.error=data.get("load_error") or "No s’ha pogut reconstruir el continu."
        except Exception as exc:
            self.error=str(exc)


class DecisionView(QWidget):
    def __init__(self,wizard):
        super().__init__()
        self.setObjectName("reading")
        self.wizard=wizard
        self.window=wizard.main_window
        self.current=None
        self.focus_key=None
        self.figure=None
        self.reader=None
        self.setMinimumSize(830,555)
        root=QVBoxLayout(self)
        root.setContentsMargins(16,12,16,14)
        top=row()
        self.heading=text("Decisions","title")
        top.addWidget(self.heading)
        self.info=text("","sub",True)
        top.addWidget(self.info,1)
        self.next_btn=button("Següent pendent",self.advance,"quiet","next")
        top.addWidget(self.next_btn)
        self.forward=button("Obrir Quantificar",lambda:wizard.leave_review(3),"primary","next")
        self.forward.setToolTip("Obrir l’etapa de quantificació")
        top.addWidget(self.forward)

        root.addLayout(top)
        split=QSplitter()
        split.setHandleWidth(12)
        split.setChildrenCollapsible(False)
        side,sl=card(12)
        side.setMinimumWidth(264)
        self.filter=QComboBox()
        self.filter.addItems(["Pendents i suggeriments","Totes les mostres","Patrons KHP","Recta de la seqüència"])
        self.filter.currentIndexChanged.connect(self.render)
        self.find=QLineEdit()
        self.find.setPlaceholderText("Cerca una mostra…")
        self.find.setClearButtonEnabled(True)
        self.find.textChanged.connect(self.render)
        sl.addWidget(self.filter)
        sl.addWidget(self.find)
        self.list=table(["Mostra","Acció"])
        self.list.currentCellChanged.connect(self.show_task)
        sl.addWidget(self.list)
        self.caption=text("","sub",True)
        sl.addWidget(self.caption)
        split.addWidget(side)
        self.content,dl=card(16,9)
        head=row()
        self.title=text("","heading")
        self.status=text("","sub",True)
        head.addWidget(self.title)
        head.addWidget(self.status,1)
        self.jump=button("Obrir etapa",self.navigate,"primary","next")
        head.addWidget(self.jump)
        dl.addLayout(head)
        self.reason=text("","",True)
        self.reason.setStyleSheet("background:#e6f4f1;color:#154f4b;border-radius:6px;padding:9px;")
        dl.addWidget(self.reason)
        self.summary=text("","title",True)
        dl.addWidget(self.summary)
        self.plot_host=QWidget()
        self.plot_host.setMinimumHeight(190)
        self.plot_layout=QVBoxLayout(self.plot_host)
        self.plot_layout.setContentsMargins(0,0,0,0)
        dl.addWidget(self.plot_host,2)
        self.detail=text("","sub",True)
        self.detail.setTextInteractionFlags(Qt.TextSelectableByMouse)
        dl.addWidget(self.detail)
        self.grid=table(["Rèplica","Àrea DOC","ppm de rèplica","Estat"])
        self.grid.setMinimumHeight(108)
        self.grid.setMaximumHeight(175)
        dl.addWidget(self.grid)
        self.tools=QWidget()
        line=row(self.tools)
        self.choice=QComboBox()
        self.choice.currentIndexChanged.connect(self.preview)
        line.addWidget(self.choice,1)
        self.save=button("Desar tria",self.decide,"primary")
        line.addWidget(self.save)
        for label,action in (("Cim","_on_review_repair"),("Flancs","_edit_flank"),("Compondre","_on_review_compose")):
            b=button(label,lambda _,fn=action:self.navigate(fn))
            line.addWidget(b)
        self.zoom=button("Ampliar pic",self.draw)
        self.zoom.setCheckable(True)
        line.addWidget(self.zoom)
        dl.addWidget(self.tools)
        self.hint=text("","sub",True)
        dl.addWidget(self.hint)
        self.history=text("","sub",True)
        self.history.setTextInteractionFlags(Qt.TextSelectableByMouse)
        dl.addWidget(self.history)
        area=scroll(self.content)
        area.setMinimumWidth(510)
        split.addWidget(area)
        split.setSizes([290,940])
        split.setStretchFactor(1,1)
        root.addWidget(split,1)

    def reload(self):
        self.live=self.window.processed_data
        self.heading.setText("Decisions")
        self.data=snapshot(self.live,self.window.seq_path)
        self.pending,self.other=tasks(self.data)
        self.all=self.pending+self.other
        self.groups=self.data["samples_grouped"]
        self.mode=self.data["method"]
        signal=sum(not t.advisory and t.stage!="quantify" for t in self.pending)
        calculation=sum(not t.advisory and t.stage=="quantify" for t in self.pending)
        self.info.setText(f"{signal} de senyal   ·   {calculation} de quantificació   ·   "
                          f"{sum(t.advisory for t in self.pending)} suggeriments")
        self.next_btn.setEnabled(any(not t.advisory for t in self.pending))
        if not self.pending and not self.filter.currentIndex():
            self.filter.setCurrentIndex(1)
        self.render()
        self.wizard.stages.sync()

    def render(self,*args):
        if not hasattr(self,"all"):
            return
        i=self.filter.currentIndex()
        pool=self.pending if i==0 else self.all
        self.items=[t for t in pool if (i==0 or (i==1 and t.sample and t.stage!="verify") or
                    (i==2 and t.stage=="verify") or (i==3 and not t.sample))
                    and self.find.text().casefold() in (t.sample or "Seqüència").casefold()]
        if i==3 and not self.items and not self.find.text():
            from hpsec_review import Task
            self.items=[Task("quantify","","")]
        self.list.blockSignals(True)
        self.list.clearContents()
        self.list.setRowCount(len(self.items))
        chosen=0
        for n,t in enumerate(self.items):
            if (t.stage,t.sample)==self.focus_key:
                chosen=n
            label=STAGES[t.stage]
            color="#91560c" if t in self.pending else GREEN
            if t.advisory:
                label="Suggeriment"
                color=MUTED
            elif t not in self.pending and t.stage=="analyze":
                label=ORIGIN.get(resolve_signal(self.groups[t.sample],self.mode)["decision"],"Mostra")
            self.list.setItem(n,0,cell(t.sample or "Seqüència",INK,True))
            item=cell(label,color)
            item.setToolTip(reason_text(t.reason))
            self.list.setItem(n,1,item)
        self.list.blockSignals(False)
        self.current=None
        self.content.setVisible(bool(self.items))
        self.caption.setText(f"{len(self.items)} entrades   ·   Les decisions es desen per mostra." if self.items else
                             "Cap entrada amb aquest filtre. Pots consultar totes les mostres.")
        if self.items:
            self.list.setCurrentCell(chosen,0)
            if self.current is None:
                self.show_task(chosen)

    def advance(self):
        priority=[t for t in self.pending if not t.advisory]
        if not priority:
            return
        i=(priority.index(self.current)+1)%len(priority) if self.current in priority else 0
        t=priority[i]
        self.find.clear()
        self.filter.setCurrentIndex(0)
        self.list.setCurrentCell(self.items.index(t),0)

    def show_task(self,i,*args):
        if not 0<=i<len(self.items):
            return
        t=self.current=self.items[i]
        self.focus_key=t.stage,t.sample
        group=self.groups.get(t.sample) or {}
        self.group=group
        q=group.get("quantification") or {}
        ctx=self.data.get("curve_context") or {}
        self.title.setText(t.sample or "Recta de resposta")
        self.status.setText("   ·   ".join(filter(None,[self.mode,ctx.get("regime_id"),ctx.get("acquired")])))
        self.jump.setText("Editar senyal" if t.stage=="analyze" else "Obrir "+STAGES[t.stage])
        sample=group.get("sample_type")=="SAMPLE"
        self.tools.setVisible(sample)
        self.plot_host.setVisible(sample)
        self.grid.setVisible(bool(group))
        self.history.clear()
        self.hint.clear()
        self.reason.setText(reason_text(t.reason or ctx.get("reason") or "Consulta les dades de la seqüència."))
        self.reason.setToolTip(t.reason)
        if not t.sample:
            self.summary.setText(ctx.get("id") or "Sense recta aplicada")
            self.detail.setText("\n\n".join([f"Adquisició   {ctx.get('acquired') or '—'}",
                f"Vigència des de   {ctx.get('valid_from') or '—'}",
                f"Règim   {ctx.get('regime_id') or '—'}",
                f"RF de massa   {fmt(ctx.get('rf'))}     ·     Intercept   {fmt(ctx.get('intercept'))}",
                "La confirmació de la recta es fa a Quantificar."]))
            return
        if not sample:
            ctrl=group.get("khp_control") or q.get("khp_control") or {}
            self.summary.setText(f"Àrea del patró   {fmt(ctrl.get('peak_area'))}     ·     Recuperació   {fmt(q.get('recovery_pct'))} %")
            self.detail.setText("Pic del patró Direct i referència del DAD. Revisa la selecció a Verificar.")
            self.grid.setHorizontalHeaderLabels(["Rèplica","Àrea del pic","DOC (min)","DAD 254 (min)"])
            peaks=ctrl.get("peaks") or []
            self.grid.setRowCount(len(peaks))
            for n,p in enumerate(peaks):
                for j,v in enumerate(("R"+p["replica"],fmt(p.get("area")),fmt(p.get("maximum")),fmt((p.get("anchor") or {}).get("dad")))):
                    self.grid.setItem(n,j,cell(v))
            return
        plan=resolve_signal(group,self.mode)
        self.plan=plan
        self.reason.setText(reason_text(t.reason or plan["reason"]))
        area=(plan.get("doc_areas") or {}).get("total")
        ppm=q.get("concentration_ppm_direct") if q.get("valid") else None
        prov=q.get("provisional_ppm")
        unit=(f"DOC final   {fmt(ppm,3)} ppm" if ppm is not None else
              f"DOC provisional   {fmt(prov,3)} ppm" if prov is not None else "Sense ppm finals")
        self.summary.setText(f"{ORIGIN[plan['decision']]}     ·     Àrea seleccionada   {fmt(area)}     ·     {unit}")
        self.grid.setHorizontalHeaderLabels(["Rèplica","Àrea DOC","ppm de rèplica","Estat"])
        self.grid.setRowCount(len(group["replicas"]))
        self.choice.blockSignals(True)
        self.choice.clear()
        self.choice.addItem("Tria del senyal…",None)
        self.choice.addItem("Automàtica","auto")
        for n,(k,r) in enumerate(group["replicas"].items()):
            diag=(q.get("per_replica") or {}).get(k) or {}
            raw=(r.get("areas") or {}).get("DOC") or {}
            alerts=classify_anomalies(r.get("anomalies") or [])
            info=plan["excluded_replicas"].get(k)
            if not info:
                info=" · ".join(reason_text(a.get("code","") if isinstance(a,dict) else a)
                               for a in alerts["blocker"]+alerts["warning"])
            if not info:
                info="Contribueix" if k in plan["contributors"] else "Sense bloqueig"
            for j,v in enumerate(("R"+k,fmt(diag.get("area_total",raw.get("total"))),fmt(diag.get("ppm_direct"),3),reason_text(info))):
                self.grid.setItem(n,j,cell(v))
            if k not in plan["excluded_replicas"]:
                self.choice.addItem("Només R"+k,k)
        self.choice.addItem("Excloure DOC","none")
        self.choice.blockSignals(False)
        self.save.setEnabled(False)
        self.hint.setText("Àrees i ppm individuals de diagnòstic. La tria DOC no modifica la rèplica DAD.")
        if self.live.get("is_sibling_merge"):
            self.hint.setText("Grup vinculat. Revisa cada seqüència d'origen abans d'editar-la.")
        history=[f"{h['time'][:16]}  ·  {h['previous']} → {h['choice']}  ·  {h['reason']}"
                 for h in (group.get("selected") or {}).get("doc_history",[])]
        for h in group.get("repair_history") or []:
            info=h.get("repair_info") or {}
            history.append(f"{str(h.get('timestamp',''))[:16]}  ·  R{h.get('replica','')}  ·  "
                           f"{info.get('method') or 'Edició DOC'}  {info.get('reason') or ''}")
        self.history.setText("\n".join(sorted(history,reverse=True)))
        self.history.setVisible(bool(history))
        self.zoom.setChecked(False)
        self.draw()

    def draw(self,*_):
        if not self.figure:
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
            self.figure=Figure(figsize=(6,2.4),dpi=100)
            self.canvas=FigureCanvasQTAgg(self.figure)
            self.plot_layout.addWidget(self.canvas)
        self.figure.clear()
        ax=self.figure.subplots()
        self.figure.subplots_adjust(left=.095,right=.98,top=.84,bottom=.22)
        reps=self.group["replicas"]
        first=None
        skipped=[]
        for n,(k,r) in enumerate(reps.items()):
            try:
                parts,offset=display_trace(r,first or r)
            except (TypeError,KeyError,ValueError):
                skipped.append("R"+k)
                continue
            if first is None:
                first=r
            color=("#00766b","#cf632e","#6461ad","#0978ac")[n%4]
            for j,p in enumerate(parts):
                x=np.asarray(p["t_min"])+offset
                ax.plot(x,p["doc"],lw=1.5,color=color,label="R"+k if j==0 else None)
        if ax.lines:
            if self.zoom.isChecked():
                peak=max(ax.lines,key=lambda l:max(l.get_ydata()))
                xx,yy=peak.get_data()
                high=xx[yy>=max(yy)*.7]
                if len(high):
                    padding=max(high[-1]-high[0],np.median(np.diff(xx))*5)
                    ax.set_xlim(high[0]-padding,high[-1]+padding)
            ax.legend(loc="lower left",bbox_to_anchor=(0,1),ncol=4,frameon=False,fontsize=9)
        else:
            ax.text(.5,.5,"Sense traces comparables",ha="center",transform=ax.transAxes)
        ax.set_ylabel("DOC net (ppb)",fontsize=9,color=INK)
        ax.set_xlabel("Temps (min)",fontsize=9,color=INK)
        ax.grid(axis="y",color="#e2ecef")
        ax.tick_params(labelsize=8,colors=MUTED)
        for side in ax.spines.values():
            side.set_visible(False)
        self.canvas.draw_idle()
        self.zoom.setText("Traça completa" if self.zoom.isChecked() else "Ampliar pic")
        self.detail.setText("DOC net en temps comú  ·  Discontinuïtats sense interpolar"+
            ("   ·   Sense traça comparable per a "+", ".join(skipped) if skipped else ""))

    def preview(self,*_):
        if not self.choice.currentData():
            self.save.setEnabled(False)
            return
        try:
            choice=self.choice.currentData()
            _,p=candidate(self.data,self.current.sample,choice)
            val=(p.get("doc_areas") or {}).get("total")
            self.hint.setText(f"Previsió   ·   {ORIGIN[p['decision']]}   ·   Àrea {fmt(val)}   ·   "+reason_text(p["reason"]))
            self.save.setEnabled((choice in ("auto","none") or p["decision"]!="pending") and not self.live.get("is_sibling_merge"))
        except ValueError as exc:
            self.save.setEnabled(False)
            self.hint.setText(str(exc))

    def decide(self):
        if self.window.busy() or self.window.processed_data is not self.live:
            return
        name=self.current.sample
        choice=self.choice.currentData()
        reason,ok=QInputDialog.getText(self,"Desar tria DOC",f"{name} · {self.choice.currentText()}\nMotiu de la decisió")
        if not ok:
            return
        if not reason.strip():
            self.hint.setText("Indica el motiu per desar la decisió.")
            return
        if self.window.busy() or self.window.processed_data is not self.live:
            return
        try:
            updated=commit(self.live,self.window.seq_path,name,choice,reason)
        except (ValueError,OSError) as exc:
            QMessageBox.warning(self,"Tria no desada",str(exc))
            return
        self.window.processed_data=updated
        self.window._quant_job=None
        panel=self.wizard.analyze_panel
        panel.samples_grouped=updated["samples_grouped"]
        self.wizard.quantify_panel.reset()
        self.wizard._set_tab_state(3,"pending")
        self.wizard._set_tab_state(4,"pending")
        self.wizard._set_tab_state(2,self.wizard._state_from_data(updated))
        self.reload()
        self.window.set_status(f"{name} · Tria desada. Quantificació pendent.",6000)


    def navigate(self,editor=None):
        if self.window.busy() or not self.current:
            return
        task=self.current
        source=self.window.imported_data
        if task.stage=="verify" and source and not source.get("bp_alignment"):
            if self.reader is not None:
                return
            self.reader=ReadAlignment(self,source,task)
            self.loading=QProgressDialog("Preparant DOC, DAD i UIB…","Descarta la lectura",0,100,self)
            self.loading.setWindowTitle("Verificar · "+str(task.sample or "KHP"))
            self.loading.setWindowModality(Qt.WindowModal)
            self.loading.setAutoClose(False)
            self.loading.setAutoReset(False)
            self.loading.setMinimumWidth(420)
            self.reader.progress.connect(self.read_progress)
            self.reader.finished.connect(self.read_finished)
            self.loading.show()
            self.reader.start()
            return
        self.wizard.leave_review({"analyze":2,"verify":1,"quantify":3}[task.stage])
        from .review_queue import focus_task
        panel=focus_task(self.wizard,task)
        if panel and editor and isinstance(editor,str) and getattr(panel,'_review_sample',None)==task.sample:
            getattr(panel,editor)()


    def read_progress(self,pct,message):
        if self.reader is self.sender() and not self.loading.wasCanceled():
            self.loading.setLabelText(message)
            self.loading.setValue(pct)

    def read_finished(self):
        reader=self.reader
        self.reader=None
        reader.deleteLater()
        discard=self.loading.wasCanceled()
        self.loading.close()
        self.loading.deleteLater()
        if (discard or not self.isVisible() or self.current!=reader.task or
                self.window.imported_data is not reader.source or self.window.processed_data is not self.live):
            self.window.set_status("Lectura descartada.",4000)
            return
        if reader.result is None:
            QMessageBox.warning(self,"No s’ha pogut obrir el continu",reader.error)
            return
        reader.source.update(reader.result)
        self.navigate()
