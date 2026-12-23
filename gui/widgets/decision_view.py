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


from hpsec_display import ppm as format_ppm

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
        self.manage=button("Rectes de calibració…",lambda: self.wizard.quantify_panel.open_curves(self.data),"quiet")
        top.addWidget(self.manage)
        self.forward=button("Obrir Quantificar",self.continue_review,"primary","next")
        self.forward.setToolTip("Obrir l’etapa de quantificació")
        top.addWidget(self.forward)

        root.addLayout(top)
        split=self.split=QSplitter()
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

        from .calibration_review import CalibrationReview
        self.cal = CalibrationReview(self.continue_review)
        root.addWidget(self.cal,1)
        self.cal.hide()
        self.last_path = None

    def continue_review(self):
        if self.window.busy() or self.window.processed_data is not self.live or self.active_path != self.window.seq_path:
            return
        if self.cal.isHidden():
            self.wizard.leave_review(3)
            return
        i = self.cal.table.currentRow()
        if i >= 0:
            from hpsec_review import Task
            self.current = Task("verify", self.cal.rows[i]["name"], "")
            self.navigate()

    def reload(self):
        self.active_path=self.window.seq_path
        self.live=self.window.processed_data
        self.heading.setText("Decisions")
        self.data=self.wizard.verified_calibration() or snapshot(self.live,self.window.seq_path)
        from gui.models.calibration_review import with_controls, is_calibration
        path = self.window.seq_path
        self.data = with_controls(self.data,path)
        groups = self.data["samples_grouped"]
        cal = is_calibration(self.data)
        self.split.setVisible(not cal)
        self.cal.setVisible(cal)
        self.next_btn.setVisible(not cal)
        self.manage.setVisible(cal)
        self.forward.setText("Revisar patró a Verificar" if cal else "Obrir Quantificar")
        self.forward.setToolTip(self.forward.text())
        if cal:
            from hpsec_results import curve_context
            mode = self.data["method"]
            ctx = curve_context(path,mode)
            self.current = self.last_path = None
            self.heading.setText("Calibració KHP")
            self.info.setText("   ·   ".join([self.data["seq_name"],mode,ctx.get("regime_id") or "Sense règim",
                                             self.cal.load(groups,mode)]))
            self.wizard.stages.sync()
            return
        from hpsec_results import curve_context
        self.review_context=self.data.get("curve_context") or curve_context(path,self.data["method"])
        self.pending,self.other=tasks(self.data)
        self.all=self.pending+self.other
        self.groups=self.data["samples_grouped"]
        self.mode=self.data["method"]
        signal=sum(not t.advisory and t.stage!="quantify" for t in self.pending)
        n=sum(g.get("sample_type")=="SAMPLE" for g in groups.values())
        self.heading.setText("Revisar" if n else "Controls")
        khp=sum(t.stage=="verify" for t in self.pending)
        self.info.setText(f"{self.data.get('seq_name','')}   ·   {n} mostres   ·   Pendents DOC {signal-khp}   ·   "
                          f"KHP {khp}   ·   Suggeriments {sum(t.advisory for t in self.pending)}")
        self.next_btn.setEnabled(any(not t.advisory for t in self.pending))
        if self.last_path != path:
            self.focus_key = None
            self.last_path = path
            self.find.clear()
            self.filter.setCurrentIndex(0 if signal else (1 if n else 2))
        elif not signal and n and self.filter.currentIndex()==0 and not self.find.text():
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
            label="Revisar" if t.stage=="analyze" else STAGES[t.stage]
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
        self.preview_plan=None
        self.save.setEnabled(False)
        self.content.setVisible(bool(self.items))
        self.caption.setText((f"{len(self.items)} entrades" if len(self.items)>1 else "1 entrada") if self.items else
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
        self.preview_plan=None
        self.save.setEnabled(False)
        self.group=group
        q=group.get("quantification") or {}
        ctx=self.review_context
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
            self.summary.setText(("Referència disponible · " if not self.data.get("curve_context") else "")+ctx["id"] if ctx.get("id") else "Sense recta aplicada")
            self.detail.setText("\n\n".join([f"Adquisició   {ctx.get('acquired') or '—'}",
                f"Vigència des de   {ctx.get('valid_from') or '—'}",
                f"Règim   {ctx.get('regime_id') or '—'}",
                f"RF de massa   {fmt(ctx.get('rf'))}     ·     Intercept   {fmt(ctx.get('intercept'))}",
                "La confirmació de la recta es fa a Quantificar."]))
            return
        if not sample:
            ctrl=group.get("khp_control") or {}
            recovery=q.get("recovery_pct") if ctrl.get("peak_area") else None
            result=f"Recuperació   {fmt(recovery)} %" if recovery is not None else "Recuperació pendent"
            from hpsec_results import source_control
            if source_control(ctx):
                result="Origen de la recta. Sense recuperació independent."
            elif ctrl.get("decision")=="rebutjada":
                result="Patró rebutjat a Verificar"
            elif ctrl.get("review",True):
                result="Cal revisar el patró a Verificar"
            elif recovery is None and ctx.get("status") in ("blocked","review"):
                result=ctx.get("reason") or "Sense recta aplicable"
            self.summary.setText(f"Àrea del patró   {fmt(ctrl.get('peak_area'))}     ·     {result}")
            self.reason.setText(reason_text(t.reason) if t.reason else "Patró de control de la seqüència")
            chosen=" + ".join("R"+str(k) for k in ctrl.get("contributors",[]))
            self.detail.setText(f"KHP Direct   ·   {fmt(ctrl.get('nominal_ppm'))} ppm C   ·   "
                                f"{fmt(ctrl.get('volume_uL'),0)} µL   ·   {chosen or 'Sense tria vàlida'}")
            self.grid.setHorizontalHeaderLabels(["Rèplica","Àrea del pic","DOC (min)","DAD 254 (min)"])
            peaks=ctrl.get("peaks") or []
            self.grid.setRowCount(len(peaks))
            for n,p in enumerate(peaks):
                for j,v in enumerate(("R"+str(p["replica"]),fmt(p.get("area")),fmt(p.get("maximum")),fmt((p.get("anchor") or {}).get("dad")))):
                    self.grid.setItem(n,j,cell(v))
            return
        plan=resolve_signal(group,self.mode)
        self.plan=plan
        self.reason.setText(reason_text(t.reason or plan["reason"]))
        area=(plan.get("doc_areas") or {}).get("total")
        ppm=q.get("concentration_ppm_direct") if q.get("valid") else None
        prov=q.get("provisional_ppm")
        unit=(f"DOC final   {format_ppm(ppm)} ppm" if ppm is not None else
              f"DOC provisional   {format_ppm(prov)} ppm" if prov is not None else "Sense ppm finals")
        self.summary.setText(f"{ORIGIN[plan['decision']]}     ·     Àrea seleccionada   {fmt(area)}     ·     {unit}")
        self.saved_summary=self.summary.text()
        self.saved_reason=self.reason.text()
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
            for j,v in enumerate(("R"+k,fmt(diag.get("area_total",raw.get("total"))),format_ppm(diag.get("ppm_direct")),reason_text(info))):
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
                           f"{'Reparació parabòlica' if info.get('method')=='parabola_tangent' else info.get('method') or 'Edició DOC'}  {info.get('reason') or ''}")
        self.history.setText("\n".join(sorted(history,reverse=True)))
        self.history.setVisible(bool(history))
        self.original_hint=self.hint.text()
        self.preview_plan=None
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
        from hpsec_temporal import axis
        plan=self.preview_plan or self.plan
        mean=plan.get("mean_trace") if plan["decision"]=="mean" else None
        first=next((reps[k] for k in plan["contributors"]
                    if mean and axis(reps[k])["line"]==mean["reference_line"]),None)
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
                selected=k in plan["contributors"] and not mean
                muted=bool(plan["contributors"]) and not selected
                ax.plot(x,p["doc"],lw=2 if selected else 1.4,color=color,alpha=.52 if muted else 1,
                        label=("R"+k+(" · triada" if selected else "")) if j==0 else None)
        if mean:
            for j,part in enumerate(mean["segments"]):
                ax.plot(part["t_min"],part["doc"],color=INK,lw=1.8,label="Mitjana integrada" if j==0 else None)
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
        dad=plan.get("dad_replica")
        self.detail.setText(("Previsió sense desar" if self.preview_plan else "DOC net en temps comú")+
            ("   ·   DAD R"+str(dad) if dad else "")+
            (f"   ·   {mean['missing_internal_s']:.0f} s interns sense cobertura" if mean else "")+
            ("   ·   Sense traça comparable per a "+", ".join(skipped) if skipped else ""))

    def preview(self,*_):
        self.preview_plan=None
        self.summary.setText(self.saved_summary)
        self.reason.setText(self.saved_reason)
        self.grid.setHorizontalHeaderLabels(["Rèplica","Àrea DOC","ppm de rèplica","Estat"])
        if not self.choice.currentData():
            self.hint.setText(self.original_hint)
            self.draw()
            self.save.setEnabled(False)
            return
        try:
            choice=self.choice.currentData()
            _,p=candidate(self.data,self.current.sample,choice)
            self.preview_plan=p
            self.draw()
            val=(p.get("doc_areas") or {}).get("total")
            self.summary.setText("Vigent   ·   "+self.saved_summary)
            old=(self.plan.get("doc_areas") or {}).get("total")
            diff=f"   ·   Canvi {(val/old-1)*100:+.1f} %".replace(".",",") if old and val is not None else ""
            self.reason.setText(f"Previsió sense desar   ·   {ORIGIN[p['decision']]}   ·   Àrea {fmt(val)}"+diff+"   ·   "+reason_text(p["reason"]))
            self.grid.setHorizontalHeaderLabels(["Rèplica","Àrea DOC","ppm de rèplica","Estat vigent"])
            self.hint.setText("Desa la tria amb un motiu per aplicar-la. Canviar de mostra descarta la previsió.")
            self.save.setEnabled((choice in ("auto","none") or p["decision"]!="pending") and not self.live.get("is_sibling_merge"))
        except ValueError as exc:
            self.save.setEnabled(False)
            self.draw()
            self.hint.setText(str(exc))

    def decide(self):
        if self.window.busy() or self.window.processed_data is not self.live or self.active_path != self.window.seq_path:
            return
        if not self.current or not self.preview_plan or not self.save.isEnabled():
            return
        name=self.current.sample
        choice=self.choice.currentData()
        reason,ok=QInputDialog.getText(self,"Desar tria DOC",f"{name} · {self.choice.currentText()}\nMotiu de la decisió")
        if not ok:
            return
        if not reason.strip():
            self.hint.setText("Indica el motiu per desar la decisió.")
            return
        if self.window.busy() or self.window.processed_data is not self.live or self.active_path != self.window.seq_path:
            return
        if not self.current or name!=self.current.sample or choice!=self.choice.currentData():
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
        if (self.window.busy() or not self.current or self.window.processed_data is not self.live
                or self.active_path != self.window.seq_path):
            return
        task=self.current
        if isinstance(editor,str) and task.stage=="quantify" and task.sample:
            from hpsec_review import Task
            task=Task("analyze",task.sample,task.reason)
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
