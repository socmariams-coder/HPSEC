"""Proves de fallada i de coherència. Tot el que s'escriu és temporal."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PySide6.QtWidgets import QApplication
import hpsec_workflow as wf
from gui.widgets.dashboard_panel import BatchWorker, Phase, run_import
from gui.widgets.quantify_panel.panel import QuantifyPanel
from gui.widgets.quantify_panel.worker import QuantifyWorker


def comprovar(check):
    from hpsec_calibrate import calibrate_from_import
    app = QApplication.instance() or QApplication([])
    print("[fase 1] protecció, lot, edicions i persistència")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "991_SEQ"
        data = path / "CHECK" / "data"
        data.mkdir(parents=True)
        seq = str(path)
        old = data / "calibration_result.json"
        previous = b'{"calibrations":[{"rf": 123}]}'
        old.write_bytes(previous)
        cal = calibrate_from_import(dict(seq_path=seq, success=True, samples={}))
        check("sense KHP no reutilitza la verificació anterior",
              not cal["success"] and old.read_bytes() == previous)
        from hpsec_calibrate import set_khp_decision
        with patch("hpsec_calibrate.load_khp_history", return_value=[{"cal_id": "test"}]), \
                patch("hpsec_calibrate.save_khp_history", return_value=False):
            check("decisió KHP no confirmada si falla el registre",
                  not set_khp_decision(seq, "test", "acceptada"))
        incoming = dict(seq_path=seq, success=True, data_mode="UIB")
        with patch("hpsec_import.import_sequence", return_value=incoming), \
                patch("hpsec_import.save_import_manifest") as manifest, \
                patch("hpsec_reports.generate_import_plots"), \
                patch("openpyxl.load_workbook") as book:
            ok, _, _ = run_import(seq, 500)
            check("UIB només al manifest", ok and not book.called and manifest.called
                  and incoming["uib_sensitivity_source"] == "manual_batch")
        targets = [SimpleNamespace(seq_name=str(i), seq_path=seq) for i in range(2)]
        batch = BatchWorker(targets, [Phase.IMPORT, Phase.CALIBRATE])
        with patch("gui.widgets.dashboard_panel.run_import", side_effect=[
                (False, "error", None), (True, "ok", {"success": True})]), \
                patch("gui.widgets.dashboard_panel.run_calibrate",
                      return_value=(True, "ok", {"success": True})) as verify:
            batch.run()
            check("una fallada aïllada, sense avançar la SEQ fallida",
                  [r.state for r in batch.outcomes] == ["failed", "done"]
                  and verify.call_count == 1)
            batch.stop()
            batch.run()
            check("aturada entre etapes", all(r.state == "cancelled" for r in batch.outcomes)
                  and verify.call_count == 1)
        with patch("hpsec_analyze.analyze_sequence", return_value={}) as analyze:
            wf.analyze_stage({"success": True}, {"success": True})
            check("analitzar no quantifica", analyze.call_args.kwargs["do_quantify"] is False)
        result = dict(seq_path=seq, quantification_pending=True, samples_grouped={"A": {}})
        win = SimpleNamespace(seq_path=seq, processed_data=result, process_panel=Mock())
        worker = QuantifyWorker(result, seq_path=seq)
        win._quant_job = worker
        draft = worker._analysis_result
        draft["quantification_pending"] = False
        draft["samples_grouped"]["A"]["quantification"] = {"concentration_ppm_direct": 2}
        check("el càlcul no altera el resultat original", not result["samples_grouped"]["A"])
        file = data / "analysis_result.json"
        previous = json.dumps(dict(result, user_notes=["nova nota"])).encode("utf8")
        file.write_bytes(previous)
        win.seq_path = str(path.parent / "992_SEQ")
        check("resultat d'una altra SEQ ignorat", wf.commit_job(win, worker, draft) is None)
        win.seq_path = seq
        win._quant_job = object()
        check("edició superada ignorada", wf.commit_job(win, worker, draft) is None
              and file.read_bytes() == previous)
        panel = QuantifyPanel(win)
        panel._analysis_result = result
        panel._worker = worker
        panel._render_results = Mock()
        completed = []
        panel.quantification_completed.connect(completed.append)
        worker.completed.connect(panel._on_quantify_completed)
        win._quant_job = worker
        with patch("hpsec_samples_db.register_samples_from_analysis") as register:
            with patch("hpsec_utils._atomic_write_json", side_effect=PermissionError("prova")):
                worker.completed.emit(draft)
            check("permís denegat sense èxit, índex ni PDF", not completed and not register.called
                  and not panel._pdf_btn.isEnabled() and result["quantification_pending"]
                  and file.read_bytes() == previous and not win.process_panel._process_all)
            win._quant_job = worker
            worker.completed.emit(draft)
            check("reintent únic amb disc i memòria coherents",
                  len(completed) == register.call_count == 1
                  and not result["quantification_pending"]
                  and json.loads(file.read_text(encoding="utf8")) == dict(result, user_notes=["nova nota"]))
        panel.close()
        from gui.models.sequence_state import SequenceState
        group = result["samples_grouped"]["A"]
        pending = dict(result, quantification_pending=True)
        check("cap ppm obsoleta al lliurament pendent",
              wf.export_groups(pending)["A"]["quantification"] is None
              and group["quantification"]["concentration_ppm_direct"] == 2)
        (path / "CHECK" / "aux.pdf").write_bytes(b"aux")
        state = SimpleNamespace(seq_path=seq, _check_data_path=str(data),
                                quantify_status=SimpleNamespace(completed=True),
                                review_status=SimpleNamespace(data={"success": True}))
        check("un PDF auxiliar no completa Exportar", not SequenceState._check_export(state).completed)
        delivery = path / "RESULTATS"
        delivery.mkdir(exist_ok=True)
        for f in ("datapackage.json", "results_SEC.csv"):
            (delivery / f).write_bytes(b"{}")
        check("el paquet de dades sol no acredita l’informe", not SequenceState._check_export(state).completed)
        from hpsec_sequence_report import write_report
        (data/"import_manifest.json").write_text(json.dumps(dict(sequence=dict(name=path.name,method="COLUMN"),samples=[])))
        file.write_text(json.dumps(dict(samples_grouped={"A":dict(sample_type="SAMPLE",replicas={})},quantification_pending=False,user_notes=json.loads(file.read_text(encoding="utf8"))["user_notes"])))
        write_report(path,5,final=True)
        check("lliurament vigent reconegut", SequenceState._check_export(state).completed)
        state.review_status.data["success"] = False
        check("lliurament fallit no consta com a acabat", not SequenceState._check_export(state).completed)
        with patch("gui.widgets.dashboard_panel.run_import", return_value=(True, "ok", incoming)), \
                patch("gui.widgets.dashboard_panel.run_calibrate", return_value=(True, "ok", {"success": True})) as verify, \
                patch("gui.widgets.dashboard_panel.run_analyze", return_value=(True, "ok", result)) as analyze:
            batch = BatchWorker(targets[:1], [Phase.IMPORT, Phase.CALIBRATE, Phase.ANALYZE])
            batch.run()
            check("mateixa importació a totes les etapes", verify.call_args.args[1] is incoming
                  and analyze.call_args.args[2] is incoming)
        history = path / "CHECK" / "history"
        check("notes recuperables després de refer", any(
            json.loads(f.read_text(encoding="utf8")).get("user_notes") == ["nova nota"]
            for f in history.glob("*/analysis_result.json")))
        file.write_bytes(previous)
        snapshot = wf.preserve_results(seq)
        file.write_bytes(b'{"user_notes":["edicio posterior"]}')
        try:
            wf.retire_after(snapshot, 0)
        except OSError:
            pass
        check("no retirar una edició posterior", file.exists() and b"edicio posterior" in file.read_bytes())
        with patch("hpsec_warnings.max_severity_of_issues", return_value="blocker"):
            outcome = wf.run_steps("991", [("Importar", lambda: (True, "ok", incoming))],
                                   lambda: False, lambda *_: None)
            check("bloqueig pendent de revisió", outcome.state == "review")


if __name__ == "__main__":
    def verify(label, cond):
        assert cond, label
        print("OK", label)
    comprovar(verify)
