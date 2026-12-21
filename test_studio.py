"""Contractes de navegació, abast de lot i persistència de decisions."""
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from copy import deepcopy
from gui.models.sequence_state import SequenceState
from gui.models.worklist import describe, visible, batch_reason, BATCH
from gui.models.decisions import commit, snapshot
from hpsec_version import ANALYSIS_ENGINE_VERSION


class Studio(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.seq=SequenceState(tmp.name)
        self.seq.seq_name="XYZ_SEQ_BP"
        self.seq.seq_date="18/06/26"
        self.seq.method="BP"
        self.ref=dict(regimes=[dict(regime_id="B",start_date="2026-05-01")])

    def test_five_stages(self):
        from gui.widgets.stage_bar import STAGES, SLOTS
        self.assertEqual([x[0] for x in STAGES],["Importar","Verificar","Revisar","Quantificar","Exportar"])
        self.assertEqual(SLOTS,(0,1,2,3,4))

    def test_scope_and_stages(self):
        s=self.seq
        r=describe(s,self.ref)
        self.assertEqual(r.steps,BATCH)
        self.assertEqual(visible([r],"xyz","BP","Preparada","B"),[r])
        self.assertEqual(visible([r],"xyz","COLUMN"),[])
        s.import_status.completed=True
        s.n_inj_master=6
        s.n_inj_imported=5
        s.import_status.data=dict(stats=dict(total_injections=5,total_replicas_imported=5),
                                  parada_files={"uib":["stop"]})
        self.assertFalse(s.import_incomplete)
        self.assertEqual(describe(s,self.ref).steps,BATCH[1:])
        s.n_inj_imported=4
        self.assertTrue(batch_reason(describe(s,self.ref)))
        s.n_inj_imported=5
        s.siblings=["B"]
        self.assertFalse(describe(s,self.ref).steps)

    def test_stale(self):
        s=self.seq
        s.import_status.completed=True
        s.calibrate_status.completed=True
        s.khp_source="LOCAL"
        s.analyze_status.completed=True
        s.analyze_stale=True
        s.quantify_status.completed=True
        r=describe(s,self.ref)
        self.assertEqual(r.state,"Actualitzar")
        self.assertTrue(batch_reason(r))

    def test_failure_over_pending(self):
        self.seq.import_status.errors=["No llegible"]
        r=describe(self.seq,self.ref)
        self.assertEqual(r.state,"Bloquejada")
        self.assertIn("No llegible",r.reason)

    def test_incident(self):
        self.ref["incidents"]=[dict(sequence=self.seq.seq_name,status="observed",impact="hold")]
        self.assertEqual(describe(self.seq,self.ref).state,"Bloquejada")

    def state(self):
        g=dict(replicas={"1":dict(areas={"DOC":{"total":10}},inj_volume=100,anomalies=[])},
               sample_type="SAMPLE",selected=dict(doc="1",dad="1"),
               quantification=dict(concentration_ppm_direct=20))
        return dict(samples_grouped={"a":g,"b":deepcopy(g)},seq_path=self.seq.seq_path,
                    method="BP",analysis_engine_version=ANALYSIS_ENGINE_VERSION)

    def test_atomic(self):
        data=self.state()
        saved=deepcopy(data)
        with patch("gui.models.decisions.persist_analysis",side_effect=OSError):
            with self.assertRaises(OSError):
                commit(data,data["seq_path"],"a","1","Control")
        self.assertEqual(saved,data)
        with patch("gui.models.decisions.persist_analysis") as store:
            result=commit(data,data["seq_path"],"a","1","Control")
            store.assert_called_once_with(result)
        self.assertTrue(result["quantification_pending"])
        self.assertTrue(all(g["quantification"] is None for g in result["samples_grouped"].values()))
        self.assertEqual(result["samples_grouped"]["a"]["selected"]["doc_history"][0]["reason"],"Control")
        self.assertEqual(data,saved)

    def test_scope_and_version(self):
        data=self.state()
        with self.assertRaises(ValueError):
            commit(data,str(Path(data["seq_path"])/"other"),"a","1","Control")
        with self.assertRaises(ValueError):
            commit(data,data["seq_path"],"a","1"," ")
        data["analysis_engine_version"]-=1
        with self.assertRaises(ValueError):
            snapshot(data,data["seq_path"])

    def test_stale_concentration_hidden(self):
        data=self.state()
        with patch("gui.models.decisions.stale",return_value=True):
            view=snapshot(data,data["seq_path"])
        self.assertIsNone(view["samples_grouped"]["a"]["quantification"])
        self.assertIsNotNone(data["samples_grouped"]["a"]["quantification"])

