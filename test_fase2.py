"""Regressions de règim, selecció DOC i publicació. Registre en memòria."""
import unittest
from unittest.mock import patch
from copy import deepcopy

import hpsec_calibrate as hc
import hpsec_results as hr


class TestFase2(unittest.TestCase):
    def setUp(self):
        self.cal = dict(id="A", regime_id="old", valid_from="2026-06-26",
                        rf_mass_cal=dict(column=1000, bp=600), intercept=dict(column=10, bp=0))
        self.ref = dict(calibrations=[self.cal], regimes=[
            dict(regime_id="old", start_date="2026-01-01", end_date="2026-05-13"),
            dict(regime_id="new", start_date="2026-05-14", end_date=None)])
        for name, result in [("load_calibration_reference", self.ref),
                             ("save_calibration_reference", True),
                             ("get_seq_acquisition_date", "2026-02-01")]:
            p = patch.object(hc, name, return_value=result)
            p.start()
            self.addCleanup(p.stop)
        self.ctx = hr.curve_context("A", "COLUMN")
        self.auth = hr.approval_for(self.ctx, "Control independent")
        self.ready = hr.curve_context("A", "COLUMN", approval=self.auth)
        rep = dict(processed=True, inj_volume=100, areas=dict(DOC=dict(total=210., HS=105.)))
        self.g = dict(selected=dict(doc="2", dad="1"), replicas={"1": deepcopy(rep), "2": rep})
        self.g["replicas"]["1"]["areas"]["DOC"]["total"] = 200.

    def test_scope(self):
        self.assertEqual(self.ctx["status"], "review")
        self.assertEqual(self.ready["status"], "retrospective")
        for seq, method in [("B", "COLUMN"), ("A", "BP")]:
            self.assertEqual(hr.curve_context(seq, method, approval=self.auth)["status"], "review")
        self.cal["intercept"]["column"] += 1
        self.assertEqual(hr.curve_context("A", "COLUMN", approval=self.auth)["status"], "review")
        with self.assertRaises(ValueError):
            hr.approval_for(self.ctx, "  ")

    def test_boundary(self):
        hc.get_seq_acquisition_date.return_value = "2026-05-14"
        ctx = hr.curve_context("A", "COLUMN", "2026-01-15", self.auth)
        self.assertEqual(ctx["status"], "blocked")
        with self.assertRaises(ValueError):
            hr.approval_for(ctx, "insistir")
        self.assertIsNone(hr.quantify_group(self.g, ctx, {})["concentration_ppm"])
        hc.get_seq_acquisition_date.return_value = "2026-05-13"
        self.assertEqual(hr.curve_context("A", "COLUMN")["status"], "review")

    def test_split(self):
        rid = hc.start_new_regime("2026-02-01", "Detector")
        self.assertEqual(hc.get_regime_for_date("2026-02-01")["regime_id"], rid)
        self.assertEqual(hc.get_regime_for_date("2026-01-31")["regime_id"], "old")
        self.assertEqual(hc.get_regime_for_date("2026-02-01")["end_date"], "2026-05-13")
        with self.assertRaises(ValueError):
            hc.start_new_regime("2026-02-01", "Detector")
        with self.assertRaises(ValueError):
            hc.start_new_regime("2026-03-01", " ")

    def test_reopen_and_export(self):
        self.g["selected"]["doc_manual"] = True
        self.g["quantification"] = hr.quantify_group(self.g, self.ready, {})
        data = dict(samples_grouped=dict(x=self.g), curve_context=self.ready, method="COLUMN")
        self.assertFalse(hr.stale(data, "A"))
        hc.start_new_regime("2026-01-10", "Canvi")
        self.assertIsNone(hr.checked_groups(data["samples_grouped"], "A", "COLUMN")["x"]["quantification"])
        self.assertTrue(hr.invalidate_stale(data, "A"))
        self.assertIsNone(self.g["quantification"])

    def test_inheritance(self):
        self.cal.update(regime_id="new", source=dict(per_mode=dict(bp=dict(regime_id="old"))))
        self.assertEqual(hr.curve_context("A", "BP")["rf"], 600)
        self.assertEqual(hr.curve_context("A", "COLUMN")["status"], "blocked")
        self.cal["source"]["per_mode"]["bp"]["acquired"] = "2026-06-01"
        self.assertEqual(hr.curve_context("A", "BP")["status"], "blocked")

    def test_ambiguity(self):
        self.cal["valid_from"] = "2026-01-01"
        self.assertEqual(hr.curve_context("A", "COLUMN")["status"], "applicable")
        self.ref["calibrations"].append(dict(self.cal, id="B"))
        self.assertEqual(hr.curve_context("A", "COLUMN")["status"], "blocked")
        hc.get_seq_acquisition_date.return_value = None
        self.assertEqual(hr.curve_context("A", "COLUMN")["status"], "blocked")

    def test_replicas(self):
        import numpy as np
        with patch.object(hr, "_agree", return_value=True):
            # Fins i tot una concordança forçada requereix la traça i el rellotge.
            self.assertEqual(hr.quantify_group(self.g, self.ready, {})["decision"], "pending")
            for key, r in self.g["replicas"].items():
                r["provenance"] = dict(timeline=dict(line=int(key), sequence="A",
                                                     shift_s=0., origin_s=0.))
                r["t_doc"] = np.arange(21, dtype=float)
                r["y_doc_net"] = np.full(21, r["areas"]["DOC"]["total"]/20)
            q = hr.quantify_group(self.g, self.ctx, {})
            self.assertIsNone(q["concentration_ppm_direct"])
            self.assertAlmostEqual(q["provisional_ppm"], 1.95)
            q = hr.quantify_group(self.g, self.ready, {})
            self.assertEqual(q["decision"], "mean")
            self.assertEqual(q["doc_areas"]["total"], 205.)
            self.assertAlmostEqual(q["concentration_ppm"], 1.95)
        with patch.object(hr, "_agree", return_value=False):
            self.assertEqual(hr.quantify_group(self.g, self.ready, {})["decision"], "pending")
        self.g["selected"]["doc_manual"] = True
        q = hr.quantify_group(self.g, self.ready, {100: [dict(rf=70)]})
        self.assertEqual(q["dad_replica"], "1")
        self.assertEqual(q["per_replica"]["2"]["local_ppm"], 3)
        self.assertEqual(q["concentration_ppm"], 2)

    def test_doc_without_curve(self):
        self.g["selected"]["doc_manual"] = True
        with patch("hpsec_analyze.quantify_sample", side_effect=AssertionError):
            plan = hr.resolve_signal(self.g, "COLUMN")
        self.assertEqual(plan["decision"], "single")
        self.assertEqual(plan["doc_areas"]["total"],210.)
        self.assertNotIn("concentration_ppm",plan)
        self.assertEqual(plan["dad_replica"],"1")

    def test_repair_and_auto(self):
        from types import SimpleNamespace
        from gui.widgets.analyze_panel.panel import AnalyzePanel
        editor = SimpleNamespace(samples_grouped={"A": self.g}, _populate_table=lambda: None,
                                 _review_sample=None, _save_current_analysis=lambda: None)
        AnalyzePanel._on_replica_changed(editor, "A", "doc", "1")
        self.assertTrue(self.g["selected"]["doc_manual"])
        AnalyzePanel._on_replica_changed(editor, "A", "doc", "auto")
        self.assertEqual(self.g["selected"], dict(doc="2", dad="1"))
        self.g["quantification"] = {"concentration_ppm": 10}
        AnalyzePanel._update_quantification(editor, "A")
        self.assertIsNone(self.g["quantification"])

    def test_control_and_blocker(self):
        self.g["sample_type"] = "KHP"
        q = hr.quantify_group(self.g, self.ready, {})
        self.assertEqual(q["decision"], "control")
        self.assertIsNone(q["concentration_ppm"])
        self.g["sample_type"] = "SAMPLE"
        self.g["selected"]["doc_manual"] = True
        self.g["replicas"]["2"]["anomalies"] = [dict(code="IRREGULAR_TOP_DIRECT", severity="blocker")]
        q = hr.quantify_group(self.g, self.ready, {})
        self.assertIsNone(q["concentration_ppm"])
        self.assertIn("IRREGULAR_TOP_DIRECT", q["reason"])

    def test_no_fallback(self):
        for key in ["none", "comp", "missing"]:
            self.g["selected"]["doc"] = key
            self.assertIsNone(hr.quantify_group(self.g, self.ready, {})["concentration_ppm"])
        self.g["replicas"]["2"]["timeout_composition"] = True
        self.g["selected"]["doc"] = "comp"
        self.assertEqual(hr.quantify_group(self.g, self.ready, {})["decision"], "composed")
        self.g["replicas"]["2"]["is_outlier"] = True
        self.assertEqual(hr.quantify_group(self.g, self.ready, {})["decision"], "pending")
        self.assertEqual(hr.quantify_group(self.g, self.ready, {}, True)["decision"], "excluded")


if __name__ == "__main__":
    unittest.main(verbosity=2)
