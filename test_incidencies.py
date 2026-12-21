import unittest
from unittest.mock import patch, MagicMock
from copy import deepcopy
import numpy as np
import hpsec_calibrate as hc
import hpsec_results as hr


class Decisions(unittest.TestCase):
    def setUp(self):
        self.ref = dict(regimes=[dict(regime_id="A", start_date="2026-01-01", end_date=None)],
                        calibrations=[dict(id="CAL", valid_from="2026-01-01", regime_id="A",
                                           model="origin",rf_mass_cal=dict(column=800))])
        def save(data):
            self.ref = deepcopy(data)
            return True
        for key, action in [("load_calibration_reference", lambda: deepcopy(self.ref)),
                            ("save_calibration_reference", save),
                            ("get_seq_acquisition_date", lambda path: "2026-11-03")]:
            p = patch.object(hc, key, side_effect=action)
            p.start()
            self.addCleanup(p.stop)

    def test_composition(self):
        from gui.widgets.analyze_panel.composition_dialog import TimeoutCompositionDialog, QMessageBox
        from hpsec_analyze import calcular_fraccions_temps
        t = np.linspace(0, 60, 1201)
        y = 100*np.exp(-(t-22)**2)
        r = dict(processed=True, t_doc=t, y_doc_net=y, inj_volume=400,
                 areas=dict(DOC=calcular_fraccions_temps(t,y), A254=dict(total=77.)))
        g = dict(selected=dict(doc="2",dad="1"), replicas={"1":deepcopy(r),"2":r})
        for key, rep in g["replicas"].items():
            rep["provenance"] = {"timeline":dict(line=int(key), sequence="309_SEQ",
                                                  origin_s=0., shift_s=0., issues=[])}
        dlg = MagicMock(sample_data=g, rep_keys=["1","2"], _composed_t=t, _composed_y=y*1.1)
        dlg.segments = [dict(t_start=0,t_end=21,source="1"),dict(t_start=21,t_end=60,source="2")]
        from gui.widgets.analyze_panel.composition_dialog import composition_available
        self.assertTrue(composition_available(g))
        self.assertFalse(composition_available(dict(replicas={"1":r})))
        self.assertFalse(composition_available(dict(replicas={"1":r,"2":dict(r,inj_volume=100)})))
        with patch.object(QMessageBox,"question",return_value=QMessageBox.Yes):
            TimeoutCompositionDialog._on_apply(dlg)
        self.assertIn("DOC",r["areas"])
        self.assertEqual(r["areas"]["A254"]["total"],77.)
        q = hr.quantify_group(g,hr.curve_context("309_SEQ","COLUMN"),{})
        self.assertEqual(q["decision"],"composed")
        self.assertEqual(q["contributors"],["2"])
        self.assertAlmostEqual(q["concentration_ppm"],r["areas"]["DOC"]["total"]/320)
        np.testing.assert_array_equal(r["y_doc_net_pre_composition"],y)
        g["quantification"] = q
        hr.choose_doc(g,"auto")
        self.assertIsNone(g["quantification"])
        self.assertFalse(r.get("timeout_composition"))
        np.testing.assert_array_equal(r["y_doc_net"],y)
        self.assertEqual(g["selected"],{"doc":"2","dad":"1"})
        self.assertEqual(hr.resolve_signal(g,"COLUMN")["decision"],"mean")
        hr.choose_doc(g,"1")
        self.assertEqual(hr.resolve_signal(g,"COLUMN")["decision"],"single")
        self.assertEqual(g["selected"]["dad"],"1")

    def record(self):
        from hpsec_incidents import register
        return register("309_SEQ","2026-11-03","Resposta DOC baixa","unknown","suspected","hold")

    def test_scope_and_close(self):
        from hpsec_incidents import resolve
        row = self.record()
        self.assertEqual(len(self.ref["regimes"]),1)
        self.assertEqual(hr.curve_context("309_SEQ","COLUMN")["status"],"blocked")
        self.assertEqual(hr.curve_context("310_SEQ","COLUMN")["status"],"applicable")
        resolve(row,"closed","Control repetit sense desviació")
        self.assertEqual(hr.curve_context("309_SEQ","COLUMN")["status"],"applicable")
        self.assertEqual(len(self.ref["regimes"]),1)
        with self.assertRaises(ValueError):
            resolve(row,"confirmed","Reintent","2026-11-03")

    def test_boundary(self):
        from hpsec_incidents import resolve
        row = self.record()
        with self.assertRaises(ValueError):
            resolve(row,"confirmed","Duplicat","2026-01-01")
        self.assertEqual(self.ref["incidents"][0]["status"],"suspected")
        resolve(row,"confirmed","Nous controls","2026-11-02")
        self.assertEqual(self.ref["regimes"][0]["end_date"],"2026-11-01")
        self.assertEqual(self.ref["incidents"][0]["regime_id"],"REG_20261102")
        self.assertEqual(hr.curve_context("309_SEQ","COLUMN")["status"],"blocked")

    def test_observation(self):
        from hpsec_incidents import register, resolve
        row = register("309_SEQ","2026-11-03","Eluent","experimental","observed","note")
        self.assertEqual(hr.curve_context("309_SEQ","COLUMN")["status"],"applicable")
        row = resolve(row,"suspected","Pendent de contrast",impact="hold")
        self.assertEqual(row["origin"],"experimental")
        self.assertEqual(hr.curve_context("309_SEQ","COLUMN")["status"],"blocked")
        with patch.object(hc,"save_calibration_reference",return_value=False):
            with self.assertRaises(OSError):
                resolve(row,"confirmed","Test","2026-11-03")
        self.assertEqual(len(self.ref["regimes"]),1)

if __name__=="__main__":
    unittest.main(verbosity=2)
