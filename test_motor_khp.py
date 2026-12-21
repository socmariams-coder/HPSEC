"""Contractes de selecció KHP i calibració. Sense escriptura de dades."""
from copy import deepcopy
from unittest import TestCase,main
from unittest.mock import patch
import hpsec_calibrate as hc
import hpsec_results as hr
import hpsec_khp as hk
import hpsec_analyze as ha


class Motor(TestCase):
    def setUp(self):
        self.c = dict(id="old", valid_from="2026-02-01",is_active=True,
                      regime_id="A", model="intercept",
                      rf_mass_cal=dict(column=800,bp=600), intercept=dict(column=10,bp=2),
                      source=dict(acquired="2026-02-01",seq_references=["S"]))
        self.ref = dict(calibrations=[self.c],incidents=[],regimes=[
            dict(regime_id="A",start_date="2026-01-01",end_date="2026-05-13"),
            dict(regime_id="B",start_date="2026-05-14")])
        for name,value in [("load_calibration_reference",self.ref),
                           ("save_calibration_reference",True),
                           ("get_seq_acquisition_date",None)]:
            p = patch.object(hc,name,return_value=value)
            p.start()
            self.addCleanup(p.stop)

    def test_scoped(self):
        self.assertIsNone(hc.get_calibration_for_date("2026-11-03"))
        self.assertIsNone(hc.get_rf_mass_cal(seq_date="2026-11-03"))
        self.assertFalse(hc.quantify_with_global_calibration(3340,400,seq_path="309",seq_date="2026-11-03")["success"])
        self.assertFalse(hc.quantify_with_global_calibration(650,400,seq_date="2026-03-01")["success"])
        r = ha.quantify_sample(dict(processed=True,areas=dict(DOC=dict(total=650)),inj_volume=400),
                               dict(rf=325,seq_path="309"),seq_date="2026-11-03")
        self.assertIsNone(r["concentration_ppm_direct"])

    def test_intercept(self):
        p = dict(area=42,volume_uL=400,conc_ppm=.1)
        q = hc.validate_khp_qc(p,seq_date="2026-03-01",seq_path="X")
        self.assertAlmostEqual(q["recovery_pct"],100)
        self.assertEqual(q["status"],"PASS")
        del self.c["intercept"]["column"]
        self.assertEqual(hr.curve_context("X","column","2026-03-02")["status"],"blocked")
        self.assertEqual(hr.curve_context("X","bp","2026-03-02")["status"],"applicable")

    def test_later_even_if_backdated(self):
        self.c["valid_from"]="2026-01-01"
        ctx=hr.curve_context("X","column","2026-01-15")
        self.assertEqual(ctx["status"],"review")
        auth=hr.approval_for(ctx,"Control")
        q=hc.quantify_with_global_calibration(650,400,seq_path="X",seq_date="2026-01-15",approval=auth)
        self.assertEqual(q["concentration_ppm"],2)
        self.ref["incidents"].append(dict(id="i",sequence="S",history=[],impact="hold",status="observed",observation="QC"))
        self.assertEqual(hr.curve_context("X","column","2026-01-15",auth)["status"],"blocked")
        self.ref["incidents"][0]["status"]="closed"
        self.assertEqual(hr.curve_context("X","column","2026-01-15",auth)["status"],"review")

    def test_register(self):
        s=dict(acquired="2026-03-01",seq_references=["M"],mode="COLUMN")
        self.assertIsNone(hc.add_calibration(dict(column=820),{},'2026-03-01'))
        self.assertTrue(hc.add_calibration(dict(column=820,bp=600),s,'2026-03-01',intercept_values=dict(column=5,bp=2)))
        self.assertEqual(hr.curve_context('X','column','2026-03-20')['rf'],820)
        self.assertEqual(hr.curve_context('X','bp','2026-03-20')['id'],'old')
        self.assertEqual(hr.curve_context('X','column','2026-02-20')['rf'],800)
        s=dict(s,acquired="2026-07-07")
        self.assertTrue(hc.add_calibration(dict(column=7900),s,"2026-07-07"))
        self.assertEqual(hr.curve_context('X','column','2026-10-01')['rf'],7900)
        self.assertEqual(hr.curve_context('X','bp','2026-10-01')['status'],'blocked')

    def test_intervals(self):
        t=[0,1,2,3,4,5,6,7,8,90,91,92,93]
        self.assertEqual(hk.peak_gaps(t,0,8),[])
        self.assertEqual(hk.peak_gaps(t,8,10),[[8,90]])
        self.assertEqual(hk.peak_gaps(t,0,6,dict(timeouts=[dict(t_start_min=1,t_end_min=3)])),[[1,3]])
        with self.assertRaises(ValueError):
            hk.peak_gaps([1,1,2],0,2)

    def test_control(self):
        entry=dict(selection=dict(selected_replicas=[2]),valid_for_calibration=True,
                   direct_peaks=[dict(name="KHP2",replica="1",area=None),
                                 dict(name="KHP2",replica="2",area=650)],
                   cal_id="local",area=650,conc_ppm=2,volume_uL=400,is_active=True,decision="pendent")
        g=dict(sample_type="KHP",khp_control=hk.controls([entry])["KHP2"])
        ctx=hr.curve_context('X','column','2026-03-20')
        q=hr.quantify_group(g,ctx,{})
        self.assertEqual(q["decision"],"pending")
        self.assertNotIn("recovery_pct",q)
        entry["decision"]="acceptada"
        g["khp_control"]=hk.controls([entry])["KHP2"]
        q=hr.quantify_group(g,ctx,{})
        self.assertEqual(q["recovery_pct"],100)
        self.assertEqual(q["contributors"],["2"])
        self.assertIsNone(q["concentration_ppm_direct"])
        entry["selection"]["selected_replicas"]=[1]
        self.assertIsNone(hk.controls([entry])["KHP2"]["peak_area"])

    def test_combined(self):
        source=dict(mode="BP",seq_references=["S","T"],acquired="2026-07-07",
                    source_dates={"S":"2026-02-01","T":"2026-07-07"})
        self.assertIsNone(hc.add_calibration(dict(bp=710),source,"2026-08-01"))
        source["source_dates"]["S"]="2026-07-01"
        self.assertTrue(hc.add_calibration(dict(bp=710),source,"2026-08-01"))
        self.assertEqual(hr.curve_context("X","bp","2026-08-02")["rf"],710)
        self.ref["regimes"][1]["start_date"]="2026-07-06"
        self.assertEqual(hr.curve_context("X","bp","2026-08-02")["status"],"blocked")

    def test_decision_atomic(self):
        entry = dict(cal_id="K",decision="pendent")
        with patch.object(hc,"load_khp_history",return_value=[entry]), \
             patch.object(hc,"load_local_calibrations",return_value=[deepcopy(entry)]), \
             patch.object(hc,"save_local_calibrations",return_value=True) as local, \
             patch.object(hc,"save_khp_history",return_value=False):
            self.assertFalse(hc.set_khp_decision("X","K","acceptada"))
            self.assertEqual(local.call_count,2)
            self.assertEqual(local.call_args.args[1][0]["decision"],"pendent")
            self.assertEqual(entry["decision"],"pendent")

    def test_retired(self):
        self.c.update(valid_to="2026-03-01",is_active=False)
        self.assertEqual(hr.curve_context("X","column","2026-03-02")["status"],"blocked")
        self.assertIsNone(hc.get_calibration_for_date("2026-03-02",mode="column"))
        self.assertEqual(hr.curve_context("X","column","2026-03-01")["status"],"applicable")


if __name__=="__main__":
    main()
