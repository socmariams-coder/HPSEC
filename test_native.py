import unittest
import numpy as np
from hpsec_analyze import repair_irregular_top_in_replica as repair, undo_repair_in_replica as undo
from hpsec_temporal import single_trace, mean_trace, integrate_mean
from gui.widgets.analyze_panel.repair_dialog import _get_signal_arrays

def fixture(shift=-97.019):
    t = np.r_[np.arange(0.,1740.,4.),np.arange(1812.,3300.,4.)]
    y = 5+230*np.exp(-.5*((t-1252)/53)**2)
    y[abs(t-1252)<18] -= 29
    return dict(t_doc=t/60,y_doc_clock=y.copy(),y_doc_net=np.interp(t,t+shift,y,left=0,right=0),
                mode="COLUMN",is_bp=False,areas={"DOC":{"total":111.}},anomalies=[],
                provenance={"timeline":dict(line=1,sequence="X",origin_s=0.,shift_s=shift,issues=[])})

class Native(unittest.TestCase):
    def test_native_editor(self):
        r=fixture()
        _,y=_get_signal_arrays(r,"direct","needs_repair")
        np.testing.assert_array_equal(y,r["y_doc_clock"])

    def test_coverage(self):
        r=fixture()
        old=r["y_doc_net"].copy()
        initial=single_trace(r)
        self.assertTrue(repair(r)["repaired"])
        final=single_trace(r)
        self.assertEqual([x["t_min"] for x in initial["segments"]],[x["t_min"] for x in final["segments"]])
        self.assertAlmostEqual(r["areas"]["DOC"]["total"],integrate_mean(final)["total"])
        self.assertTrue(undo(r)["undone"])
        np.testing.assert_array_equal(r["y_doc_net"],old)
        self.assertEqual(initial,single_trace(r))

    def test_missing_native(self):
        r=fixture()
        del r["y_doc_clock"]
        self.assertFalse(repair(r)["repaired"])
        self.assertNotIn("y_doc_net_original",r)
    def test_native_mark_does_not_change_coverage(self):
        r=fixture()
        r["provenance"]["timeline"]["native_doc"]=True
        r["y_doc_net"]=r["y_doc_clock"].copy()
        initial=single_trace(r)
        self.assertEqual(initial,single_trace(dict(r,irregular_top_direct_repaired=True)))
        self.assertEqual(initial,single_trace(dict(r,y_doc_net_original=r["y_doc_net"])))

    def test_one_shift_and_average(self):
        from hpsec_native import doc_axis
        r=fixture()
        r["provenance"]["timeline"]["native_doc"]=True
        r["y_doc_net"]=r["y_doc_clock"].copy()
        r2=fixture()
        r2["provenance"]["timeline"].update(line=2,origin_s=2.)
        before=mean_trace([r,r2])
        self.assertTrue(repair(r)["repaired"])
        np.testing.assert_allclose(doc_axis(r),r["t_doc"]-97.019/60)
        after=mean_trace([r,r2])
        self.assertEqual([x["t_min"] for x in before["segments"]],[x["t_min"] for x in after["segments"]])
        self.assertGreater(integrate_mean(after)["total"],integrate_mean(before)["total"])
        self.assertFalse(repair(r)["repaired"])
        undo(r)
        self.assertEqual(before,mean_trace([r,r2]))

    def test_no_bridge(self):
        r=fixture()
        r["timeout_info"]={"timeouts":[{"t_start_min":20.4,"t_end_min":21.4}]}
        self.assertFalse(repair(r)["repaired"])
        r.pop("timeout_info")
        self.assertFalse(repair(r,anchor_right_t=32.)["repaired"])
        self.assertNotIn("y_doc_net_original",r)

    def test_reopened_group_without_recommendation(self):
        from types import SimpleNamespace
        from gui.widgets.analyze_panel.repair_dialog import JaggedPeakRepairDialog
        group = dict(replicas={"1":fixture()}, recommendation=None,
                     quantification={"valid": True})
        dialog = SimpleNamespace(sample_data=group, _sample_editor=True, is_bp=False)
        JaggedPeakRepairDialog._update_sample_validity(dialog)
        self.assertTrue(group["sample_valid"])
        self.assertIsNone(group["quantification"])

    def test_direct_is_independent_from_uib(self):
        r=fixture()
        r["y_doc_uib_net"]=r["y_doc_net"].copy()
        uib=r["y_doc_uib_net"].copy()
        self.assertTrue(repair(r)["repaired"])
        np.testing.assert_array_equal(r["y_doc_uib_net"],uib)
        self.assertTrue(undo(r)["undone"])
        np.testing.assert_array_equal(r["y_doc_uib_net"],uib)

    def test_legacy_without_clock_is_not_a_source(self):
        r=fixture()
        r.pop("provenance")
        self.assertFalse(repair(r)["repaired"])
        self.assertNotIn("repair_backup",r)

    def test_bp_gap_area(self):
        from hpsec_native import areas
        r=fixture(0.)
        t=np.r_[np.arange(0.,240.,4.),np.arange(320.,600.,4.)]/60
        r.update(t_doc=t,y_doc_net=np.ones_like(t),y_doc_clock=None)
        self.assertAlmostEqual(areas(r,t,r["y_doc_net"],"BP")["total"],
                               integrate_mean(single_trace(r),"BP")["total"])

    def test_bad_origin_or_mismatch(self):
        r=fixture()
        r["provenance"]["timeline"]["native_doc"]=True
        self.assertFalse(repair(r)["repaired"])
        r["y_doc_net"]=r["y_doc_clock"].copy()
        r["provenance"]["timeline"]["origin_s"]=None
        self.assertFalse(repair(r)["repaired"])

    def test_shifted_flank(self):
        from hpsec_flank import edit
        r=fixture()
        group={"sample_type":"SAMPLE","replicas":{"1":r}}
        before=single_trace(r)
        edit(group,"1","COLUMN",(19.8,20.2),"test")
        after=single_trace(r)
        self.assertEqual([x["t_min"] for x in before["segments"]],[x["t_min"] for x in after["segments"]])
        np.testing.assert_array_equal(np.asarray(r["y_doc_net"])[:200],r["y_doc_clock"][:200])
        edit(group,"1","COLUMN")
        self.assertEqual(before,single_trace(r))
