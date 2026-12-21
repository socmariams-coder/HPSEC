import unittest
from copy import deepcopy
from unittest.mock import patch
from hpsec_flank import edit,preview,flank_applied,valley_evidence


class Flanks(unittest.TestCase):
    def setUp(self):
        y = list(range(20))
        y[5],y[14] = 9,10
        self.rep = dict(t_doc=list(range(20)),y_doc_net=y,areas={"DOC":{"total":180.}},
                        anomalies=[dict(code="IRREGULAR_TOP_DIRECT")],
                        provenance=dict(timeline=dict(line=1,sequence="A",origin_s=0.,shift_s=0.,issues=[])))
        self.group = dict(sample_type="SAMPLE",replicas={"1":self.rep},quantification={"old":1})

    def test_up_and_down(self):
        for i in [5,14]:
            old=deepcopy(self.rep)
            edit(self.group,"1","COLUMN",(i-1,i+1),"Prova")
            self.assertEqual(self.rep["y_doc_net"][i],i)
            self.assertEqual(self.rep["anomalies"],old["anomalies"])
            self.assertIsNone(self.group["quantification"])
            self.assertTrue(flank_applied(self.rep))
            with self.assertRaises(ValueError):
                preview(self.rep,4,6,"COLUMN")
            edit(self.group,"1","COLUMN")
            self.assertEqual(self.rep["y_doc_net"],old["y_doc_net"])
            self.assertEqual(self.rep["areas"],old["areas"])
            self.assertFalse(flank_applied(self.rep))

    def test_timeout(self):
        self.rep["timeout_info"] = dict(timeouts=[dict(t_start_min=4.5,t_end_min=5.1)])
        with self.assertRaises(ValueError):
            preview(self.rep,4,6,"COLUMN")
        self.rep.pop("timeout_info")
        self.rep["t_doc"][5:] = list(range(12,27))
        with self.assertRaises(ValueError):
            preview(self.rep,4,13,"COLUMN")

    def test_invalid(self):
        for extra in [dict(timeout_composition=True),dict(is_uib_only=True),
                      dict(direct_estimated_from_uib=True),dict(provenance={})]:
            with self.assertRaises(ValueError):
                preview(dict(self.rep,**extra),4,6,"COLUMN")
        with self.assertRaises(ValueError):
            edit(self.group,"1","COLUMN",(4,6),"")
        with self.assertRaises(ValueError):
            edit(dict(self.group,sample_type="KHP"),"1","COLUMN",(4,6),"Prova")

    def test_atomic(self):
        self.group["replicas"]["2"]=deepcopy(self.rep)
        orig=deepcopy(self.group)
        with patch("hpsec_analyze.compare_replicas",side_effect=ValueError("error")):
            with self.assertRaises(ValueError):
                edit(self.group,"1","COLUMN",(4,6),"Prova")
        self.assertEqual(self.group,orig)

    def test_depth(self):
        evidence=valley_evidence(dict(irregular_top_direct_info=dict(
            y_top=[80,100,95,95.1,81],t_top=list(range(5)),valleys=[2],valley_depths=[.05])))
        self.assertAlmostEqual(evidence[0][2],.001)

    def test_no_preselection(self):
        from gui.widgets.analyze_panel.repair_dialog import JaggedPeakRepairDialog
        from types import SimpleNamespace
        self.rep["anomalies"][0]["false_positive"]=True
        self.assertFalse(JaggedPeakRepairDialog._initial_check(
            SimpleNamespace(_sample_editor=True),self.rep,"direct","needs_repair"))
    def test_smooth_pair(self):
        old=deepcopy(self.rep)
        info=edit(self.group,"1","COLUMN",(4,6),"Dues orelles",smooth=True,second=(13,15))
        self.assertEqual(info["method"],"flank_pchip")
        self.assertEqual(info["points"],2)
        self.assertEqual(self.rep["y_doc_net"],list(range(20)))
        self.assertEqual(self.rep["anomalies"],old["anomalies"])
        edit(self.group,"1","COLUMN")
        self.assertEqual(self.rep["y_doc_net"],old["y_doc_net"])

    def test_support(self):
        with self.assertRaises(ValueError):
            preview(self.rep,4,6,"COLUMN",smooth=True,second=(5,8))
        with self.assertRaises(ValueError):
            preview(self.rep,0,6,"COLUMN",smooth=True)
        self.rep["timeout_info"]=dict(timeouts=[dict(t_start_min=3.1,t_end_min=3.8)])
        with self.assertRaises(ValueError):
            preview(self.rep,4,6,"COLUMN",smooth=True)

    def test_shape(self):
        self.rep["y_doc_net"]=[i*i for i in range(20)]
        result,_,_=preview(self.rep,4,8,"COLUMN",smooth=True)
        self.assertTrue(all(result[i]<result[i+1] for i in range(4,8)))
        self.assertNotEqual(result[6],40)
        self.assertEqual(result[4],16)
        self.assertEqual(result[8],64)
