import unittest
from copy import deepcopy
import numpy as np

from hpsec_shape import annotate, detect
from hpsec_warnings import classify_anomalies, create_anomaly
from hpsec_review import queue


class Shape(unittest.TestCase):
    def setUp(self):
        y = np.r_[np.zeros(30), 20,40,60,80,100,89,93,97,93,89,100,80,60,40,20,np.zeros(30)]
        self.raw = dict(t=np.arange(len(y))/15, y=y)

    def test_top_and_gap(self):
        orig = self.raw["y"].copy()
        d = detect(self.raw,"r1")
        self.assertEqual(d["state"], "top")
        self.assertTrue(d["review"])
        self.assertEqual(d["regime_id"], "r1")
        self.assertEqual(detect(dict(self.raw,y=orig+500))["state"], "top")
        self.assertEqual(detect(self.raw,bounds=(0,1))["state"], "off_peak")
        self.raw["timeout_info"] = dict(timeouts=[dict(affected_start_min=2,affected_end_min=3)])
        self.assertEqual(detect(self.raw)["state"],"interrupted")
        np.testing.assert_array_equal(orig,self.raw["y"])

    def test_short_top(self):
        y = np.r_[np.zeros(30),10,40,70,100,90,94,90,100,70,40,10,np.zeros(30)]
        d = detect(dict(t=np.arange(len(y))/15,y=y))
        self.assertTrue(d["short"])
        self.assertEqual(d["state"],"top")

    def test_flank(self):
        y = np.r_[np.zeros(30),10,20,30,25,40,55,80,100,80,55,40,25,30,20,10,np.zeros(30)]
        d = detect(dict(self.raw,y=y))
        self.assertEqual(d["state"],"flank")
        self.assertTrue(d["review"])
        self.assertFalse(detect(dict(self.raw,y=np.zeros_like(y)))["review"])
        self.assertFalse(detect(dict(self.raw,t=self.raw["t"][::-1]))["review"])

    def test_consensus_and_timeout(self):
        rep = dict(processed=True,sample_type="SAMPLE",provenance=dict(timeline=dict(issues=[])))
        group = {"A":{"1":deepcopy(rep),"2":deepcopy(rep)}}
        source = {"1":dict(direct=self.raw),"2":dict(direct=self.raw)}
        data = dict(samples={"A":dict(replicas=source)})
        annotate(data,group)
        self.assertEqual(group["A"]["1"]["anomalies"][0]["severity"],"blocker")
        source["2"] = dict(direct=dict(self.raw,y=self.raw["y"]+100))
        annotate(data,group)
        self.assertFalse(group["A"]["1"]["toc_shape"]["repeated"])
        source["2"] = dict(direct=dict(self.raw,y=self.raw["y"]*0))
        annotate(data,group)
        self.assertEqual(group["A"]["1"]["anomalies"][0]["severity"],"warning")
        r = group["A"]["1"]
        r["anomalies"].append(create_anomaly("TIMEOUT_IN_PEAK"))
        self.raw["timeout_info"] = dict(timeouts=[dict(t_start_min=2,t_end_min=3)])
        annotate(data,group)
        self.assertEqual([a["code"] for a in r["anomalies"]],["TIMEOUT_IN_PEAK"])

    def test_effective_severity(self):
        a = dict(create_anomaly("IRREGULAR_TOP_DIRECT"),severity="info",false_positive=True)
        self.assertEqual(classify_anomalies([a])["info"],[a])
        a["repaired"] = True
        self.assertEqual(classify_anomalies([a])["repaired"],[a])

    def test_blocker_reason(self):
        from hpsec_workflow import stop_reason
        rep = dict(anomalies=[create_anomaly("IRREGULAR_TOP_DIRECT"),create_anomaly("ROUGH_TOP_DIRECT")])
        reason = stop_reason(dict(samples_grouped={"s":dict(replicas={"1":rep})}))
        self.assertIn("IRREGULAR_TOP_DIRECT",reason)
        self.assertNotIn("ROUGH_TOP_DIRECT",reason)

    def test_queue(self):
        r = dict(areas={"DOC":{"total":10}},inj_volume=100,anomalies=[create_anomaly("ROUGH_TOP_DIRECT")])
        g = dict(selected={"doc":"1"},replicas={"1":r},sample_type="SAMPLE")
        data = dict(method="BP",samples_grouped={"a":g,"b":deepcopy(g),"K":dict(
            sample_type="KHP",khp_control=dict(review=True))},curve_context=dict(status="review",reason="Recta"))
        saved = deepcopy(data)
        self.assertEqual([t.stage for t in queue(data)],["verify","quantify"])
        self.assertEqual(saved,data)
        r["anomalies"].append(create_anomaly("DOC_FLANK"))
        self.assertTrue(queue(data)[-1].advisory)
        r["anomalies"].append(create_anomaly("TIMEOUT_IN_PEAK"))
        self.assertEqual([t.stage for t in queue(data)],["verify","analyze","quantify"])

