import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import numpy as np
import hpsec_khp_history as h


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.ref = dict(regimes=[dict(regime_id="A", start_date="2026-01-01")])
        self.entry = dict(seq_name="now", seq_date="2026-04-04", decision="auto",
                          valid_for_calibration=True, is_active=True)
        self.old = dict(seq="old", date="2026-02-01", volume=400, ppm=1,
                        mode="COLUMN", source="csv", ratio=10, area=420)
        self.cur = dict(self.old, seq="now", date="2026-04-04", ratio=12)

    def compare(self, *rows, qc=None):
        return h.comparison(self.entry, qc or {}, self.cur, rows, self.ref)

    def test_strict_filters(self):
        for changed in [dict(volume=100),dict(seq="NOW"),dict(date="2026-04-04"),
                        dict(date="2026-04-05"),dict(source="uib"),dict(mode="BP"),
                        dict(date="2025-12-31")]:
            self.assertFalse(self.compare(dict(self.old,**changed))["rows"])

    def test_regimes(self):
        self.ref["regimes"][0]["end_date"]="2026-02-01"
        self.ref["regimes"].append(dict(regime_id="B",start_date="2026-02-02"))
        self.assertFalse(self.compare(self.old)["rows"])
        self.ref["regimes"][0]["end_date"]=None
        self.assertIsNone(self.compare(self.old)["regime"])

    def test_other_levels(self):
        r=self.compare(self.old,dict(self.old,ppm=2,ratio=99))
        self.assertEqual(len(r["other"]),1)
        self.assertEqual(r["stats"]["ratio"],(10,10,10,1))

    def test_duplicate(self):
        self.assertFalse(self.compare(self.old,self.old)["rows"])

    def test_per_metric(self):
        r=self.compare(self.old,dict(self.old,seq="B",ratio=14,width=70))
        self.assertEqual(r["stats"]["ratio"],(12,10,14,2))
        self.assertEqual(r["stats"]["width"],(70,70,70,1))
        self.assertNotIn("recovery",r["stats"])

    def test_curve(self):
        self.ref["calibrations"]=[dict(id="C",mode="column",regime_id="A",valid_from="2026-01-01",
            rf_mass_cal=1000.,intercept=20.,model="intercept")]
        qc=dict(curve=dict(status="applicable",id="C"),recovery_pct=91)
        r=self.compare(self.old,qc=qc)
        self.assertAlmostEqual(r["stats"]["recovery"][0],100)
        self.assertEqual(r["current"]["recovery"],91)
        self.assertIsNone(self.compare(self.old)["current"]["recovery"])
        qc["curve"]["id"]="D"
        self.assertNotIn("recovery",self.compare(self.old,qc=qc)["stats"])

    def test_rejection(self):
        for change in [dict(decision="pendent"),dict(decision="rebutjada"),
                       dict(is_active=False),dict(is_outlier=True),dict(peak_blocked=True)]:
            self.assertFalse(h.usable(dict(self.entry,**change)))

    def test_timeout(self):
        e=dict(mode="COLUMN",direct_peaks=[dict(replica=1,local_khp=dict(line=1,origin_s=0,
               doc=dict(maximum=10)))])
        def bg(t):
            return h.backgrounds(e,dict(per_injection=[dict(inj_idx=1,t_hplc=0)],
                         toc_continuous=dict(t=t,y=np.ones(len(t))*125)))
        t=np.arange(0,12,1/60)
        self.assertEqual(bg(t),{"1":125})
        self.assertFalse(bg(t[(t<5)|(t>5.8)]))

    def test_index(self):
        with TemporaryDirectory() as d, patch("hpsec_calibrate.get_registry_folder",return_value=d), patch("hpsec_calibrate.load_khp_history") as live:
            p=Path(d)/h.INDEX
            live.return_value=[]
            p.write_text(json.dumps(dict(version=1,points=[self.old,{}])))
            points,warning=h.history(d)
            self.assertTrue(warning)
            self.assertFalse(points)
            p.write_text(json.dumps(dict(version=1,points=[self.old])))
            self.assertEqual(len(h.history(d)[0]),1)
            live.return_value=[dict(seq_name="old",mode="COLUMN",conc_ppm=1,decision="pendent")]
            self.assertFalse(h.history(d)[0])
