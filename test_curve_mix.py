import unittest
from unittest.mock import patch
from hpsec_khp import control_result


class MixTests(unittest.TestCase):
    def setUp(self):
        self.ref = dict(regimes=[dict(regime_id="A",start_date="2026-01-01",end_date="2026-06-30"),
                                 dict(regime_id="B",start_date="2026-07-01")])
        self.a=dict(seq="1_SEQ_CAL",date="2026-02-01",mode="COLUMN",volume=400,ppm=1,area=50,replicas=["1"],cal_id="a")
        self.b=dict(self.a,seq="2_SEQ",ppm=2,area=90,cal_id="b",date="2026-03-01")

    def fit(self,*rows):
        from hpsec_curve_mix import proposal
        return proposal(rows,"COLUMN","A",self.ref)

    def test_self_recovery(self):
        q=control_result(dict(khp_control=dict(peak_area=50,nominal_ppm=1,volume_uL=400,review=False)),
            dict(sequence="2_SEQ",sources=["2_SEQ"],regime_id="A",status="applicable",rf=100,intercept=10),False)
        self.assertIsNone(q.get("recovery_pct"))

    def test_fit(self):
        r=self.fit(self.a,self.b)
        self.assertAlmostEqual(r["rf_mass_cal"],100)
        self.assertAlmostEqual(r["intercept"],10)
        self.assertEqual(r["n_points"],2)
        self.assertEqual(r["source"]["acquired"],self.b["date"])
        self.assertEqual(len(r["source"]["source_dates"]),2)

    def test_exclude(self):
        for changed in [dict(date="2026-07-01"),dict(mode="BP"),dict(area=0),
                        dict(replicas=[]),dict(area=float("nan")),dict(date=None),
                        dict(ppm=1),dict(area=30),dict(volume=0)]:
            with self.assertRaises(ValueError):
                self.fit(self.a,dict(self.b,**changed))

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            self.fit(self.a,self.b,self.b)

    def test_overlap(self):
        self.ref["regimes"][1]["start_date"]="2026-02-10"
        with self.assertRaises(ValueError):
            self.fit(self.a,self.b)

    def test_incident(self):
        with patch("hpsec_incidents.holds",return_value=[1]), self.assertRaises(ValueError):
            self.fit(self.a,self.b)


    def test_external_only(self):
        from hpsec_curve_mix import simulated_recovery
        fit=self.fit(self.a,self.b)
        self.assertIsNone(simulated_recovery(self.b,fit))
        c=dict(self.b,seq="3_SEQ")
        self.assertAlmostEqual(simulated_recovery(c,fit),100)
        self.assertIsNone(simulated_recovery(dict(c,ppm=3),fit))

    def test_prevent_study_publication(self):
        from hpsec_curve_mix import publish
        with patch("hpsec_calibrate.load_calibration_reference",return_value=self.ref), patch("hpsec_calibrate.add_calibration") as save:
            with self.assertRaises(ValueError):
                publish([dict(self.a,study=True),self.b],"COLUMN","A","2026-03-01","test")
            save.assert_not_called()

    def test_thresholds(self):
        from hpsec_curve_mix import restrictions
        limits=dict(qc_thresholds=dict(min_points_new_calibration=5,min_r2_new_calibration=0.98))
        fit=self.fit(self.a,self.b)
        self.assertEqual(len(restrictions(fit,limits)),1)
        self.assertEqual(len(restrictions(dict(fit,r2=.8),limits)),2)

    def test_draft_changes(self):
        import tempfile
        from hpsec_curve_mix import restore_selection,save_selection
        with tempfile.TemporaryDirectory() as d,patch("hpsec_calibrate.get_registry_folder",return_value=d):
            save_selection([self.a],"COLUMN","A")
            self.assertEqual(restore_selection([self.b,self.a],"COLUMN","A"),[self.a])
            with self.assertRaises(ValueError):
                restore_selection([dict(self.a,area=51)],"COLUMN","A")
            with self.assertRaises(FileNotFoundError):
                restore_selection([self.a],"BP","A")

    def test_approval_scope(self):
        from hpsec_curve_mix import publish
        with patch("hpsec_calibrate.load_calibration_reference",return_value=self.ref), patch("hpsec_calibrate.add_calibration") as save:
            for start,reason in [("2026-02-01","retro"),("2026-03-01"," "),("2026-08-01","other")]:
                with self.assertRaises(ValueError):
                    publish([self.a,self.b],"COLUMN","A",start,reason)
            save.assert_not_called()
