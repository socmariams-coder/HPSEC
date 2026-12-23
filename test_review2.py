import unittest
from unittest.mock import patch
from gui.models.calibration_review import draft, with_controls, verified_run
from hpsec_review import queue


def group(x,y):
    return dict(sample_type="KHP",khp_control=dict(nominal_ppm=x,volume_uL=400,
                peak_area=y,contributors=["1"],review=False))


class ReviewTests(unittest.TestCase):
    def test_invalid_slope(self):
        for y in (10,20):
            self.assertIsNone(draft({"x":group(1,20),"y":group(2,y)},"COLUMN")[1])

    def test_bad_mass(self):
        for x in ("?",float("inf"),-1):
            rows,_=draft({"x":group(x,100)},"BP")
            self.assertIsNone(rows[0]["mass"])

    def test_rejected(self):
        g=group(1,50)
        g["khp_control"]["decision"]="rebutjada"
        self.assertEqual(draft({"x":g},"BP")[0][0]["status"],"Rebutjat")

    def test_stale_recovery(self):
        g=group(1,50)
        g["quantification"]=dict(recovery_pct=98,khp_control=g["khp_control"])
        data=dict(samples_grouped={"K":g})
        with patch("gui.models.calibration_review.local_controls",return_value={"K":group(1,60)["khp_control"]}):
            updated=with_controls(data,"seq")
        self.assertFalse(updated["samples_grouped"]["K"].get("quantification"))
        self.assertEqual(g["quantification"]["recovery_pct"],98)

    def test_routes(self):
        path="306_SEQ_CAL"
        im=dict(seq_path=path,method="COLUMN",samples={"K":{"sample_type":"KHP"}})
        self.assertEqual(verified_run(im,path)["samples_grouped"]["K"]["sample_type"],"KHP")
        self.assertIsNone(verified_run(dict(im,method=None),path))

    def test_missing_and_rejected(self):
        data=dict(samples_grouped={"K":dict(sample_type="KHP")})
        with patch("gui.models.calibration_review.local_controls",return_value={}):
            self.assertEqual(len(queue(with_controls(data,"seq"))),1)
        with patch("gui.models.calibration_review.local_controls",return_value={"K":dict(review=True,decision="rebutjada")}):
            self.assertFalse(queue(with_controls(data,"seq")))

    def test_diagnostics(self):
        groups={"x":group(1,50),"y":group(2,90),"z":group(3,130)}
        rows,fit=draft(groups,"COLUMN")
        self.assertEqual(fit["n_levels"],3)
        self.assertAlmostEqual(fit["intercept"],10)
        self.assertAlmostEqual(rows[1]["bias_pct"],0)
        self.assertAlmostEqual(rows[1]["back_ppm"],2)
        self.assertAlmostEqual(rows[1]["residual"],0)


    def test_keep_matching_recovery(self):
        g=group(1,50)
        c=g["khp_control"]
        c.update(cal_id="K1",decision="auto")
        g["quantification"]=dict(recovery_pct=98,khp_control=dict(c))
        with patch("gui.models.calibration_review.local_controls",return_value={"K":c}):
            updated=with_controls(dict(samples_grouped={"K":g}),"seq")
        self.assertEqual(updated["samples_grouped"]["K"]["quantification"]["recovery_pct"],98)

    def test_two_distinct_masses(self):
        rows,fit=draft({"x":group(1,50),"y":group(1,51),"z":group(2,98)},"BP")
        self.assertEqual(fit["n_levels"],2)
        self.assertEqual(fit["n_points"],3)

    def test_duplicate_entries(self):
        from gui.models.calibration_review import local_controls
        e=dict(seq_name="306_SEQ_CAL",method="COLUMN",mode="COLUMN",cal_id="x",decision="auto",
               volume_uL=400,conc_ppm=1,valid_for_calibration=True,is_active=True,area=10,
               selection=dict(selected_replicas=["1"]),
               direct_peaks=[dict(name="K",replica="1",local_khp=dict(doc=dict(area=10)),area=10)])
        with patch("hpsec_calibrate.load_local_calibrations",return_value=[e,e]):
            self.assertFalse(local_controls(e,e["seq_name"]))
        with patch("hpsec_calibrate.load_local_calibrations",return_value=[dict(e,area=11)]):
            self.assertTrue(local_controls(e,e["seq_name"])["K"]["review"])
