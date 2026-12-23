import unittest
from gui.models.calibration_review import draft, is_calibration, calibration_run


def group(x, y, review=False):
    return dict(sample_type="KHP",khp_control=dict(nominal_ppm=x,volume_uL=400,
                peak_area=y,contributors=["1","2"],review=review))


class CalibrationReviewTests(unittest.TestCase):
    def test_routes(self):
        for name in ("306_SEQ_CAL","292_SEQ_CAL_BP"):
            self.assertTrue(calibration_run(name,{"p":{"type":"KHP"}}))
            self.assertFalse(calibration_run(name,{"p":group(1,2),"x":{"sample_type":"SAMPLE"}}))
            self.assertFalse(is_calibration(dict(seq_name=name,is_sibling_merge=True,
                                               samples_grouped={"p":group(1,2)})))
        for name in ("309_SEQ","297_SEQ","209_SEQ_LOCAL"):
            self.assertFalse(calibration_run(name,{"p":group(1,2)}))

    def test_exclude_pending_and_missing(self):
        groups={"a":group(1,10),"b":group(3,30),"c":group(.5,500,True),"d":{"sample_type":"KHP"}}
        rows,fit=draft(groups,"COLUMN")
        self.assertEqual(fit["n_points"],2)
        self.assertAlmostEqual(fit["rf_mass_cal"],25)
        self.assertEqual([r["area"] for r in rows],[None,None,10,30])

    def test_no_slope(self):
        for groups in ({},{"a":group(1,100)},{"a":group(1,10),"b":group(1,11)}):
            self.assertIsNone(draft(groups,"BP")[1])

    def test_zero_and_nan(self):
        self.assertIsNone(draft({"a":group(1,10),"b":group(2,0),"c":group(3,float("nan"))},"BP")[1])


    def test_from_verified_import(self):
        from gui.models.calibration_review import verified_run
        path="306_SEQ_CAL"
        data=dict(seq_path=path,method="COLUMN",samples={"KHP1":{"type":"KHP"},"MQ":{"type":"BLANK"}})
        self.assertTrue(is_calibration(verified_run(data,path)))
        self.assertIsNone(verified_run(data,"305_SEQ_CAL"))
        self.assertIsNone(verified_run(dict(data,valid_samples=["KHP1","X"]),path))
        data["samples"]["X"]={"type":"SAMPLE"}
        self.assertIsNone(verified_run(data,path))
