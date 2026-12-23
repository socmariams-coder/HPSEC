"""Informe únic i recuperació, sense cap fitxer de laboratori."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import hpsec_sequence_report as r
import hpsec_decisions as d
from hpsec_utils import _atomic_write_json as dump


class Report(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.seq=Path(tmp.name)/"QA_SEQ"
        self.data=d.folder(self.seq)
        self.file=r.destination(self.seq)
        dump(self.data/"import_manifest.json",dict(sequence={"method":"COLUMN"},samples=[]))

    def test_preview(self):
        ctx=dict(status="review",acquired="2026-03-02",valid_from="2026-06-26",
                 regime_id="A",id="global",rf=793.9,intercept=28.88)
        item=dict(review=False,decision="auto",contributors=["1","2"],cal_id="k",
                  peak_area=641.17,volume_uL=400,nominal_ppm=2)
        q=dict(khp_control=item,curve=ctx,decision="control",regime_id="A")
        entry=dict(cal_id="k",decision="auto",area=641.17,volume_uL=400,conc_ppm=2,
                   selection=dict(selected_replicas=[1,2]))
        self.assertAlmostEqual(r.recovery(entry,q,ctx)[1],96.405,places=3)
        self.assertNotIn("recovery_pct",q)
        for override in [dict(cal_id="other"),dict(is_outlier=True),dict(area=700)]:
            self.assertIsNone(r.recovery({**entry,**override},q,ctx)[1])
        for change in [dict(decision="excluded"),dict(regime_id="B"),dict(khp_control={**item,"review":True})]:
            self.assertIsNone(r.recovery(entry,{**q,**change},ctx)[1])
        ctx["status"]="blocked"
        self.assertIsNone(r.recovery(entry,q,ctx)[1])

    def test_initial(self):
        self.assertFalse(r.current_report(self.seq))
        self.assertFalse(self.file.exists())
        r.refresh(self.data,1)
        self.assertTrue(r.current_report(self.seq))
        self.assertEqual(r.level_on_disk(self.seq),1)
        before=self.file.read_bytes()
        r.level_on_disk(self.seq)
        self.assertEqual(before,self.file.read_bytes())

    def test_notes(self):
        r.refresh(self.data,1)
        d.change_note(self.data,"QA",entry={"note":"<b>1</b>"})
        html=self.file.read_text("utf8")
        self.assertIn("&lt;b&gt;1&lt;/b&gt;",html)
        self.assertNotIn("<b>1</b>",html)
        self.assertNotIn('src="http',html)

    def test_interruption(self):
        r.refresh(self.data,1)
        before=self.file.read_bytes()
        with patch.object(r,"checkpoint",side_effect=OSError("interromput")):
            with self.assertRaises(OSError):
                r.write_report(self.seq,2)
        self.assertEqual(before,self.file.read_bytes())

    def test_stage_and_balance(self):
        g=dict(sample_type="SAMPLE",replicas={},quantification=dict(valid=True,decision="single",
               doc_areas=dict(total=10,P=5,P_pct=50,S=2),fractions={"P":1.5},
               fraction_balance=dict(subzones={"S":0.6},unassigned_area=5,unassigned_pct=50,unassigned_ppm=1.5)))
        dump(self.data/"analysis_result.json",dict(analysis_revision="r1",samples_grouped={"M":g},quantification_pending=False))
        with patch("hpsec_results.stale",return_value=False):
            r.write_report(self.seq,5,final=True)
            self.assertTrue(r.current_report(self.seq))
            self.assertIn("<td>S</td><td>2</td><td>—</td><td>0,60</td>",self.file.read_text("utf8"))
            with self.assertRaises(ValueError):
                r.regenerate(self.seq,"r0",True)
            self.file.write_text("invalid","utf8")
            self.assertFalse(r.current_report(self.seq))
            r.refresh(self.data,1)
            with self.assertRaises(ValueError):
                r.regenerate(self.seq,"r1",True)
            self.assertNotIn("DOC (ppm)",self.file.read_text("utf8"))

    def test_reset(self):
        from hpsec_reset import reset_stage
        r.refresh(self.data,1)
        other=self.file.parent/"nota.txt"
        other.write_text("QA")
        self.assertFalse(reset_stage(self.seq,1)["errors"])
        self.assertTrue(self.file.is_file())
        self.assertTrue(other.is_file())


    def test_change_during_write(self):
        r.write_report(self.seq,1)
        before=self.file.read_bytes()
        def edit(stage):
            if stage=="html_ready":
                dump(self.data/"user_notes.json",dict(notes=[dict(note="nova")]))
        with patch.object(r,"checkpoint",side_effect=edit),self.assertRaises(ValueError):
            r.write_report(self.seq,1)
        self.assertEqual(self.file.read_bytes(),before)
        self.assertFalse(r.current_report(self.seq))
        self.assertFalse(list(self.file.parent.glob(".report-*.part")))

    def test_cal_after_reimport(self):
        r.write_report(self.seq,1)
        with patch.object(r,"calibration",return_value={"points":[]}),self.assertRaises(ValueError):
            r.regenerate(self.seq,final=True)

    def test_source_change_after_quantification(self):
        a=dict(samples_grouped={"M":dict(sample_type="SAMPLE",replicas={})},
               curve_context=dict(status="review",regime_id="A"),quantification_pending=False)
        dump(self.data/"analysis_result.json",a)
        with patch("hpsec_results.stale",return_value=False):
            r.write_report(self.seq,4)
            self.assertTrue(r.current_report(self.seq))
        with patch("hpsec_results.stale",return_value=True):
            self.assertFalse(r.current_report(self.seq))
            self.assertEqual(r.write_report(self.seq,5,final=True)[1],3)

    def test_regime_mismatch(self):
        ctx=dict(status="applicable",regime_id="A")
        q=dict(concentration_ppm_direct=1,valid=True,curve=ctx,regime_id="B")
        self.assertTrue(r.inconsistent(dict(curve_context=ctx,samples_grouped={"M":dict(quantification=q)})))

    def test_modified_html(self):
        dump(self.data/"analysis_result.json",dict(samples_grouped={"M":dict(sample_type="SAMPLE",replicas={})},quantification_pending=False))
        with patch("hpsec_results.stale",return_value=False):
            r.write_report(self.seq,5,final=True)
        self.assertTrue(r.current_report(self.seq))
        with self.file.open("ab") as stream:
            stream.write(b"alterat")
        self.assertFalse(r.current_report(self.seq))

    def test_retire_after_reimport(self):
        import hpsec_workflow as w
        dump(self.data/"calibration_result.json",dict(seq_name=self.seq.name))
        dump(self.data/"analysis_result.json",dict(samples_grouped={}))
        snapshot=w.preserve_results(self.seq)
        r.write_report(self.seq,1)
        w.retire_after(snapshot,0)
        self.assertTrue(r.current_report(self.seq))
        self.assertEqual(r.level_on_disk(self.seq),1)
