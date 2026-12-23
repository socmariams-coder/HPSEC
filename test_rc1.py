import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from hpsec_display import ppm,ppb
from hpsec_version import SUITE_VERSION
from hpsec_utils import _atomic_write_json as dump
import hpsec_sequence_report as r


class Release(unittest.TestCase):
    def test_precision(self):
        self.assertEqual([ppb(v) for v in (None,0,0.2,-0.01,99.9)],["—","0","< 1","> −1","100"])
        self.assertEqual([ppm(v) for v in (0.001,3.8989,0)],["< 0,01","3,90","0,00"])

    def test_older_sequence(self):
        with TemporaryDirectory() as root:
            seq=Path(root)/"TEST_SEQ"
            data=r.folder(seq)
            dump(data/"import_manifest.json",dict(sequence=dict(method="COLUMN"),samples=[],suite_version="2.0.0"))
            dump(data/"analysis_result.json",dict(samples_grouped={"M":dict(sample_type="SAMPLE",replicas={})},suite_version="2.1.0",quantification_pending=False))
            path,level=r.write_report(seq,5,final=True)
            self.assertEqual(level,5)
            versions=r.read(data/"review_result.json")["versions"]
            self.assertEqual(versions,dict(report=SUITE_VERSION,analysis="2.1.0",verify=None,engine=None,quantification=None,**{"import":"2.0.0"}))
            self.assertIn("HPSEC 2.1.0",path.read_text(encoding="utf8"))
            self.assertIn(SUITE_VERSION,path.read_text(encoding="utf8"))


    def test_selected_dad(self):
        from gui.widgets.samples_db_panel import _extract_sample_metrics
        g=dict(selected=dict(doc="1",dad="2"),replicas={
            "1":dict(areas={"A254":{"total":8}}),
            "2":dict(areas={"A254":{"total":32.9216328}})})
        self.assertEqual(_extract_sample_metrics(g)["a254"],32.9216328)
        g["replicas"]["2"]=dict(dad_info={"area_254":17})
        self.assertEqual(_extract_sample_metrics(g)["a254"],17)
        g["selected"]["dad"]="none"
        self.assertIsNone(_extract_sample_metrics(g)["a254"])
