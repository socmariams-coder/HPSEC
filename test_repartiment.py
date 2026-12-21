"""Repartiment del total DOC. Registre simulat i GUI sense fitxers de dades."""
import unittest

import hpsec_results as hr
from hpsec_core import distribute_doc
from hpsec_config import get_config
import test_fase2


class Repartiment(unittest.TestCase):
    def setUp(self):
        test_fase2.TestFase2.setUp(self)
        self.g["selected"]["doc_manual"] = True
        self.doc = self.g["replicas"]["2"]["areas"]["DOC"]
        self.doc.update(dict.fromkeys(dict(get_config().get_all_fractions()), 0.))
        self.doc.update({"BioP":5., "HS":100., "HS-1":25., "BB":80., "LMW":20.})

    def test_intercept(self):
        q = hr.quantify_group(self.g, self.ready, {})
        self.assertTrue(q["valid"])
        self.assertAlmostEqual(q["fractions"]["BioP"], 2*5/210)
        self.assertEqual(q["fractions"]["SB"], 0.)
        balance = q["fraction_balance"]
        self.assertAlmostEqual(balance["subzones"]["HS-1"], 2*25/210)
        self.assertEqual(balance["unassigned_area"], 5.)
        self.assertAlmostEqual(sum(q["fractions"].values()) + balance["unassigned_ppm"], 2.)
        self.assertEqual(q["per_replica"]["2"]["fractions"],q["fractions"])
        self.assertFalse(hr._old_fractions(dict(quantification=q),"COLUMN"))
        self.assertTrue(hr._old_fractions(dict(quantification=dict(fractions={"HS":1.})),"COLUMN"))

    def test_reopen(self):
        q = hr.quantify_group(self.g, self.ready, {})
        data = dict(method="COLUMN", curve_context=self.ready,
                    samples_grouped={"test":dict(quantification=q)})
        self.assertFalse(hr.invalidate_stale(data,"A"))
        q.pop("fraction_method")
        self.assertTrue(hr.invalidate_stale(data,"A"))
        self.assertTrue(data["quantification_pending"])
        self.assertIsNone(data["samples_grouped"]["test"]["quantification"])

    def test_limits(self):
        for changes in (dict(total=0),dict(total=50),dict(HS=None),dict(BB=-1),dict(SB=float("nan"))):
            self.assertIsNone(distribute_doc(dict(self.doc, **changes), 1.))
        self.assertEqual(sum(distribute_doc(self.doc, 0.)["fractions"].values()), 0)
        data = dict(self.doc,total=110., excluded_fractions=["HS"])
        result = distribute_doc(data, 1.)
        self.assertNotIn("HS",result["fractions"])
        self.assertNotIn("HS-1",result["subzones"])
        self.assertEqual(result["unassigned_area"],5.)

    def test_review(self):
        q = hr.quantify_group(self.g, self.ctx, {})
        self.assertEqual(q["fractions"],{})
        self.assertNotIn("fraction_balance",q)
        self.assertEqual(q["provisional_ppm"],2.)

    def test_panel(self):
        from PySide6.QtWidgets import QApplication
        from gui.widgets.quantify_panel import QuantifyPanel
        app = QApplication.instance() or QApplication([])
        panel = QuantifyPanel(None)
        q = hr.quantify_group(self.g, self.ready, {})
        self.g["quantification"] = q
        panel._analysis_result = {"samples_grouped":{"test":self.g}}
        panel._render_detail("test")
        table = panel._frac_table
        rows = {table.item(i,0).text():table.item(i,table.columnCount()-1).text()
                for i in range(table.rowCount())}
        self.assertEqual(rows["BioP"],"0.0476")
        self.assertEqual(rows["Sense assignar"],"0.0476")
        self.assertEqual(rows["Total"],"2.0000")
        bars = {c.get_label():c for c in panel._rep_figure.axes[0].containers}
        self.assertAlmostEqual(bars["BioP"][1].get_height(),q["fractions"]["BioP"])
        self.assertAlmostEqual(sum(c[1].get_height() for c in bars.values()),2.)
        panel._analysis_result["quantification_pending"] = True
        panel._render_detail("test")
        self.assertEqual(table.rowCount(),0)
        panel.close()
