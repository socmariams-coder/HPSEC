"""Finestres DOC, límits i absència de cobertura."""
from unittest import TestCase
from hpsec_windows import integrate_windows
from hpsec_analyze import calcular_fraccions_temps
from hpsec_temporal import integrate_mean
from hpsec_core import distribute_doc


class Windows(TestCase):
    def setUp(self):
        self.spec = dict(time_fractions=dict(
            A=dict(start=1,end=3,subzones=dict(X=[1,1.5],Y=[1.5,3])),
            B=[3,4], C=[5,6]))

    def test_linear(self):
        for times in ([0,7],[0,1,1.5,3,4,5,6,7]):
            a = integrate_windows([dict(t_min=times,doc=times)],self.spec)
            b = a["window_balance"]
            self.assertEqual(a["total"],24.5)
            self.assertEqual(a["X"],.625)
            self.assertEqual(a["X"]+a["Y"],a["A"])
            self.assertEqual(a["A"]+a["B"]+a["C"],13.)
            self.assertEqual((b["before"],b["between"],b["after"]),(.5,4.5,6.5))

    def test_no_bridge(self):
        segments=[dict(t_min=[0,2],doc=[1,1]),dict(t_min=[4,7],doc=[1,1])]
        a = integrate_windows(segments,self.spec)
        b = a["window_balance"]
        self.assertEqual((a["A"],a["B"],a["C"],a["total"]),(1.,0.,1.,5.))
        self.assertEqual(b["missing_internal_min"]["B"],1.)
        self.assertEqual(b["measured_min"]["B"],0.)
        self.assertEqual(b["between"],1.)
        self.assertEqual(b["gaps_min"],[(2.,4.)])
        self.assertEqual(integrate_mean(dict(segments=segments))["total"],5.)

    def test_native(self):
        t = [0,1,2,3,4,5,16,17,18,19,20,21]
        a = calcular_fraccions_temps(t,[1]*len(t))
        self.assertEqual(a["total"],10.)
        self.assertEqual(a["window_balance"]["gaps_min"],[(5.,16.)])

    def test_overlap(self):
        with self.assertRaises(ValueError):
            integrate_windows([dict(t_min=[0,1],doc=[1,1])]*2)
        self.spec["time_fractions"]["B"]=[2,4]
        with self.assertRaises(ValueError):
            integrate_windows([dict(t_min=[0,7],doc=[1,1])],self.spec)

    def test_balance(self):
        a = integrate_windows([dict(t_min=[0,100],doc=[1,1])],exclude_from_total=["SB"])
        b = distribute_doc(a,2.)
        self.assertAlmostEqual(sum(b["fractions"].values())+sum(b["outside_ppm"].values()),2.)
        self.assertNotIn("SB",b["fractions"])
        self.assertAlmostEqual(sum(a[n] for n in ("HS-1","HS-2","HS-3","HS-4")),a["HS"])
        self.assertAlmostEqual(a["BB-1"]+a["BB-2"],a["BB"])
        self.assertAlmostEqual(a["HS-1_pct"],100*a["HS-1"]/a["HS"])

    def test_panel(self):
        from types import SimpleNamespace
        from PySide6.QtWidgets import QApplication,QTableWidget
        from gui.widgets.quantify_panel import QuantifyPanel
        app=QApplication.instance() or QApplication([])
        table=QTableWidget()
        a=integrate_windows([dict(t_min=[0,14],doc=[1,1]),dict(t_min=[15,80],doc=[1,1])])
        q=dict(doc_areas=a,valid=False)
        panel=SimpleNamespace(_frac_table=table)
        def rows():
            QuantifyPanel._populate_fractions_table(panel,dict(quantification=q))
            return {table.item(i,0).text():[table.item(i,j).text() for j in range(table.columnCount())]
                    for i in range(table.rowCount())}
        pending=rows()
        self.assertEqual(pending["BioP"][-2],"60.0")
        self.assertEqual(pending["Exterior anterior"][-1],"—")
        balance=distribute_doc(a,79.)
        q.update(valid=True,concentration_ppm_direct=79.,fractions=balance.pop("fractions"),fraction_balance=balance)
        final=rows()
        self.assertEqual(final["Exterior anterior"][-1],"12.0000")
        self.assertEqual(final["Exterior posterior"][-1],"1.3500")
        self.assertEqual(final["Entre finestres"][-1],"0.0000")
        table.close()
