import unittest
import numpy as np
from hpsec_analyze import compare_replicas


def replica(origin):
    t = np.arange(0., 600., 4.)
    y = np.exp(-((t + origin - 240.) / 32.)**2)
    return dict(processed=True, t_doc=t/60, y_doc_net=y, inj_volume=100,
                areas={"DOC": {"total": 10.}},
                provenance={"timeline": dict(origin_s=origin, issues=[], shift_s=0.,
                                             sequence="seq", line=1 if not origin else 2)})


class Temporal(unittest.TestCase):
    def test_selected_segments(self):
        from hpsec_temporal import composition_trace, single_trace, integrate_mean
        a,b = replica(0),replica(4)
        for r in (a,b):
            r["y_doc_net"] += 1
            for k in ("t_doc","y_doc_net"):
                r[k] = np.delete(r[k],np.arange(100,111))
        grid = np.union1d(a["t_doc"],b["t_doc"]+4/60)
        trace = composition_trace(a,b,grid,np.ones(len(grid)))
        self.assertEqual(len(trace["segments"]),2)
        self.assertGreater(trace["missing_internal_s"],0)
        self.assertLess(trace["missing_internal_s"],single_trace(a)["missing_internal_s"])
        self.assertLess(integrate_mean(trace)["total"],10.)

    def test_segmented_quantification(self):
        from hpsec_analyze import calcular_fraccions_temps, area_to_ppm
        from hpsec_results import quantify_group
        a,b = replica(0),replica(4)
        for r in (a,b):
            r["y_doc_net"] += 1
            for k in ("t_doc","y_doc_net"):
                r[k] = np.delete(r[k],np.arange(100,106))
            r["areas"]["DOC"] = calcular_fraccions_temps(r["t_doc"],r["y_doc_net"])
        group = dict(selected={"doc":"1"}, replicas={"1":a,"2":b},sample_type="SAMPLE")
        ctx = dict(acquired="2026-03-02",mode="bp",rf=10.,intercept=0.,id="test",regime_id="test",status="applicable")
        q = quantify_group(group,ctx,{})
        self.assertEqual(q["decision"],"mean",q["reason"])
        segments = q["mean_trace"]["segments"]
        self.assertEqual(len(segments),2)
        area = sum(np.trapezoid(p["doc"],p["t_min"]) for p in segments)
        self.assertLess(area,q["mean_individual_areas"]["total"])
        self.assertAlmostEqual(q["doc_areas"]["total"],area)
        self.assertAlmostEqual(q["concentration_ppm"],area_to_ppm(area,10.,100))
        self.assertEqual(q["area_method"],"integrated_common_segments")

    def test_no_mean_across_missing_maximum(self):
        from hpsec_temporal import compare
        a,b = replica(0),replica(4)
        for key in ("t_doc","y_doc_net"):
            b[key] = np.delete(b[key],np.arange(54,65))
        self.assertFalse(compare(a,b)["usable"])

    def test_obsolete_segmented_result(self):
        from hpsec_results import _old_mean
        q = dict(decision="mean",mean_trace={"segments":[{},{}]},area_method="mean_individual_areas")
        self.assertTrue(_old_mean({"quantification":q}))

    def test_selected_fraction_table(self):
        from types import SimpleNamespace
        from PySide6.QtWidgets import QApplication,QTableWidget
        from gui.widgets.quantify_panel.panel import QuantifyPanel
        app = QApplication.instance() or QApplication([])
        table = QTableWidget()
        panel = SimpleNamespace(_frac_table=table)
        q = dict(per_replica={"1":{},"2":{}},doc_areas=dict(HS=20.,HS_pct=40.,total=50.))
        g = dict(quantification=q,replicas={k:dict(areas=dict(DOC=dict(HS=v,total=50.)))
                                           for k,v in [("1",21.),("2",23.)]})
        QuantifyPanel._populate_fractions_table(panel,g)
        self.assertEqual(table.rowCount(),1)
        self.assertEqual([table.item(0,i).text() for i in range(1,5)],
                         ["21.0","23.0","20.0","40.0%"])
        q["doc_areas"] = {}
        QuantifyPanel._populate_fractions_table(panel,g)
        self.assertEqual(table.item(0,3).text(),"—")
        table.close()

    def test_equal_length(self):
        a,b = replica(0),replica(40)
        doc = compare_replicas(a,b,"BP")["doc"]
        self.assertAlmostEqual(doc["pearson"],1.,places=6)
        self.assertEqual(doc["timeline"]["delta_s"],40.)


    def test_missing_and_duplicate(self):
        from hpsec_temporal import compare
        a,b = replica(0),replica(40)
        b["provenance"]["timeline"]["line"]=1
        self.assertFalse(compare(a,b)["usable"])
        b.pop("provenance")
        self.assertFalse(compare(a,b)["usable"])

    def test_support(self):
        from hpsec_temporal import compare
        a,b = replica(0),replica(300)
        self.assertFalse(compare(a,b)["usable"])
        b = replica(40)
        b["t_doc"][2]=b["t_doc"][1]
        self.assertFalse(compare(a,b)["usable"])

    def test_residual_not_applied(self):
        from hpsec_temporal import compare
        a,b = replica(0),replica(40)
        b["y_doc_net"]=np.roll(b["y_doc_net"],2)
        r=compare(a,b)
        self.assertFalse(r["usable"])
        self.assertEqual(r["residual_s"],8)
        self.assertLess(r["pearson"],1.)

    def test_gaps_and_integral(self):
        from hpsec_temporal import mean_trace, integrate_mean
        a,b = replica(0),replica(40)
        for k in ("t_doc","y_doc_net"):
            b[k]=np.delete(b[k],np.arange(75,81))
        before=a["y_doc_net"].copy()
        trace=mean_trace([b,a])
        self.assertEqual(trace,mean_trace([a,b]))
        self.assertEqual(len(trace["segments"]),2)
        self.assertAlmostEqual(trace["segments"][0]["t_min"][0],40/60)
        from hpsec_analyze import calcular_fraccions_temps
        areas=[]
        for r,d in [(a,0),(b,40)]:
            areas.append(sum(calcular_fraccions_temps(p["t_min"],np.interp(
                p["t_min"],r["t_doc"]+d/60,r["y_doc_net"]))["total"] for p in trace["segments"]))
        self.assertAlmostEqual(integrate_mean(trace)["total"],np.mean(areas))
        np.testing.assert_array_equal(a["y_doc_net"],before)

    def test_uv_independent(self):
        a,b = replica(0),replica(40)
        t=np.arange(100,dtype=float)
        for r,v in [(a,t),(b,t+2)]:
            r["df_dad"]={"time (min)":v/60,"254":np.exp(-((v-30)/5)**2)}
        keep=b["df_dad"]["254"].copy()
        doc=compare_replicas(a,b,"BP")
        self.assertAlmostEqual(doc["dad"]["pearson_254"],1.)
        np.testing.assert_array_equal(keep,b["df_dad"]["254"])

    def test_chronology(self):
        from hpsec_temporal import attach, issues
        groups={"n":{"1":replica(0),"2":replica(40)}}
        source={}
        records=[]
        for key,r in groups["n"].items():
            r["injection_index"]=int(key)
            source[key]={"direct":dict(row_start=8,row_end=157)}
            records.append(dict(line=int(key),replica=key,sample="n",t_hplc=0))
        data=dict(seq_name="A",samples={"n":dict(replicas=source)},bp_alignment=dict(
            toc_continuous=dict(t=np.arange(150)*4/60),per_injection=records,t0_clock="2026-01-01"))
        attach(data,groups,"BP")
        self.assertTrue(all(issues(r) for r in groups["n"].values()))
