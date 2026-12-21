import unittest
import hpsec_planner as p


class PlannerTests(unittest.TestCase):
    def test_blanks(self):
        names = p.injection_names(8, "BP")
        lines = [(name, 940, 0, 240) for name in names]
        r = p.sequence_plan(lines, 2888, 4632, 74, 180, 60, 35,
                            startup=True, insert_blanks=True)
        self.assertGreater(r["initial_risks"], 0)
        self.assertEqual(r["risks"], 0)
        self.assertEqual(r["blanks"][0], (4, "KHP2 R2"))
        self.assertEqual([x["name"] for x in r["rows"] if x["name"] != "MQ extra"], names)
        for i, name in r["blanks"]:
            self.assertTrue(r["rows"][i-1]["collisions"])
            self.assertEqual(r["rows"][i]["name"], name)
        self.assertEqual(r["end"], (24 + len(r["blanks"])) * 940)

    def test_no_blanks_for_existing_mq_and_impossible_case(self):
        for name, feasible in [("MQ", True), ("Mostra 1", False)]:
            r = p.sequence_plan([(name, 940, 0, 240)], 0, 4632, 74, 3600, 3600, 0,
                                startup=True, insert_blanks=True)
            self.assertEqual(r["feasible"], feasible)
            self.assertEqual(r["blanks"], [])
            self.assertEqual(len(r["rows"]), 1)

    def test_templates(self):
        for mode, count, total in (("COLUMN", 3, 15), ("BP", 8, 24)):
            names = p.injection_names(count, mode)
            self.assertEqual(len(names), total)
            self.assertEqual(names[2:4], ["KHP2 R1", "KHP2 R2"])
            self.assertEqual(names[6:8], ["Mostra 1 · R1", "Mostra 1 · R2"])
            self.assertEqual("NaOH" in names, mode == "COLUMN")
            self.assertEqual(len(p.injection_names(count, mode, False, False)), count)
        with self.assertRaises(ValueError):
            p.injection_names(500, "BP")

    def test_startup_has_no_previous_refill(self):
        r = p.plan([("A", 940, 0, 240)], 4600, 4632, 74, 180, 60, 35, startup=True)
        self.assertEqual(r["rows"][0]["events"], [])
        self.assertEqual(r["wait"], 0)

    def test_exact_boundary(self):
        self.assertEqual(p.predict_timeout_position(2,0,p.TOC_CYCLE_MIN),0.)

    def test_double_and_margins(self):
        result=p.plan([("A",4800,0,4800)],0,4631,74,0,0,0)
        self.assertEqual(result["rows"][0]["events"],[0,4631])
        for offset in (-40,599,1801):
            r=p.plan([("A",4800,0,1800)],offset,4631,74,3,0,0)
            self.assertEqual(r["risks"],1)

    def test_start_and_replicas(self):
        lines=[("KHP",900,0,250),("KHP",900,0,250)]
        r=p.plan(lines,70,4631,74,0,0,0)
        self.assertEqual(r["risks"],1)
        self.assertEqual(r["best_risks"],0)
        self.assertEqual(r["wait"],144)
        self.assertEqual(p.plan(lines,70-r["wait"],4631,74,0,0,0)["risks"],0)

    def test_no_feasible_plan(self):
        r=p.plan([("A",5000,0,5000)],200,4631,74,0,0,0)
        self.assertEqual(r["best_risks"],1)
        self.assertEqual(r["wait"],0)

    def test_invalid(self):
        for v in [[],[("A",100,30,20)],[("A",100,-1,50)]]:
            with self.assertRaises(ValueError):
                p.plan(v,0,4631,74,0,0,0)
