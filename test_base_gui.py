import unittest
from hpsec_qc_linia_base import coverage,flag_rows
from gui.widgets.calibrate_panel.baseline_qc_view import assessment,short_summary,summary_text

class TestBaseGUI(unittest.TestCase):
    def test_partial(self):
        rows=[{},dict(deriva_qc_ppm_eq=0),dict(incertesa_ppm_eq=0),dict(tipus='PARADA'),
              dict(incertesa_ppm_eq=0,deriva_qc_ppm_eq=0)]
        self.assertEqual(coverage(rows),dict(n_complet=1,n_parcial=2,n_amb_indicador=3,n_sense_indicador=1))
        self.assertEqual(assessment(rows[4]),('Dins del llindar',False))
        self.assertEqual(assessment(rows[0]),('No avaluable',True))
        self.assertTrue(assessment(rows[1])[1])
        self.assertFalse(assessment(rows[3])[1])

    def test_missing_ref(self):
        self.assertIn('No avaluable',short_summary(dict(rows=[{}],resum={})))

    def test_no_false_zero(self):
        text = summary_text(dict(rows=[{}],resum=dict(n_avis=0,n_injeccions=1)))
        self.assertIn("No avaluable",text)
        self.assertNotIn("avisen 0",text)

    def test_counts(self):
        from hpsec_qc_linia_base import qc_params
        params=qc_params()
        v=params['column']['ppm_eq_min']
        rows=[dict(deriva_qc_ppm_eq=d,incertesa_ppm_eq=i) for d,i in ((v,v),(2*v,0),(2*v,2*v),(0,2*v))]
        flag_rows(rows,params)
        self.assertEqual(sum(r['avis_linia_base'] for r in rows),3)
        text=short_summary(dict(rows=rows,resum=dict(n_avis=3,n_avis_deriva=2,n_avis_incertesa=2)))
        self.assertIn('avisen 3 de 4',text)
        self.assertIn('tots dos 1',text)
