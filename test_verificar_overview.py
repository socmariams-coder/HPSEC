import unittest
from unittest.mock import patch
from gui.widgets.calibrate_panel.overview import describe, incident_text, timeouts

class TestVerificar(unittest.TestCase):
    def setUp(self):
        self.e = dict(decision='auto',conc_ppm=2.,volume_uL=100,area=10.,
                      direct_peaks=[dict(replica='1',area=10.,maximum=4.,
                                         local_khp=dict(blocked=False,ratio=100.))],
                      selection=dict(method='R1',selected_replicas=[1]))
        self.qc = dict(status='PASS',recovery_pct=100.)

    def test_sense_cobertura(self):
        self.assertEqual(timeouts({}),(None,None))
        self.assertEqual(timeouts(dict(seq_timeouts=[])),(None,0))

    def test_recarrega_unica(self):
        imp=dict(bp_alignment=dict(per_injection=[dict(doc_rows=(10,20)),dict(doc_rows=(21,32))]),
                 seq_timeouts=[dict(toc_row_before=k,toc_row_after=k+1) for k in (3,9,13,20,20,32,55)])
        self.assertEqual(timeouts(imp),(3,6))

    def test_recovery(self):
        fields,detail,_ = describe(self.e,self.qc)
        self.assertEqual(fields[6],'100,0 %')
        self.assertIn('DOC/A254',detail)
        for key,value in [('is_outlier',True),('decision','pendent'),('decision','rebutjada'),
                          ('peak_blocked',True),('valid_for_calibration',False),('is_active',False)]:
            self.assertEqual(describe(dict(self.e,**{key:value}),self.qc)[0][6],'—')

    def test_sense_seleccio(self):
        self.e.update(decision='pendent', selection={'method':'pending'})
        fields,_,attention=describe(self.e,self.qc)
        self.assertEqual(fields[5:7],['—','—'])
        self.assertEqual(fields[-1],'Tria les rèpliques')
        self.assertTrue(attention)

    def test_incidencies(self):
        note=dict(sequence='306_SEQ_CAL',status='observed',impact='note',observation='seguiment')
        rows=[note,dict(note,impact='hold',observation='aturada'),
              dict(note,sequence='306_SEQ',observation='altra'),dict(note,status='closed',observation='tancada')]
        with patch('hpsec_incidents.history',return_value=rows):
            msg,alert=incident_text('306_SEQ_CAL')
            self.assertTrue(alert)
            self.assertTrue(msg.startswith('Atura'))
            self.assertNotIn('altra',msg)
            self.assertNotIn('tancada',msg)
        with patch('hpsec_incidents.history',side_effect=OSError):
            self.assertTrue(incident_text('306_SEQ_CAL')[1])
