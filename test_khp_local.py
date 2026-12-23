"""Contractes de la integració local i de la selecció a Verificar."""
import unittest
from copy import deepcopy
import numpy as np
import pandas as pd
from hpsec_khp import evidence
from hpsec_khp_local import direct_input,apply_local,compare_local,previous_selection


def injection(bp=False, replica=1, slope=.2, source="254", secondary=0):
    t = np.arange(0,10 if bp else 60,1/30)
    td = 1.1 if bp else 21.
    q = 3.8 if bp else 23.
    u = np.arange(0,10 if bp else 60,.01)
    v = 12*np.exp(-((u-td)/.13)**2)
    y = 52+slope*t+100*np.exp(-((t-q)/.35)**2)+secondary*np.exp(-((t-35)/.8)**2)
    metadata = dict(name='KHP2',replica=replica,conc_ppm=2,volume_uL=100 if bp else 400,
                    method='BP' if bp else 'COLUMN',seq_path='test')
    return direct_input(t,y,metadata,pd.DataFrame({'time (min)':u,source:v}))


class TestLocal(unittest.TestCase):
    def test_signed_and_secondary(self):
        a,b = injection(),injection(secondary=2000)
        apply_local([a,b],{})
        self.assertAlmostEqual(a['area'],b['area'])
        self.assertAlmostEqual(a['area'],100*.35*np.sqrt(np.pi),delta=.1)
        self.assertLess(a['peak_info']['t_end'],35.)
        self.assertGreater(a['local_khp']['doc']['levels'][1],a['local_khp']['doc']['levels'][0])
        c = injection()
        c['y_doc'][(c['t_doc']>25)&(c['t_doc']<26)] -= 2.
        apply_local([c],{})
        self.assertLess(c['area'],a['area']-1.8)

    def test_boundary_gap(self):
        a,b=injection(True),injection(True,2)
        b['timeout_info']=dict(timeouts=[dict(t_start_min=-1.5,t_end_min=-.2)])
        apply_local([a,b],{})
        self.assertTrue(a['area']>0)
        self.assertIsNone(evidence(b)['area'])
        self.assertTrue(b['peak_gaps'])

    def test_dad_and_clock(self):
        for source in ('254.00000','254','DAD 254 nm'):
            a=injection(source=source)
            apply_local([a],{})
            self.assertGreater(a['a254_doc_ratio'],0)
        for key in ('t_doc','t_dad'):
            a=injection()
            a[key]=a[key].copy()
            a[key][8]=a[key][7]
            apply_local([a],{})
            self.assertIsNone(evidence(a)['area'])
        a=injection(source='220')
        apply_local([a],{})
        self.assertIsNone(evidence(a)['area'])

    def test_concordance(self):
        a,b=injection(),injection(replica=2)
        b['y_doc'] *= 1.5
        apply_local([a,b],{})
        pair=compare_local([a,b])
        self.assertTrue(pair['warnings'])
        self.assertGreater(pair['diff'],30.)
        self.assertEqual(a['shift_min'],-2.)

    def test_selection(self):
        a,b=injection(),injection(replica=2)
        apply_local([a,b],{})
        peaks=[evidence(a),evidence(b)]
        e=dict(conc_ppm=2,volume_uL=400,direct_peaks=deepcopy(peaks),
               selection=dict(method='R2',selected_replicas=[2],is_manual=True))
        self.assertEqual(previous_selection([e],peaks,2,400,[a,b]),e['selection'])
        self.assertIsNone(previous_selection([e],peaks,2,400,[a]))
        peaks[0]['area']+=.1
        self.assertIsNone(previous_selection([e],peaks,2,400,[a,b]))


    def test_multiple_volumes(self):
        from unittest.mock import patch
        import hpsec_calibrate as hc
        base=dict(seq_name='286_SEQ_BP',mode='BP',conc_ppm=2.)
        entries=[dict(base,volume_uL=v,cal_id=str(v)) for v in (50,100)]
        other=dict(base,seq_name='A',volume_uL=100,cal_id='A')
        with patch.object(hc,'load_khp_history',return_value=[other,dict(base,volume_uL=90)]), \
                patch.object(hc,'save_khp_history',return_value=True) as save:
            count=hc.register_calibration_registry('test',dict(registered_calibrations=entries))
            self.assertEqual(count,2)
            self.assertEqual(save.call_count,1)
            self.assertEqual(save.call_args.args[1],[other]+entries)

    def test_decision_is_scoped_to_evidence(self):
        from hpsec_khp_local import restore_decision
        r = injection()
        apply_local([r],{})
        old = dict(seq_name='S', mode='COLUMN', conc_ppm=2., volume_uL=400,
                   seq_date='2026-03-02', decision='acceptada', decision_by='qa',
                   direct_peaks=[evidence(r)], area=r['area'], valid_for_calibration=True,
                   selection=dict(method='single',selected_replicas=[1]))
        new = dict(deepcopy(old),decision='auto')
        restore_decision(new,[old])
        self.assertEqual(new['decision'],'acceptada')
        for change in (dict(area=old['area']+1),dict(peak_blocked=True),
                       dict(seq_date='2026-10-12'), dict(selection=dict(method='pending',selected_replicas=[]))):
            new = dict(deepcopy(old),decision='auto',**change)
            restore_decision(new,[old])
            self.assertEqual(new['decision'],'pendent')
        new = dict(deepcopy(old),decision='auto')
        new['direct_peaks'][0]['local_khp']['reason']='Canvi'
        restore_decision(new,[old])
        self.assertEqual(new['decision'],'pendent')
        repeat = dict(deepcopy(new),decision='auto')
        repeat.pop('review_reason')
        restore_decision(repeat,[new])
        self.assertEqual(repeat['decision'],'pendent')
        self.assertEqual(repeat['review_reason'],new['review_reason'])
        new = dict(deepcopy(old),decision='auto')
        restore_decision(new,[dict(old,decision='rebutjada')])
        self.assertEqual(new['decision'],'rebutjada')
