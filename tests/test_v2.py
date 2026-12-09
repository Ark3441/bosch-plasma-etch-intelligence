import sys
from pathlib import Path
import unittest
import sqlite3
from contextlib import closing
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bosch_etch import v2

class V2Tests(unittest.TestCase):
    def test_future_trace_does_not_change_prefix(self):
        t=np.arange(0,650,.2)
        trace=pd.DataFrame({'time_s':t,'Stat3_Etch_MV_SourceRFLoadPower':np.where(t<2,0,2800),
                            'Stat3_Etch_MV_Gas4Flow':np.sin(t), 'sensor':t})
        before,qa=v2.prefix_features(trace,10)
        changed=trace.copy()
        changed.loc[t>qa['cutoff_s'],'sensor']=1e12
        changed.loc[t>qa['cutoff_s'],'Stat3_Etch_MV_SourceRFLoadPower']=1e12
        after,_=v2.prefix_features(changed,10)
        self.assertEqual(before,after)
        truncated=trace[trace.time_s<=qa['cutoff_s']].copy()
        self.assertEqual(before,v2.prefix_features(truncated,10)[0])

    def test_frozen_spc_limits_and_shift(self):
        ref=np.array([9.,10.,11.,10.,9.,10.])
        base=v2.control_chart(ref,[10,10,10])
        shifted=v2.control_chart(ref,[10,10,50])
        np.testing.assert_array_equal(base.ucl,shifted.ucl)
        self.assertTrue(shifted.i_alert.iloc[-1])
        self.assertTrue(shifted.cusum_alert.iloc[-1])

    def test_training_only_preprocessing(self):
        train=pd.DataFrame({'a':[1.,2.,np.nan,3.],'constant':[1,1,1,1],
                            'roundoff':[1,1+1e-14,1,1]})
        test=pd.DataFrame({'a':[1e9],'constant':[2],'roundoff':[4]})
        a,b,cols,pipe=v2.numeric_fit(train,test)
        self.assertEqual(cols,['a'])
        self.assertAlmostEqual(pipe[0].statistics_[0],2.)
        self.assertAlmostEqual(a.mean(),0.)

    def test_bh_known_example(self):
        np.testing.assert_allclose(v2.bh([.01,.04,.03]),[.03,.04,.04])

    def test_real_results_and_lot_exclusion(self):
        pred=pd.read_csv(v2.OUT/'vm_oof.csv')
        self.assertFalse(pred.prediction.isna().any())
        self.assertEqual(pred.groupby(['feature_set','target','model']).wafer_id.nunique().min(),88)
        self.assertEqual(pred.groupby('fold').lot_number.nunique().max(),1)
        for row in pred.itertuples():
            self.assertNotIn(str(row.lot_number),row.training_lots.split('|'))
        phi=pd.read_csv(v2.OUT/'linear_shap.csv')
        grouped=phi.groupby('wafer_id')
        np.testing.assert_allclose(grouped.shap_value.sum()+grouped.base_value.first(),grouped.prediction.first(),atol=1e-8)

    def test_fdc_contribution_reconciliation(self):
        fdc=pd.read_csv(v2.OUT/'fdc.csv').set_index('wafer_id')
        c=pd.read_csv(v2.OUT/'fdc_contributions.csv').groupby('wafer_id').spe_contribution.sum()
        np.testing.assert_allclose(c,fdc.spe.reindex(c.index),rtol=1e-9,atol=1e-8)
        for row in fdc.itertuples():
            self.assertNotIn(str(row.lot_number),row.training_lots.split('|'))

    def test_sql_keys_and_reconciliation(self):
        with closing(sqlite3.connect(v2.OUT/'mes.sqlite')) as c:
            self.assertEqual(c.execute('PRAGMA foreign_key_check').fetchall(),[])
            self.assertEqual(c.execute('SELECT COUNT(*) FROM metrology').fetchone()[0],7832)
            self.assertEqual(c.execute('SELECT COUNT(*) FROM wafer_diagnostics').fetchone()[0],88)
            difference=c.execute('SELECT MAX(ABS(m.mean_q-q.mean_si_etch_um)) FROM (SELECT wafer_id,AVG(si_etch_um) mean_q FROM metrology GROUP BY wafer_id) m JOIN quality q USING(wafer_id)').fetchone()[0]
            self.assertLess(difference,1e-10)

    def test_doe_no_fabricated_response(self):
        plan=pd.read_csv(v2.OUT/'doe_plan.csv')
        self.assertEqual(len(plan),22)
        self.assertTrue(plan.response_si.isna().all())
        self.assertTrue(plan.rf_power_physical.isna().all())

if __name__=='__main__': unittest.main()
