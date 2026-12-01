"""Independent checks for physical mapping, score inversion, and chronology."""
import json,sys,unittest
from pathlib import Path
import numpy as np
from scipy.stats import nbinom,beta
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from certificates import trace,upper_mean,risk,cp_upper
from revision_experiments import prepare_scores,scores
from catalogue_validation import gr_block,metrics
class RevisionChecks(unittest.TestCase):
 def test_gr_drift_bound(self):
  for a in [1.,1.5,2.]:
   for floor in [.8,1.2,1.6]:
    for nu in [.6/2048,.6/8192,1e-4]:
     following=np.linspace(floor,floor+1,1001);previous=following+nu
     delta=10**(-a*floor)*(-np.expm1(-a*np.log(10)*nu))
     increases=10**(-a*following)-10**(-a*previous)
     self.assertLessEqual(increases.max(),delta*(1+1e-10))
     self.assertAlmostEqual(increases[0],delta,places=14)
 def test_geometric_confidence_coverage(self):
  # Sum of n geometric excess bins has the negative-binomial distribution.
  n=12;s=np.arange(10000)
  low=np.where(s==0,0,beta.ppf(.025,np.maximum(s,1),n));high=beta.ppf(.975,s+1,n)
  for q in [.1,.4,.8,.95]:
   mass=nbinom.pmf(s,n,1-q)
   self.assertAlmostEqual(mass.sum(),1.,places=10)
   self.assertLessEqual(mass[(low>q)|(high<q)].sum(),.05+1e-10)
 def test_lookup_scores_against_direct_bounds(self):
  cfg=json.loads((ROOT/'config.json').read_text());pr=prepare_scores(cfg)
  rng=np.random.default_rng(314159);mag=rng.exponential(.3,(2,cfg['events']));y=(mag>=1.5).astype(int)
  result=scores(y,mag,cfg,pr)
  for row in range(2):
   tr=trace(y[row],2e-6)
   np.testing.assert_allclose(result[row,:,6],tr['risk'],rtol=1e-12,atol=1e-12)
   cs=np.r_[0,np.cumsum(y[row])]
   for j in [0,25,252]:
    t=pr['times'][j];w=min(t,512);k=cs[t]-cs[t-w]
    self.assertAlmostEqual(result[row,j,2],float(risk(cp_upper(k,w),0,10)),places=13)
 def test_dense_forecast_blocks_are_contiguous_and_forward(self):
  meta=json.loads((ROOT/'data/catalogue_metadata.json').read_text())
  for m in meta:
   arr=np.loadtxt(ROOT/m['file'],delimiter=',',skiprows=1)[:,1];arr=arr[arr>=m['Mc']-1e-10]
   t=np.arange(256,len(arr)-9,10)
   self.assertTrue(np.all(np.diff(t)==10))
   f=np.load(ROOT/'results'/('dense_field_'+m['id']+'.npz'))
   np.testing.assert_array_equal(t,f['time'])
   for a in [1,1.5,2]:
    expected=np.array([np.any(arr[i:i+10]>=m['Mc']+a-1e-10) for i in t])
    np.testing.assert_array_equal(expected,f[f'observed_a{a:g}'])
 def test_default_stride_is_unchanged(self):
  y=(np.arange(4096)%99==0).astype(int)
  a=trace(y);b=trace(y,checkpoint_stride=64)
  for k in a:np.testing.assert_array_equal(a[k],b[k])
 def test_proper_score_edge_cases(self):
  d=metrics(np.array([.2,.8]),np.array([0,1]))
  self.assertAlmostEqual(d['brier'],.04)
  self.assertAlmostEqual(d['log_loss'],-np.log(.8))
  self.assertEqual(d['clipped'],0)
  self.assertEqual(metrics(np.array([0.,1.]),np.array([1,0]))['clipped'],2)
if __name__=='__main__':unittest.main(verbosity=2)
