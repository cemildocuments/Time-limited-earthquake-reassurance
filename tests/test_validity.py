"""Independent numerical checks of mathematical and computational invariants."""
import itertools,sys,unittest,json
from pathlib import Path
import numpy as np
from scipy.stats import beta
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from certificates import THETA,risk,upper_mean,count_boundary
from simulations import prepare,evaluate,generate
class Validity(unittest.TestCase):
 def test_supermartingale_one_step(self):
  p=np.linspace(0,1,1001)[:,None];a=THETA[None,:];e=np.exp((1-np.exp(-a))*p)*(1-p+p*np.exp(-a))
  self.assertLessEqual(e.max(),1+2e-14)
 def test_exhaustive_dependent_coverage(self):
  y=np.array(list(itertools.product([0,1],repeat=12)));p=np.c_[np.full(len(y),.3),.3+.3*y[:,:-1]]
  mass=np.prod(np.where(y,p,1-p),axis=1);n=np.arange(1,13)
  bound=upper_mean(np.cumsum(y,axis=1),n,alpha=.2,n_starts=1,theta=np.array([1.]))
  fail=np.any(np.cumsum(p,axis=1)/n>bound+1e-12,axis=1)
  self.assertAlmostEqual(mass.sum(),1.,places=12)
  self.assertGreater(mass[fail].sum(),0.01)
  self.assertLessEqual(mass[fail].sum(),.2)
 def test_integer_boundary_matches_direct_formula(self):
  w=np.arange(256,8193,64)
  for d in [0,5e-7,2e-6,1e-5]:
   c=count_boundary(w,d)
   for shift in [0,1]:
    k=np.maximum(c+shift,0);u=upper_mean(k,w);q=u+d*(w-1)/2
    self.assertTrue(np.array_equal(risk(q,d,10)<=.1,k<=c))
 def test_age_adjusted_integer_boundary(self):
  w=np.arange(256,8193,64)
  for d in [0,5e-7,2e-6,1e-5]:
   for lag in [0,128,1024,2048,4096]:
    c=count_boundary(w,d,lag=lag)
    for shift in [0,1]:
     k=np.maximum(c+shift,0);q=upper_mean(k,w)+d*((w-1)/2+lag)
     self.assertTrue(np.array_equal(risk(q,d,10)<=.1,k<=c))
 def test_exact_binomial_inversion(self):
  cfg=json.loads((Path(__file__).resolve().parents[1]/'config.json').read_text());pr=prepare(cfg)
  times,starts,ages,valid,mats,*_=pr
  for row,col in zip(*np.where(valid)):
   if (row+col)%17:continue
   n=ages[row,col];b=mats['pointwise_scan'][row,col]
   for k in [max(0,b),max(0,b+1)]:
    cp=beta.ppf(.95,k+1,n-k) if k<n else 1
    self.assertEqual(cp<=pr[-1],k<=b)
 def test_future_product_for_dependent_marks(self):
  # Probability of no future exceedance is evaluated along its unique zero path.
  p0=.2;d=.03;h=5;zero=np.prod(1-p0-d*np.arange(1,h+1))
  total=0.
  for path in itertools.product([0,1],repeat=h):
   p=p0;mass=1
   for yy in path:
    p=min(1,p+d);mass*=p if yy else 1-p
    if yy:p=max(0,p-.07)
   if any(path):total+=mass
  self.assertAlmostEqual(total,1-zero,places=12)
  self.assertAlmostEqual(total,float(risk(p0,d,h)),places=12)
if __name__=='__main__':unittest.main(verbosity=2)
