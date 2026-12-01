"""Numerical comparison of a fresh run with the fixed reference results."""
import json
from pathlib import Path
import numpy as np

def same_json(a,b,tol,path):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),path
        for key in a:same_json(a[key],b[key],tol,path+'/'+key)
    elif isinstance(a,list):
        assert len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):same_json(x,y,tol,path+'/'+str(i))
    elif isinstance(a,float):
        assert np.isclose(a,b,rtol=tol,atol=tol,equal_nan=True),(path,a,b)
    else:assert a==b,(path,a,b)

def compare(reference,fresh):
    reference,fresh=Path(reference),Path(fresh);files=arrays=0;maximum=0.;exact=0
    for p in sorted(reference.glob('*.npz')):
        tol=1e-10 if p.name.startswith(('field_','dense_field_','validation_')) else 0.
        with np.load(p) as a,np.load(fresh/p.name) as b:
            assert set(a.files)==set(b.files),p.name
            for key in a.files:
                x,y=a[key],b[key];assert x.shape==y.shape,(p.name,key)
                if np.issubdtype(x.dtype,np.number) or x.dtype==bool:
                    assert np.allclose(x,y,rtol=tol,atol=tol,equal_nan=True),(p.name,key)
                    identical=np.array_equal(x,y,equal_nan=True)
                else:
                    identical=np.array_equal(x,y)
                    assert identical,(p.name,key)
                exact+=int(identical)
                if x.size and np.issubdtype(x.dtype,np.floating):
                    mask=np.isfinite(x)&np.isfinite(y)
                    if mask.any():maximum=max(maximum,float(np.max(np.abs(x[mask]-y[mask]))))
                arrays+=1
        files+=1
    for p in sorted(reference.glob('*.json')):
        if 'runtime' in p.name:continue
        tol=1e-10 if p.name.startswith(('field_','dense_field_','validation_','prefix_','bvalue_blocks')) else 0.
        same_json(json.loads(p.read_text()),json.loads((fresh/p.name).read_text()),tol,p.name);files+=1
    return dict(passed=True,compared_files=files,compared_arrays=arrays,
                exactly_equal_arrays=exact,maximum_absolute_array_difference=maximum,
                field_numeric_tolerance=1e-10,other_numeric_tolerance=0.)
