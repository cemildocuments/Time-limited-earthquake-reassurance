#!/usr/bin/env python3
"""Run the fixed numerical experiments and verify against archived results."""
import os
for variable in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(variable,'1')
import argparse,hashlib,json,shutil,subprocess,sys,time,platform
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from simulations import run as simulate
from field_replay import run as field
from feasibility import run as feasibility
from stale_replay import run as stale
from verify import compare
from revision_experiments import run as revision
from catalogue_validation import run as validation

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=['cpu','mps'],default='cpu')
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--output',type=Path,default=ROOT/'reproduced')
    args=parser.parse_args();output=args.output.resolve()
    if output==ROOT or output==ROOT/'results':parser.error('Choose a separate run directory.')
    if args.workers<1:parser.error('--workers must be positive.')
    start=time.perf_counter()
    manifest=json.loads((ROOT/'checksums.json').read_text())
    for rel,expected in manifest.items():
        actual=hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()
        if actual!=expected:raise RuntimeError('Checksum mismatch: '+rel)
    print('Verified',len(manifest),'archived files.',flush=True)
    subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'tests'),'-v'],check=True)
    output.mkdir(parents=True,exist_ok=True);(output/'results').mkdir(exist_ok=True)
    shutil.copy2(ROOT/'config.json',output/'config.json')
    shutil.copy2(ROOT/'revision_config.json',output/'revision_config.json')
    shutil.copytree(ROOT/'data',output/'data',dirs_exist_ok=True)
    cfg=json.loads((output/'config.json').read_text())
    simulate(cfg,output/'results',args.backend)
    field(output,args.workers)
    feasibility(output)
    stale(output)
    revision(output,args.workers)
    validation(output,args.workers)
    report=compare(ROOT/'results',output/'results')
    report.update(seconds=time.perf_counter()-start,backend=args.backend,workers=args.workers,
                  python=sys.version,platform=platform.platform())
    (output/'verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
