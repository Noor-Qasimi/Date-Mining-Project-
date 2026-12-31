"""Reproduce every result without changing the existing dataset."""
import os
import subprocess
import sys
from common import ROOT, MODELS

def run(path,*args):
    env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    subprocess.run([sys.executable,str(path),*args],cwd=path.parent,env=env,check=True)
if __name__=="__main__":
    for script in ["phase1.py","phase1_analysis.py","train_models.py"]:
        run(ROOT/script)
    for folder in MODELS.values():
        run(folder/"phase2.py","--test")
        run(folder/"phase2.py")
    run(ROOT/"evaluate_models.py")
    run(ROOT/"verify_project.py")
    run(ROOT/"stage2_analysis.py")
    run(ROOT/"stage34_analysis.py")
    run(ROOT/"stage5_analysis.py")
    run(ROOT/"make_report.py")
