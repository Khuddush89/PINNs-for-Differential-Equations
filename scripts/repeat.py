"""Repeat one experiment without changing archived figures or measurements."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("program", help="e.g. chapter03/pinn_ode.py")
rel = Path(parser.parse_args().program)
available = {f.relative_to(ROOT/"python_codes") for f in (ROOT/"python_codes").glob("*/*.py")
             if f.name not in ("verify_text_numbers.py","make_figures.py")}
if rel not in available:
    parser.error("Select an experiment under chapter01 to chapter07 or appendixA.")
out = ROOT/"reruns"
out.mkdir(exist_ok=True)
here = Path(tempfile.mkdtemp(prefix=rel.stem+"_",dir=out))
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
started_utc = datetime.now(timezone.utc).isoformat()
sources = here/"sources"/"python_codes"
shutil.copytree(ROOT/"python_codes",sources,
                ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
source_hashes = {p.relative_to(sources).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(sources.rglob("*")) if p.is_file()}
(here/"source_manifest.json").write_text(json.dumps(source_hashes,indent=2)+"\n")
ref = ROOT/"numerical_results"/rel.with_suffix(".txt")
reference = here/"reference.txt"
if ref.is_file():
    shutil.copyfile(ref,reference)
with (here/"versions.txt").open("wb") as f:
    subprocess.run([sys.executable, str(ROOT/"scripts/print_versions.py")],
                   stdout=f,env=env,check=True)
with tempfile.TemporaryDirectory() as d:
    work = Path(d)
    shutil.copytree(sources,work/"python_codes")
    shutil.copytree(ROOT/"numerical_results",work/"numerical_results")
    inputs = work/"numerical_results"
    input_hashes = {p.relative_to(inputs).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(inputs.rglob("*")) if p.is_file()}
    (here/"input_manifest.json").write_text(json.dumps(input_hashes,indent=2)+"\n")
    (work/"figures"/rel.parent).mkdir(parents=True)
    script = work/"python_codes"/rel
    start = time.perf_counter()
    with (here/"stdout.txt").open("wb") as f, (here/"stderr.txt").open("wb") as e:
        run = subprocess.run([sys.executable,script.name],cwd=script.parent,
                             stdout=f,stderr=e,env=env)
    elapsed = time.perf_counter()-start
    for p in (work/"numerical_results"/rel.parent).glob("*"):
        original_hash = input_hashes.get(p.relative_to(inputs).as_posix())
        if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()!=original_hash:
            shutil.copyfile(p,here/p.name)
result = {"program":rel.as_posix(),"run_utc":started_utc,
          "finished_utc":datetime.now(timezone.utc).isoformat(),
          "sha256":source_hashes[rel.as_posix()],
          "source_manifest":"source_manifest.json","input_manifest":"input_manifest.json",
          "command":[Path(sys.executable).name,rel.name],
          "working_directory":("python_codes"/rel.parent).as_posix(),
          "thread_settings":{k:env[k] for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")},
          "return_code":run.returncode,"seconds":round(elapsed,3),"stdout_match":None}
if reference.is_file():
    result["reference_sha256"] = hashlib.sha256(reference.read_bytes()).hexdigest()
    if run.returncode==0:
        result["stdout_match"] = (here/"stdout.txt").read_bytes().strip()==reference.read_bytes().strip()
(here/"run.json").write_text(json.dumps(result,indent=2)+"\n")
print(here,result)
sys.exit(run.returncode)
