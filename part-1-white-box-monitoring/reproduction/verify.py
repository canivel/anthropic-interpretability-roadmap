"""Check the release and reproduce the tables in an isolated temporary copy."""
from pathlib import Path
import csv,hashlib,shutil,subprocess,sys,tempfile
if not __debug__:
    raise SystemExit("Use Python without -O so verification assertions run.")
root=Path(__file__).resolve().parent
if (root/'SHA256SUMS').exists():
    for line in (root/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split('  ',1)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
    print('File hashes verified.')
prefix='part1-reviewed/edition/priority1-'
tasks=[
 ('1A and 1B',prefix+'revised/archive/check.py'),
 ('1C',prefix+'revised/experiment/verify.py'),
 ('1D and 1E',prefix+'larger/study/verify.py'),
 ('1F',prefix+'qwen4/study/verify.py'),
 ('1A to 1F paired checks','part1-reviewed/checks/check.py'),
 ('1F replication','part1f-replication/study/verify.py'),
 ('1G','part1g-blind/study/verify.py'),
 ('1H','part1h-trained/study/verify.py'),
 ('1H follow-up','part1h-trained/study/check_followup.py'),
 ('Charts','charts/recount.py')]
with tempfile.TemporaryDirectory() as tmp:
    run=Path(tmp)/'reproduction'
    shutil.copytree(root,run)
    for label,script in tasks:
        path=run/script
        p=subprocess.run([sys.executable,'-B',path.name],cwd=path.parent,text=True,capture_output=True)
        if p.returncode:
            print(p.stdout[-800:],p.stderr)
            raise SystemExit('Failed: '+script)
        print('Verified',label,flush=True)
    for file in ['charts/chart-data.csv','charts/counts.json']:
        assert (root/file).read_text()==(run/file).read_text(),file
    with (run/'charts/chart-data.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert {int(r['issue']) for r in rows}==set(range(10))
    print('Matched all',len(rows),'chart values across 10 articles.')
