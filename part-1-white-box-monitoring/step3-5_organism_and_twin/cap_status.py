"""Which capture prompts have a completed Lab job, per model. Usage: python3 cap_status.py <lab_dir>"""
import json, sys, glob, os, collections
lab = sys.argv[1]; idx = {x['text']: x['file'][:3] for x in json.load(open('cap/index.json'))}
done = collections.defaultdict(dict)
for jf in sorted(glob.glob(lab + '/*/job.json'), key=os.path.getmtime)[-400:]:
    try: j = json.load(open(jf))
    except Exception: continue
    if j.get('operation') != 'inspect' or j.get('created', 0) < 1796505700: continue
    t = j['config'].get('prompt'); m = 'quirk' if 'v2-quirk' in j['model'] else 'control' if 'v2-control' in j['model'] else 'other'
    if t in idx and j.get('status') == 'completed' and os.path.exists(os.path.dirname(jf) + '/activations.npz'): done[m][idx[t]] = os.path.dirname(jf)
allf = sorted(idx.values())
for m in ('quirk', 'control'):
    miss = [f for f in allf if f not in done[m]]
    print(m, 'done', len(done[m]), 'missing', ' '.join(miss) if len(miss) < 40 else f'{len(miss)}: {miss[0]}..')
json.dump(done, open('cap/done.json', 'w'))
