"""Metadata only. Use once after the exclusive m01 marker and archive fetch."""
import csv
import hashlib
import json
import platform
import re
import signal
import tarfile
import time
from pathlib import Path


start = time.monotonic()
signal.alarm(12)
out = Path(__file__).parent
data = Path('data/20261219-alpha/m01')
commit = '6a558cd5852503e66df9ac7fdac2f3a7f4ed5f12'
seed = '2026121901'
if not (out / 'STARTED').is_file() or any(data.glob('*.csv')) or (out / 'summary.json').exists():
    raise SystemExit('Missing metadata reservation or existing outputs')
(out / 'building').touch(exist_ok=False)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def write(name, rows):
    path = data / (name + '.csv')
    with path.open('x', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return {'path': str(path), 'rows': len(rows), 'sha256': sha(path.read_bytes())}


source = Path('docs/research/resting_eeg/pilot_reference_v1/qc.csv')
fields = ['id', 'path', 'run', 'condition', 'bytes', 'edf_sha256']
with source.open() as f:
    d = [{k: row[k] for k in fields} for row in csv.DictReader(f)]
subjects = {f'S{i:03}' for i in range(1, 110)}
assert len(d) == 218 and {(r['id'], r['run'], r['condition']) for r in d} == {
    (s, run, cond) for s in subjects for run, cond in [('R01', 'EO'), ('R02', 'EC')]
}
assert sum(int(r['bytes']) for r in d) == 278050848
digests = {r['edf_sha256'] for r in d}
assert len(digests) == len(d) and all(re.fullmatch('[a-f0-9]{64}', h) for h in digests)
assert all(r['path'] == f"{r['id']}/{r['id']}{r['run']}.edf" for r in d)

archive = data / 'tree.tar.gz'
with tarfile.open(archive, 'r:gz') as tree:
    assert tree.pax_headers['comment'] == commit
    files = {}
    for member in tree:
        if member.isdir():
            continue
        root, _, path = member.name.partition('/')
        assert root == 'ds005385-' + commit and path not in files
        files[path] = member

    def metadata(path):
        assert path.endswith(('.tsv', '.json')) and files[path].isreg()
        return tree.extractfile(files[path]).read().decode('utf-8-sig')

    info = json.loads(metadata('dataset_description.json'))
    assert info['DatasetDOI'].endswith('ds005385.v1.0.3') and info['License'] == 'CC0'
    participants = csv.DictReader(metadata('participants.tsv').splitlines(), delimiter='\t')
    ids = [row['participant_id'] for row in participants]
    assert len(set(ids)) == len(ids) == 608 and subjects.isdisjoint(ids)
    assert all(re.fullmatch('sub-[a-zA-Z0-9]+', s) for s in ids)
    edfs = {}
    for path, member in files.items():
        if not path.endswith('.edf'):
            continue
        assert member.issym() and path.split('/')[0] in ids
        match = re.fullmatch(r'SHA256E-s(\d+)--([a-f0-9]{64})\.edf', Path(member.linkname).name)
        assert match and match[2] not in digests
        digests.add(match[2])
        edfs[path] = (int(match[1]), match[2])

    pairs = {}
    for s in ids:
        records = []
        for task, condition in [('EyesOpen', 'EO'), ('EyesClosed', 'EC')]:
            base = f'{s}/ses-1/eeg/{s}_ses-1_task-{task}_acq-pre_'
            path = base + 'eeg.edf'
            size, digest = edfs[path]
            meta = json.loads(metadata(base + 'eeg.json'))
            channels = list(csv.DictReader(metadata(base + 'channels.tsv').splitlines(), delimiter='\t'))
            names = [c['name'] for c in channels]
            assert meta['EEGChannelCount'] == len(set(names)) == len(names) == 64
            assert all((c['type'], c['units']) == ('EEG', 'µV') for c in channels)
            assert meta['SamplingFrequency'] == 1000 and meta['EEGReference'] == 'FCz'
            assert meta['RecordingType'] == 'continuous' and meta['TaskName'] == 'RestingState'
            assert (names.index('O1'), names.index('O2')) == (28, 30)
            duration = meta['RecordingDuration']
            records.append(dict(id=s, path=path, condition=condition, bytes=size, edf_sha256=digest,
                                seconds=duration, fs=1000, channels=' '.join(names)))
        pairs[s] = records
    assert {r['path'] for pair in pairs.values() for r in pair} == {
        p for p in edfs if '/ses-1/' in p and '_acq-pre_' in p
    }

order = sorted(pairs, key=lambda s: sha((seed + '|' + s).encode()))
roles = {s: 'R' if i < 64 else 'T' if i < 144 else 'unused' for i, s in enumerate(order)}
assert len({s for s in order if roles[s] == 'R'}) == 64
assert len({s for s in order if roles[s] == 'T'}) == 80
manifests = {'D': write('D', d), 'roles': write('roles', [dict(id=s, role=roles[s]) for s in order])}
for role in ('R', 'T'):
    rows = [r for s in order if roles[s] == role for r in pairs[s]]
    durations = [r['seconds'] for r in rows]
    manifests[role] = dict(write(role, rows), seconds_min=min(durations), seconds_max=max(durations),
                           full_bytes=sum(r['bytes'] for r in rows))

# The HTTP probe uses only the first unassigned person's EO path.
probe = pairs[order[144]][0]
with (data / 'head.txt').open('x') as f:
    print('url = "https://s3.amazonaws.com/openneuro.org/ds005385/' + probe['path'] + '"', file=f)
summary = dict(
    run='m01', version=1, python=platform.python_version(), script_sha256=sha(Path(__file__).read_bytes()),
    command='rtk proxy python3 -B research/cycles/20261219-alpha/runs/m01/manifests.py',
    D_source=str(source), D_version='EEGMMIDB 1.0.0', D_columns=fields,
    archive=str(archive), archive_sha256=sha(archive.read_bytes()), archive_bytes=archive.stat().st_size,
    commit=commit, DOI=info['DatasetDOI'], BIDS=info['BIDSVersion'], license=info['License'],
    raw_bytes_read=0, EDF_headers_read=0, seed=seed, ordering='sha256(UTF8(seed + "|" + sub-ID)) ascending',
    paired=len(order), unused=len(order)-144, ses2_ids=len({p.split('/')[0] for p in edfs if '/ses-2/' in p}),
    participant_columns=participants.fieldnames, physical_identity_and_family_links='unknown',
    unique_annex_SHA256E=len(edfs), exact_duplicate_EDF_hashes=0, exact_ID_overlap=0,
    scope='ses-1, acq-pre, EyesOpen and EyesClosed', QC_exclusions=0, EDF_checksums_verified_against_raw=False,
    channels=64, O1_O2_indices_zero_based=[28, 30], sample_rate_Hz=1000, units='µV', reference='FCz',
    manifests=manifests, build_seconds=time.monotonic()-start)
with (out / 'summary.json').open('x') as f:
    print(json.dumps(summary, ensure_ascii=False, indent=2), file=f)
