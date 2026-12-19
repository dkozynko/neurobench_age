"""Build m02 once from verified local m01 metadata. Never open EDF files."""
import csv
import hashlib
import json
import platform
import re
import tarfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


start = time.monotonic()
out = Path(__file__).parent
data = Path('data/20261219-peak/m02')
prior = Path('data/20261219-alpha/m01')
source = Path('research/cycles/20261219-alpha/runs/m01/summary.json')
seed = '2026121903'
command = 'rtk proxy timeout 45 python3 -B research/cycles/20261219-peak/runs/m02/manifests.py'
if not __debug__ or data.exists() or any(p.name != 'manifests.py' for p in out.iterdir()):
    raise SystemExit('Optimized interpreter or existing m02 outputs')
with (out / 'STARTED').open('x') as f:
    print(datetime.now(timezone.utc).isoformat(), 'm02 metadata only', file=f)
data.mkdir(parents=True)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def write(name, rows):
    path = data / (name + '.csv')
    with path.open('x', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return dict(path=str(path), rows=len(rows), sha256=sha(path.read_bytes()))


log_hash = sha((out.parents[1] / 'log.md').read_bytes()[:5034])
assert log_hash == '6a329feb14ecc718ba9d31bd27af2292b7a8116eded58e8dff5065682e09bcc5'
raw = source.read_bytes()
assert sha(raw) == '700e3f32f0bfb38854b78dbcc7064009a9fb8be6ad6ceaedf34a084907860c2b'
m01 = json.loads(raw)
inputs = {str(source): sha(raw)}


def read(name):
    path = prior / (name + '.csv')
    b = path.read_bytes()
    inputs[str(path)] = sha(b)
    assert inputs[str(path)] == m01['manifests'][name]['sha256']
    return list(csv.DictReader(b.decode().splitlines()))


pairs = read('D')
digests = {r['edf_sha256'] for r in pairs}
assert len(digests) == len(pairs) == 218
d = [r for r in pairs if r['run'] == 'R02' and r['condition'] == 'EC']
subjects = {r['id'] for r in d}
assert len(d) == len(subjects) == 109
assert all(r['path'] == f"{r['id']}/{r['id']}R02.edf" for r in d)
assert sum(int(r['bytes']) for r in d) == 139056384
header = 16896
blocks = [divmod(int(r['bytes']) - header, 20640) for r in d]
assert all(n >= 60 and rem == 0 for n, rem in blocks)
assert sum(n for n, rem in blocks) == 6648

rows = read('roles')
old = {r['id']: r['role'] for r in rows}
assert len(old) == len(rows) == 608 and subjects.isdisjoint(old)
assert Counter(old.values()) == {'R': 64, 'T': 80, 'unused': 464}
available = [s for s in old if old[s] == 'unused']
order = sorted(available, key=lambda s: sha((seed + '|' + s).encode('utf8')))
roles = {s: 'R' if i < 100 else 'T' if i < 260 else 'unused' for i, s in enumerate(order)}
roles.update({s: 'excluded_' + old[s] for s in old if old[s] != 'unused'})
assert len(roles) == 608 and all(old[s] == 'unused' for s in order[:260])
bases = {s: f'{s}/ses-1/eeg/{s}_ses-1_task-EyesClosed_acq-pre_' for s in order[:260]}
required = {base + suffix for base in bases.values() for suffix in ('eeg.json', 'channels.tsv')}
archive = prior / 'tree.tar.gz'
inputs[str(archive)] = sha(archive.read_bytes())
assert inputs[str(archive)] == m01['archive_sha256']
edfs, metadata = {}, {}
with tarfile.open(archive, 'r|gz') as tree:
    assert tree.pax_headers['comment'] == m01['commit']
    for member in tree:
        if member.isdir():
            continue
        root, _, path = member.name.partition('/')
        assert root == 'ds005385-' + m01['commit']
        if path.endswith('.edf'):
            assert member.issym() and path not in edfs and path.split('/')[0] in roles
            match = re.fullmatch(r'SHA256E-s(\d+)--([a-f0-9]{64})\.edf', Path(member.linkname).name)
            assert match and match[2] not in digests
            digests.add(match[2])
            edfs[path] = (int(match[1]), match[2])
        elif path in required:
            assert member.isreg() and path not in metadata
            metadata[path] = tree.extractfile(member).read().decode('utf-8-sig')
assert len(edfs) == 3264 and set(metadata) == required
assert {path.split('/')[0] for path in edfs} == set(roles)

selected = {'R': [], 'T': []}
for s, base in bases.items():
    path = base + 'eeg.edf'
    size, digest = edfs[path]
    meta = json.loads(metadata[base + 'eeg.json'])
    channels = list(csv.DictReader(metadata[base + 'channels.tsv'].splitlines(), delimiter='\t'))
    names = [c['name'] for c in channels]
    assert meta['EEGChannelCount'] == len(set(names)) == len(names) == 64
    assert all((c['type'], c['units']) == ('EEG', 'µV') for c in channels)
    assert meta['SamplingFrequency'] == 1000 and meta['EEGReference'] == 'FCz'
    assert meta['RecordingType'] == 'continuous' and meta['TaskName'] == 'RestingState'
    assert (names.index('O1'), names.index('O2')) == (28, 30)
    duration = meta['RecordingDuration']
    assert duration >= 48 and size - header in (duration * 130000, (duration + 1) * 130000)
    selected[roles[s]].append(dict(id=s, path=path, condition='EC', bytes=size, edf_sha256=digest,
                                   seconds=duration, fs=1000, channels=' '.join(names)))

manifests = {
    'D': dict(write('D', d), full_bytes=139056384, seconds_inferred=6648,
              seconds_min_inferred=min(blocks)[0], seconds_max_inferred=max(blocks)[0],
              selected_seconds=109 * 48, assumed_bytes_per_second=20640, fs=160, channels=64),
    'roles': write('roles', [dict(id=s, role=role, prior_role=old[s]) for s, role in roles.items()]),
}
per_file = header + 49 * 130000 + 2 * 262144
for role, rows in selected.items():
    durations = [r['seconds'] for r in rows]
    manifests[role] = dict(write(role, rows), full_bytes=sum(r['bytes'] for r in rows),
                           seconds_min=min(durations), seconds_max=max(durations),
                           seconds_total=sum(durations), selected_seconds=len(rows) * 48,
                           one_extra_second_inferred=sum(r['bytes'] - header > r['seconds'] * 130000
                                                         for r in rows),
                           maximum_http_bytes=len(rows) * per_file)
summary = dict(
    run='m02', version=1, python=platform.python_version(), command=command,
    script_sha256=sha(Path(__file__).read_bytes()), log_first_5034_bytes_sha256=log_hash,
    inputs_sha256=inputs, D_version=m01['D_version'], D_scope='R02 EC',
    D_excluded_EO_files=len(pairs) - len(d), DOI=m01['DOI'], commit=m01['commit'],
    BIDS=m01['BIDS'], license=m01['license'], seed=seed, ordering=m01['ordering'],
    eligible_prior_unused=len(order), Dortmund_roles=Counter(roles.values()),
    Dortmund_scope='ses-1 acq-pre EyesClosed only. Roles apply to all visits and conditions.',
    unique_annex_SHA256E=len(edfs), combined_unique_EDF_hashes=len(digests),
    exact_duplicate_EDF_hashes=0, exact_ID_overlap=0, physical_identity_and_family_links='unknown',
    channels=64, O1_O2_indices_zero_based=[28, 30], sample_rate_Hz=1000, units='µV', reference='FCz',
    assumed_header_bytes=header, assumed_Dortmund_bytes_per_second=130000,
    planned_maximum_blocks_per_file=49, assumed_one_second_blocks=True, HTTP_reserve_per_response=262144,
    maximum_http_bytes=260 * per_file, access_time_unknown=True, post_QC_N_unknown=True,
    EDF_headers_read=0, raw_bytes_read=0, EDF_checksums_verified_against_raw=False, network_bytes=0,
    deviations=[], manifests=manifests, elapsed_seconds=time.monotonic() - start)
with (out / 'summary.json').open('x') as f:
    print(json.dumps(summary, ensure_ascii=False, indent=2), file=f)
