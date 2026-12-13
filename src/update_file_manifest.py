"""List repository files and verify their stored checksums."""
import argparse
import csv
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'docs/file_manifest.csv'
csv.field_size_limit(100_000_000)


def files():
    result = subprocess.run(['git', 'ls-files', '-co', '--exclude-standard', '-z'],
                            cwd=ROOT, capture_output=True, check=True)
    return sorted({p for p in result.stdout.decode('utf-8').split('\0')
                   if p and p != 'docs/file_manifest.csv' and (ROOT / p).is_file()})


def describe(name):
    p = ROOT / name
    rows = ''
    if p.suffix.lower() == '.csv':
        with p.open(encoding='utf-8-sig', newline='') as stream:
            rows = max(0, sum(1 for _ in csv.reader(stream)) - 1)
    rq = next((x.split('_')[0] for x in p.parts if x.startswith(('rq0_', 'rq1_', 'rq2_', 'rq3_'))), 'shared')
    role = name.split('/')[0] if '/' in name else 'root'
    return dict(path=name, rq=rq, role=role, format=p.suffix.lstrip('.'),
                data_rows=rows, bytes=p.stat().st_size,
                sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    records = [describe(name) for name in files()]
    if args.check:
        with MANIFEST.open(encoding='utf-8', newline='') as stream:
            saved = list(csv.DictReader(stream))
        expected = [{k: str(v) for k, v in r.items()} for r in records]
        assert saved == expected, 'Manifest is outdated; run src/update_file_manifest.py'
        print(f'Verified {len(records)} files and checksums.')
    else:
        with MANIFEST.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        print(f'Wrote {len(records)} file records; the manifest excludes itself.')


if __name__ == '__main__':
    main()
