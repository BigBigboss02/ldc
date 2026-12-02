"""Combine independent completed baseline jobs after copying to one result root."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev


def write(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('results/baselines'))
    p.add_argument('--ldc-summary', type=Path, help='Optional existing LDC summary.csv; verify protocol manually first')
    a = p.parse_args()
    records = [json.loads(p.read_text()) for p in sorted(a.output.glob('*/seed_*/run.json'))]
    if not records:
        raise SystemExit('No completed runs found.')
    ref = records[0]
    for r in records:
        for key in ('checkpoint_sha256','protocol','test_ids','upstream_commit','runner_sha256','torch','torchvision','numpy'):
            if r[key] != ref[key]:
                raise ValueError(f'Cannot combine runs with differing {key}')
    seen = set()
    for r in records:
        key = (r['method'],r['seed'])
        if key in seen:
            raise ValueError(f'Duplicate run: {key}')
        seen.add(key)
    runs = [{k:r[k] for k in ('method','seed','images','accuracy','last_segment_accuracy','setup_seconds','test_seconds','gpu')} for r in records]
    write(a.output/'runs.csv', runs)
    rows, per_corruption = [], []
    for method in sorted({r['method'] for r in records}):
        subset = [r for r in records if r['method']==method]
        vals = [r['accuracy'] for r in subset]
        complete = {r['seed'] for r in subset} == set(ref['protocol']['test_stream_seeds'])
        rows.append(dict(method=method, mean_test_accuracy=mean(vals),
                         sample_std_test_accuracy=stdev(vals) if len(vals)>1 else '',
                         mean_last_segment_accuracy=mean(r['last_segment_accuracy'] for r in subset),
                         number_of_runs=len(vals), all_seeds_completed=complete,
                         mean_test_seconds=mean(r['test_seconds'] for r in subset)))
        print(f'{method:10s} {mean(vals):.2%} ({len(vals)} runs; complete={complete})')
        grouped = {}
        for r in subset:
            path = a.output/method/f"seed_{r['seed']}"/'segments.csv'
            with path.open() as f:
                for seg in csv.DictReader(f):
                    grouped.setdefault((seg['corruption'], seg['severity']), []).append(float(seg['accuracy']))
        for (corruption,severity), v in grouped.items():
            per_corruption.append(dict(method=method,corruption=corruption,severity=severity,
                                       mean_accuracy=mean(v),std_accuracy=stdev(v) if len(v)>1 else '',runs=len(v)))
    write(a.output/'summary.csv', rows)
    write(a.output/'per_corruption.csv', per_corruption)
    if a.ldc_summary:
        # For an optional side-by-side table; does not assert cross-project equality.
        with a.ldc_summary.open() as f:
            ldc = list(csv.DictReader(f))
        fields = ('method','mean_test_accuracy','sample_std_test_accuracy','mean_last_segment_accuracy','number_of_runs')
        combined = [{**{k:r.get(k,'') for k in fields},'group':'baseline'} for r in rows]
        combined += [{**{k:r.get(k,'') for k in fields},'group':'LDC'} for r in ldc]
        write(a.output/'comparison.csv', combined)
        print('Verify the LDC manifest matches baseline protocol before using comparison.csv.')


if __name__ == '__main__':
    main()
