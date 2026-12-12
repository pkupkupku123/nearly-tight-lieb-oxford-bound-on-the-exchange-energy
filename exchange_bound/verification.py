"""Checks of the exact witness and resumable continuous verification."""
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path
from .exact import accelerated, control, gap


def initialize():
    assert __debug__, 'Assertions are required; do not run Python with -O.'
    accelerated.enable()
    control.gap_lower = gap.bound


def check(path):
    initialize()
    d, beta, terms, M0, moments, h, intercepts, slopes, digest = control.prepared(str(path))
    return dict(status='PASS_EXACT_WITNESS_CHECK', D=d['D'],
                C_upper=d['claimed_constant'], J_over_2pi=d['integral'],
                intervals=len(d['edges'])-1)


def check_table(root):
    root = Path(root)
    with (root/'Table_I.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    assert [int(r['D']) for r in rows] == [0, 1, 2, 4, 8, 16, 32, 64, 128]
    cache = {}
    for row in rows:
        path = root/row['result']
        if path not in cache:
            cache[path] = check(path)
        report = cache[path]
        D = int(row['D'])
        assert report['D'] == (0 if D == 1 else D)
        C = Fraction(report['C_upper'])
        assert C == Fraction(row['C_upper'])
        rounded = -((-C.numerator*100000)//C.denominator)
        assert Fraction(row['C_Table_I']) == Fraction(rounded, 100000)
        print(json.dumps(dict(report, D=D, C_Table_I=row['C_Table_I'])), flush=True)


def verify(path, output, workers=1, chunk=16, start=0, stop=None):
    """Certify all rectangles, or an explicitly labelled subset of row intervals."""
    initialize()
    path = str(Path(path).resolve())
    prepared = control.prepared(path)
    n = len(prepared[0]['edges'])-1
    stop = n if stop is None else stop
    assert workers >= 1 and chunk >= 1 and 0 <= start < stop <= n
    output = Path(output)
    folder = output.with_suffix('.ranges')
    folder.mkdir(parents=True, exist_ok=True)
    # Reuse a range only when both its result data and verification code match.
    code = hashlib.sha256()
    for source in sorted(Path(__file__).parent.rglob('*.py')):
        code.update(source.relative_to(Path(__file__).parent).as_posix().encode())
        code.update(source.read_bytes())
    code_hash = code.hexdigest()
    tasks, reports = [], []
    for lo in range(start, stop, chunk):
        hi = min(stop, lo+chunk)
        target = folder/f'rows_{lo}_{hi}.json'
        cached = json.loads(target.read_text()) if target.exists() else None
        if (cached and cached.get('status') == 'PASS_RANGE'
                and cached.get('certificate_sha256') == prepared[-1]
                and cached.get('code_sha256') == code_hash
                and cached.get('start') == lo and cached.get('stop') == hi):
            reports.append(cached)
        else:
            tasks.append((path, lo, hi))

    def record(report):
        report['code_sha256'] = code_hash
        reports.append(report)
        target = folder/f"rows_{report['start']}_{report['stop']}.json"
        target.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        print(json.dumps(report), flush=True)

    if workers == 1:
        for task in tasks:
            record(control.verify_range(task))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
            for future in as_completed([pool.submit(control.verify_range, task) for task in tasks]):
                record(future.result())
    cursor = start
    for report in sorted(reports, key=lambda r:r['start']):
        assert report['start'] == cursor and report['status'] == 'PASS_RANGE'
        assert report['certificate_sha256'] == prepared[-1]
        assert report['code_sha256'] == code_hash
        cursor = report['stop']
    assert cursor == stop
    report = dict(status=('PASS_CONTINUOUS_EXACT_VERIFICATION' if start == 0 and stop == n
                          else 'PASS_PARTIAL_DOMAIN'), D=prepared[0]['D'],
                  C_upper=prepared[0]['claimed_constant'], start=start, stop=stop, intervals=n,
                  certificate_sha256=prepared[-1], code_sha256=code_hash,
                  blocks=sum(r['blocks'] for r in reports),
                  leaves=sum(r['leaves'] for r in reports),
                  subdivisions=sum(r['subdivisions'] for r in reports))
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report), flush=True)
    return report
