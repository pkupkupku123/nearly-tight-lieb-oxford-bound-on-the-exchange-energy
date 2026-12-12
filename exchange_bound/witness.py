"""Read the paper's exact parameters without any run-history metadata."""
import gzip
import json
from pathlib import Path


def load(path):
    path = Path(path)
    raw = path.read_bytes()
    if path.suffix == '.gz':
        raw = gzip.decompress(raw)
    d = json.loads(raw)
    assert type(d['D']) is int and d['D'] >= 0
    assert len(d['w']) == len(d['v'])
    assert all(len(v) == d['D'] for v in d['v'])
    return d


def internal(d):
    """Map paper symbols to the exact verifier's working variables."""
    return dict(D=d['D'], beta=d['beta'],
                specs=[(d['beta'], m) for m in range(1, d['D']+1)],
                factors=[dict(weight=w, vector=v) for w, v in zip(d['w'], d['v'])],
                coordinate_scale=d['x_scale'], edges=d['x'],
                g_scale=d['g_scale'], g_values=d['g'],
                tail_bound=d['M0'], integral=d['J_over_2pi'],
                claimed_constant=d['C_upper'])


def save(path, d):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(d, separators=(',', ':')) + '\n').encode()
    if path.suffix == '.gz':
        raw = gzip.compress(raw, compresslevel=9, mtime=0)
    path.write_bytes(raw)
