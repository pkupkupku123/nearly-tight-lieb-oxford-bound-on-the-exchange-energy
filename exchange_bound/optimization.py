"""PSD column generation with complete-grid separation and spectral recompression."""
import json
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from threadpoolctl import threadpool_limits
from .columns import KernelColumns
from .grid import nodes_for, basis
from .laguerre import laguerre_vector, rational_raw_vector
from .linear_program import WarmLP
from .witness import load


def normalized(vectors):
    vectors = np.asarray(vectors, dtype=float)
    return vectors/np.linalg.norm(vectors, axis=1)[:, None]


def optimize(D, output, grid=360, rounds=40, workers=1, seed=7102, warm_start=None, beta=4):
    assert D >= 0 and grid >= 2 and rounds >= 0 and workers >= 1
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    nodes = nodes_for(grid)
    N = len(nodes)
    ii, jj = np.triu_indices(N)
    a, b = nodes[ii], nodes[jj]
    scale = np.minimum(nodes**3, 1)
    ca, cb = scale[ii]/b**3, scale[jj]/a**3
    norm = np.maximum(ca, cb)
    rr = np.arange(len(a))
    H = coo_matrix((-np.r_[ca/norm, cb/norm], (np.r_[rr, rr], np.r_[ii, jj])),
                   shape=(len(a), N)).tocsr()
    dx = np.diff(nodes)
    cost = (np.r_[dx*(2*nodes[:-1]+nodes[1:])/6, 0]
            + np.r_[0, dx*(nodes[:-1]+2*nodes[1:])/6])*scale/nodes**3
    rhs = -2*(1-a-b)/norm
    B, pairs = basis(a, b, D, output.with_suffix('.basis.dat'), workers, beta)
    rng = np.random.default_rng(seed)
    vectors = np.eye(D)
    if warm_start and D:
        witness = load(warm_start)
        if witness['D'] > D or Fraction(witness['beta']) != beta:
            raise ValueError('Warm start must use the same beta and dimension at most D')
        extra = [np.pad(laguerre_vector(v), (0, D-len(v)))
                 for w, v in zip(witness['w'], witness['v']) if Fraction(w) > 0]
        extra = [v for v in extra if np.linalg.norm(v) > 0]
        if extra:
            vectors = normalized(np.vstack([vectors, extra]))

    def columns(v):
        return KernelColumns(B, pairs, a, b, norm, v)

    lp = WarmLP(H, columns(vectors), rhs, cost, ii, jj)
    best = float('inf')
    for iteration in range(rounds+1):
        with threadpool_limits(limits=8):
            x, dual, violation, steps = lp.solve()
            weights = x[N:]
            C = float((27*np.pi*(cost@x[:N])/2)**(1/3))
            ids = np.flatnonzero(dual > 1e-12)
            entries = (dual[ids]*(2/norm[ids]))@B[ids]
        S = np.zeros((D, D))
        for value, (i, j) in zip(entries, pairs):
            S[i,j] = S[j,i] = value
        eigenvalues, eigenvectors = np.linalg.eigh(S)
        keep = weights > 1e-12
        V, W = vectors[keep], weights[keep]
        M = (V.T*W)@V
        print(json.dumps(dict(iteration=iteration, C_grid=C,
                              max_constraint_violation=violation,
                              min_dual_eigenvalue=float(eigenvalues[0]) if D else 0)), flush=True)
        if C < best:
            best = C
            candidate = dict(status='NUMERICAL_CANDIDATE', D=D, beta=beta,
                             w=[format(w, '.17g') for w in W],
                             v=[rational_raw_vector(v) for v in V],
                             x=nodes.tolist(), g=(x[:N]*scale/nodes**3).tolist(),
                             C_grid=C, max_constraint_violation=violation)
            output.write_text(json.dumps(candidate, indent=2)+'\n', encoding='utf-8')
        if iteration == rounds or D == 0:
            break
        negative = np.flatnonzero(eigenvalues < -1e-7)
        add = [eigenvectors[:, j] for j in negative[:24]]
        me, mv = np.linalg.eigh(M)
        P = (mv*np.sqrt(np.maximum(me, 1e-10)))@mv.T
        pe, pv = np.linalg.eigh(P@S@P)
        for j in np.flatnonzero(pe < -1e-9)[:12]:
            v = P@pv[:, j]
            v /= np.linalg.norm(v)
            if v@S@v < -1e-10:
                add.append(v)
        if len(negative):
            sub = eigenvectors[:, negative[:32]]
            for _ in range(8):
                v = sub@rng.standard_normal(sub.shape[1])
                add.append(v/np.linalg.norm(v))
        if iteration % 10 == 0:
            top = np.argsort(me)[-min(64, D):]
            add.extend(mv[:, top].T)
            sigma = (.02, .08, .25)[(iteration//10) % 3]
            add.extend(normalized(mv[:, top].T + sigma*rng.standard_normal((len(top), D))/np.sqrt(D)))
        if not add:
            break
        lp.prune_rows(dual, x)
        vectors = vectors[lp.prune(weights)]
        add = normalized(add)
        if iteration % 5 == 0:
            vectors = normalized(np.vstack([np.eye(D), mv.T, add]))
            active = np.flatnonzero((dual > 1e-9) | (ii == jj))
            lp = WarmLP(H, columns(vectors), rhs, cost, ii, jj, initial=active)
        else:
            lp.append(columns(add))
            vectors = np.vstack([vectors, add])
    return candidate
