"""Resting EEG reference audit v1.0. Requires NumPy >= 1.24.

Run with no arguments to reproduce the purely synthetic design checks.
For real data, follow the accompanying brief. This module does not read EDFs
or download data. All covariance matrices must use CHANNELS in this order.
The test risk uses hidden channels for scoring. C deliberately also uses
unavailable channels as a counterfactual input. Never deploy C.
"""
from __future__ import annotations

import numpy as np

CHANNELS = tuple("""FC5 FC3 FC1 FCz FC2 FC4 FC6 C5 C3 C1 Cz C2 C4 C6
CP5 CP3 CP1 CPz CP2 CP4 CP6 Fp1 Fpz Fp2 AF7 AF3 AFz AF4 AF8
F7 F5 F3 F1 Fz F2 F4 F6 F8 FT7 FT8 T7 T8 T9 T10 TP7 TP8
P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2 Iz""".split())
# PhysioNet map: https://archive.physionet.org/physiobank/database/eegmmidb/64_channel_sharbrough.pdf
LAYOUTS = tuple(tuple(CHANNELS.index(c) for c in s.split()) for s in
                ("Fp1 Fp2 F7 F8", "F3 F4 P3 P4"))  # F, X
H = [i for i in range(64) if i not in LAYOUTS[0]+LAYOUTS[1]]
I = np.eye(64)
T = I[H] - I[H].mean(axis=0)
HELMERT = np.array([[1., -1., 0.], [1., 1., -2.]]) / np.sqrt([[2.], [6.]])
IDS = tuple(f"S{k:03d}" for k in range(1, 110))
ORDER = np.random.Generator(np.random.PCG64(20261219)).permutation(IDS).tolist()
TRAIN = tuple(sorted(ORDER[:36]))
TEST = tuple(sorted(ORDER[36:]))
N_BOOT = 19999
TAIL = 0.05 / (2 * 8)  # simultaneous family, main and conditional diagnostic


def operators(layout, j, diagnostic=False):
    """Three separate linear input maps. j is the one omitted contact."""
    visible = [i for i in layout if i != j]
    mv = I[visible].mean(0)
    a = HELMERT @ I[visible]
    b = np.vstack((a, I[j] - mv))
    mean = I[H].mean(0) if diagnostic else I.mean(0)
    c = np.vstack((a, mean - mv))
    return a, b, c


def _normalized(cov):
    c = np.asarray(cov, dtype=np.float64)
    if c.ndim != 4 or c.shape[1:] != (2, 64, 64) or len(c) < 1:
        raise ValueError("Expected (people, 2 runs, 64, 64)")
    if not np.isfinite(c).all() or not np.allclose(c, c.swapaxes(-1,-2), atol=0, rtol=1e-10):
        raise ValueError("Invalid covariance matrices")
    ev = np.linalg.eigvalsh(c)
    if np.any(ev[...,0] < -1e-10 * ev[...,-1]):
        raise ValueError("Covariance is not positive semidefinite")
    energy = np.einsum("ab,...ba->...", T.T @ T, c)
    if np.any(energy <= 0):
        raise ValueError("Zero target energy")
    return c / energy[...,None,None]


def fit(train_cov, diagnostic=False):
    """Fit 2 layouts x 4 omissions x 3 maps, using only training covariances.

    Training target energy defines weights. The test target is never supplied
    here. The output maps have shape (2,4,3,56,64).
    """
    s = _normalized(train_cov).mean(axis=(0, 1))
    out = []
    for layout in LAYOUTS:
        for j in layout:
            for a in operators(layout, j, diagnostic):
                gram = a @ s @ a.T
                if np.linalg.matrix_rank(gram) != len(a):
                    raise ValueError("Rank-deficient training input")
                w = np.linalg.solve(gram, a @ s @ T.T)
                out.append(w.T @ a)
    return np.array(out).reshape(2, 4, 3, 56, 64)


def score(predictors, test_cov):
    """Per-person normalized MSE, then layout F/X and arm A/B/C.

    For a fixed fitted map D, loss=tr[(D-T) S (D-T)^T] / tr[T S T^T].
    The denominator is for scoring only, never used to set test predictions.
    """
    s = _normalized(test_cov).mean(axis=1)
    err = predictors - T
    grams = (err.swapaxes(-1,-2) @ err).mean(axis=1)
    return np.einsum("labc,ncb->nla", grams, s)


def gaps(r):
    a, b, c = np.moveaxis(r, -1, 0)
    return np.column_stack((a[:,0]-b[:,0], b[:,0]-c[:,0],
                            a[:,1]-c[:,1], c[:,1]-b[:,1]))


def summarize(r):
    """Approximate simultaneous paired percentile bounds, conditional on train."""
    d = gaps(r)
    if len(d) < 2 or not np.isfinite(d).all() or np.any(d.std(axis=0) == 0):
        raise ValueError("Insufficient independent test variation")
    rng = np.random.Generator(np.random.PCG64(20261220))
    idx = rng.integers(0, len(d), (N_BOOT, len(d)))
    lo, hi = np.quantile(d[idx].mean(axis=1), [TAIL, 1-TAIL], axis=0, method="linear")
    est = d.mean(axis=0)
    return dict(mean_risk_FX_ABC=r.mean(axis=0).tolist(), gaps=est.tolist(),
                lower=lo.tolist(), upper=hi.tolist(), theta=float(est.min()),
                L=float(lo.min()), U=float(hi.min()))


def evaluate(eligible):
    """After frozen QC only. eligible maps each retained ID to (2,64,64).

    The caller must enforce protocol checks on EDF quality, names, duplicates
    and provenance. Do not retry with a different split or model.
    """
    if set(eligible) - set(IDS):
        raise ValueError("Unexpected participant ID")
    tr, te = ([s for s in ids if s in eligible] for ids in (TRAIN, TEST))
    result = dict(train_ids=tr, test_ids=te, decision="inconclusive")
    if len(tr) < 2 or len(te) < 2:
        return {**result, "reason":"Insufficient independent participants"}
    train, test = ([eligible[s] for s in ids] for ids in (tr, te))
    for diagnostic, key in [(False, "primary"), (True, "diagnostic_H")]:
        try:
            model = fit(train, diagnostic)
            summary = summarize(score(model, test))
        except (ValueError, np.linalg.LinAlgError) as e:
            return {**result, "reason":str(e)}
        result[key] = summary
        if summary["U"] <= 0:
            return {**result, "decision":"defer"}
        if summary["L"] <= 0:
            return result
    return {**result, "decision":"continue"}


def synthetic_cov(length=2., noise=.25, hidden_shift=0., focal=None):
    """Illustrative planar grid, not measured head coordinates or EEG.
    Optional focal=(y, variance) adds a smooth rank-one perturbation.
    """
    coords = np.zeros((64,2))
    rows = [
        (-4,[22,23,24],[-1,0,1]),(-3,[25,26,27,28,29],[-3,-2,0,2,3]),
        (-2,range(30,39),range(-4,5)),(-1,[39,*range(1,8),40],range(-4,5)),
        (0,[43,41,*range(8,15),42,44],range(-5,6)),
        (1,[45,*range(15,22),46],range(-4,5)),(2,range(47,56),range(-4,5)),
        (3,range(56,61),[-3,-2,0,2,3]),(4,range(61,64),[-1,0,1]),(5,[64],[0])]
    for y, ids, xs in rows:
        for i,x in zip(ids,xs,strict=True):
            coords[i-1] = (x,y)
    assert len(np.unique(coords, axis=0)) == 64
    d2 = ((coords[:,None,:]-coords[None,:,:])**2).sum(-1)
    h = np.zeros(64)
    h[H] = 1
    s = np.exp(-d2/(2*length**2)) + noise*I + hidden_shift*np.outer(h,h)
    if focal is not None:
        y, variance = focal
        g = np.exp(-((coords-[0,y])**2).sum(1)/(2*1.5**2))
        s += variance*np.outer(g,g)
    return s


def synthetic_risk(s, diagnostic=False):
    """Population best linear risk for the specified covariance, no subjects."""
    c = np.array([[s,s]])
    r = score(fit(c, diagnostic), c)
    return r[0], float(gaps(r).min())


def verify():
    rng = np.random.default_rng(42)
    assert len(set(CHANNELS)) == 64 and len(H) == 56
    assert len(TRAIN) == 36 and len(TEST) == 73 and not set(TRAIN) & set(TEST)
    x = rng.normal(size=(64,1000))
    x2 = x.copy()
    x2[H] += rng.normal(size=1000)
    np.testing.assert_allclose(T@x2, T@x, atol=1e-12)
    for layout in LAYOUTS:
        for j in layout:
            v = [k for k in layout if k != j]
            a,b,c = operators(layout,j)
            for op in (a,b,c):
                np.testing.assert_allclose(op@(x+np.sin(np.arange(1000))),op@x,atol=1e-12)
            for op in (a,b):
                np.testing.assert_allclose(op@x2, op@x, atol=1e-12)
            assert not np.allclose(c@x2,c@x)
            q = x[v]-x.mean(0)
            np.testing.assert_allclose(a@x,HELMERT@q,atol=1e-12)
            np.testing.assert_allclose(c[-1]@x,-q.mean(0),atol=1e-12)
            np.testing.assert_allclose(T@c[-1],0,atol=1e-12)
    # Verify covariance scoring against direct raw predictions on separate data.
    train = np.array([[synthetic_cov(),synthetic_cov(noise=1)]])
    pred = fit(train)
    test = np.array([[x@x.T,x2@x2.T]])
    direct = np.mean([((pred@z-T@z)**2).sum((-1,-2))/((T@z)**2).sum()
                      for z in (x,x2)],axis=0).mean(axis=1)
    np.testing.assert_allclose(direct,score(pred,test)[0],atol=1e-12)
    passed = 0
    for noise in (0.,.25,1.):
        for length in (.5,1.,1.5,2.,3.,4.,6.,8.):
            passed += synthetic_risk(synthetic_cov(length,noise))[1] > 0
    print("SYNTHETIC ONLY. Positive margins in smooth grid:",passed,"/ 24")
    for shift in (0,.25,1,4,16):
        r,theta = synthetic_risk(synthetic_cov(hidden_shift=shift))
        print("hidden variance",shift,"F / X rows, A B C columns",r.round(6),
              "theta",round(theta,6))
    assert synthetic_risk(synthetic_cov())[1] > 0
    assert synthetic_risk(synthetic_cov(hidden_shift=1))[1] < 0
    print("Base synthetic diagnostic margin:",synthetic_risk(synthetic_cov(),True)[1])
    for y in (-4,4):
        print("Focal perturbation at y =",y, "margins",
              [round(synthetic_risk(synthetic_cov(focal=(y,v)))[1],6)
               for v in (.25,1,4,16)])


if __name__ == "__main__":
    verify()
