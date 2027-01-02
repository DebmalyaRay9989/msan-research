"""Group-disjoint cross-fitting for fixed ordinal policies."""
from html import escape
import numpy as np
from . import _inputs, fit_candidate, summarize
from .report import _groups


def _intervals(delta, group, repeats, rng):
    sizes = np.bincount(group)
    sums = np.zeros((len(sizes), 2))
    np.add.at(sums, group, delta)
    draws = np.empty((repeats, 2))
    for i in range(repeats):
        ix = rng.integers(len(sizes), size=len(sizes))
        draws[i] = sums[ix].sum(axis=0) / sizes[ix].sum()
    bounds = np.quantile(draws, [.025, .975], axis=0)
    return {name: dict(estimate=float(delta[:, j].mean()), interval95=bounds[:, j].tolist())
            for j, name in enumerate(['accuracy_gain', 'mae_reduction'])}


def grouped_evaluate(logits, labels, gradients, groups, *, folds=5, mode=5,
                     repeats=2000, seed=7001) -> dict:
    """Cross-fit offsets by group. Bootstrap paired fixed out-of-fold predictions."""
    x, y, g = _inputs(logits, labels, gradients)
    if isinstance(groups, (str, bytes)):
        raise ValueError("Expected a sequence of group IDs")
    ids = list(groups)
    unique = sorted(_groups(ids, len(y)))
    if type(folds) is not int or not 2 <= folds <= len(unique):
        raise ValueError("Use 2 through the number of distinct groups for folds")
    if type(repeats) is not int or not 100 <= repeats <= 100000:
        raise ValueError("Use 100 to 100000 resamples")
    if type(seed) is not int or seed < 0:
        raise ValueError("Use a nonnegative integer seed")
    lookup = {v: i for i, v in enumerate(unique)}
    group = np.array([lookup[str(v).strip().casefold()] for v in ids])
    split_rng, boot_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    fold_id = (split_rng.permutation(len(unique)) % folds)[group]
    adjusted = np.empty_like(x)
    details = []
    for i in range(folds):
        test = fold_id == i
        train = ~test
        t = fit_candidate(x[train], y[train], g[train], mode)
        # Never reorder or repair a policy that crosses thresholds on held-out data.
        summary = summarize(x[test], y[test], g[test], t)
        adjusted[test] = x[test] + t
        details.append(dict(fold=i+1, groups=len(np.unique(group[test])), **summary))
    base = summarize(x, y, g)
    pooled = summarize(adjusted, y, g)
    del pooled['offsets']
    a = 1 + (x > 0).sum(axis=1)
    b = 1 + (adjusted > 0).sum(axis=1)
    delta = np.column_stack([(b == y).astype(float)-(a == y), abs(a-y)-abs(b-y)])
    return dict(rows=len(y), groups=len(unique), mode=mode, seed=seed, repeats=repeats,
                folds=details, baseline=base, adjusted=pooled,
                paired=_intervals(delta, group, repeats, boot_rng),
                scope="Group bootstrap conditional on fixed out-of-fold predictions. "
                      "Excludes refitting uncertainty. Few groups may give unstable intervals.")


def render_html(result: dict) -> str:
    """Produce offline aggregate HTML without individual observations."""
    r = result
    a, b = r['baseline'], r['adjusted']
    def row(*cells):
        return '<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in cells)+'</tr>'
    metrics = row('Accuracy',f"{a['accuracy']:.2%}",f"{b['accuracy']:.2%}")
    metrics += row('Mean absolute error',round(a['mae'],5),round(b['mae'],5))
    for radius,u,v in zip(a['radii'],a['correct_above_rate'],b['correct_above_rate']):
        metrics += row(f'Correct, margin > {radius}',f'{u:.2%}',f'{v:.2%}')
    paired = ''.join(row(k.replace('_',' ').capitalize(),round(v['estimate'],5),
                         ' to '.join(f'{n:.5f}' for n in v['interval95']))
                     for k,v in r['paired'].items())
    folds = ''.join(row(f['fold'],f['groups'],f['rows'],f"{f['accuracy']:.2%}",
                        f"{f['mae']:.4f}") for f in r['folds'])
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>M-SAN | Grouped evaluation</title>
<style>body{{font:16px/1.55 system-ui;color:#193849;max-width:820px;margin:4% auto;padding:16px}}
h2{{font-size:1.2em;margin-top:2em}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
td,th{{padding:8px 4px;text-align:right;border-bottom:1px solid #ccdce1}}
th{{background:#115854;color:white}}td:first-child,th:first-child{{text-align:left}}
p{{overflow-wrap:anywhere}}tr:nth-child(even){{background:#f1f7f6}}</style>
<h1>M-SAN · Grouped evaluation</h1>
<p>{int(r['rows'])} rows · {int(r['groups'])} groups · Mode {int(r['mode'])} · Seed {int(r['seed'])}</p>
<table><tr><th>All held-out rows</th><th>Baseline</th><th>Adjusted</th></tr>{metrics}</table>
<h2>Paired differences</h2><p>Positive values favor adjustment. Accuracy differences are proportions.</p>
<table><tr><th>Measure</th><th>Estimate</th><th>95% percentile interval</th></tr>{paired}</table>
<p>{int(r['repeats'])} resamples. {escape(r['scope'])}</p>
<h2>Held-out folds after adjustment</h2>
<table><tr><th>Fold</th><th>Groups</th><th>Rows</th><th>Accuracy</th><th>MAE</th></tr>{folds}</table>
<p>Each group is evaluated once. Local margins do not establish global robustness.</p>
<p>Input SHA256 {escape(str(r.get('sha256','unavailable')))}</p></html>"""
