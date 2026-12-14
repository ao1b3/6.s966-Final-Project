"""Checks, sample-efficiency experiment, figures and tables. Usage: python run.py [--quick]"""
import argparse
import csv
import math
import os
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from convNd import convNd
from ttt import (GCNN, Group, GroupConv, accuracy, has_line, invariance_error, make_dataset, mlp,
                 n_params, orbit_keys, play_random_games, show_board, train, win_lines)

N, D = 3, 3
HIDDEN_GCNN, HIDDEN_MLP = 12, 163  # 31,442 vs 31,624 parameters
MODELS = ['MLP', 'MLP + augmentation', 'G-CNN']
STEPS = {'MLP': 60000, 'MLP + augmentation': 60000, 'G-CNN': 12000}  # MLP steps are cheap: give them 5x
LRS = [1e-3, 3e-3, 1e-2]
TUNE_SIZE, TUNE_SEED = 1600, 100  # learning rate per model: best validation accuracy here
SIZES = [100, 200, 400, 800, 1600, 3200, 6400]
SEEDS = [0, 1, 2]
WORKERS = 2
COLORS = {'MLP': '#257de0', 'MLP + augmentation': '#f47230', 'G-CNN': '#00b894'}


def log(f, *msg):
    line = ' '.join(str(m) for m in msg)
    print(line, flush=True)
    f.write(line + '\n')


# ---------------------------------------------------------------- checks
def ref_conv(x, w, b, pad):
    """Independent N-d cross-correlation (stride 1) with unfold + einsum."""
    nd = x.dim() - 2
    x = F.pad(x, [pad] * (2 * nd))
    for i in range(nd):
        x = x.unfold(2 + i, w.shape[2 + i], 1)
    s, k = 'defghij'[:nd], 'DEFGHIJ'[:nd]
    return torch.einsum(f'nc{s}{k},oc{k}->no{s}', x, w) + b.view(1, -1, *[1] * nd)


def convnd_error(nd, k, pad):
    m = convNd(2, 3, nd, k, 1, pad)
    w, b = torch.randn(3, 2, *[k] * nd), torch.randn(3)
    with torch.no_grad():
        m.bias.copy_(b)
        for i, layer in enumerate(m.conv_layers):
            for j, sub in enumerate(layer.conv_layers if isinstance(layer, convNd) else [layer]):
                sub.weight.copy_(w[:, :, i, j] if isinstance(layer, convNd) else w[:, :, i])
        x = torch.randn(2, 2, *[5] * nd)
        y = m(x)
        if nd in (2, 3):
            ref = (nn.Conv2d if nd == 2 else nn.Conv3d)(2, 3, k, padding=pad)
            ref.weight.copy_(w)
            ref.bias.copy_(b)
            return f'torch Conv{nd}d', (y - ref(x)).abs().max().item()
        return 'unfold reference', (y - ref_conv(x, w, b, pad)).abs().max().item()


def run_checks(f):
    log(f, '## Winning lines: count vs ((n+2)^d - n^d)/2')
    for n, d in [(3, 2), (3, 3), (4, 3), (3, 4), (4, 4)]:
        lines = win_lines(n, d)
        distinct = len({frozenset(l) for l in lines.tolist()})
        log(f, f'n={n} d={d}: {len(lines)} lines, {distinct} distinct, formula {((n + 2) ** d - n ** d) // 2}')

    log(f, '\n## Group B_d')
    for d in (2, 3, 4):
        g = Group(3, d)
        t = g.table
        full = torch.arange(len(g))
        latin = bool((t.sort(0).values == full[:, None]).all() and (t.sort(1).values == full).all())
        assoc = all(bool((t[t[a]] == t[a][t]).all()) for a in range(len(g)))  # (ab)c == a(bc)
        lines = {frozenset(l) for l in win_lines(3, d).tolist()}
        keeps = all({frozenset(g.cell_perm[e][l].tolist()) for l in map(list, lines)} == lines
                    for e in range(len(g)))
        log(f, f'd={d}: order {len(g)} (2^d d! = {2 ** d * math.factorial(d)}), '
               f'Cayley table is a Latin square: {latin}, associative: {assoc}, '
               f'every element maps lines to lines: {keeps}')

    log(f, '\n## convNd vs reference (random input, max abs error)')
    torch.manual_seed(0)
    for nd, k, pad in [(2, 3, 1), (3, 3, 1), (3, 3, 0), (3, 2, 0), (4, 3, 1), (5, 3, 1)]:
        ref, err = convnd_error(nd, k, pad)
        log(f, f'{nd}-D kernel {k} padding {pad}: vs {ref}: {err:.1e}')

    log(f, '\n## Old label: winner of a finished random game (notebook definition, correct win check)')
    boards, won = play_random_games(N, D, 2000, np.random.default_rng(1))
    draws = int(((np.abs(boards).sum(1) == N ** D) & ~won).sum())
    final = boards[won]
    rule = np.where(final.sum(1) == 1, 1, -1)  # X moved last iff X has one more piece
    truth = np.where((final[:, win_lines(N, D)].sum(-1) == N).any(1), 1, -1)
    log(f, f'{len(final)} wins, {draws} draws in 2000 games; '
           f'"who won" from the piece count alone: accuracy {(rule == truth).mean():.3f}')


def equivariance_report(f, model, x, group, name):
    """Max error over all group elements for each layer and for the logits."""
    model.eval()
    with torch.no_grad():
        flat = x.flatten(1)
        gxs = [flat[:, group.cell_perm[g]].view_as(x) for g in range(len(group))]
        errs = []
        feats = [x] + [None] * len(model.convs)
        for i, conv in enumerate(model.convs):
            feats[i + 1] = conv(feats[i] if i == 0 else F.relu(feats[i]))
        for g in range(len(group)):
            y = gxs[g]
            per_layer = []
            for i, conv in enumerate(model.convs):
                y = conv(y if i == 0 else F.relu(y))
                per_layer.append((y - group.act_regular(feats[i + 1], g)).abs().max().item())
            errs.append(per_layer)
        errs = np.array(errs)
        scale = [feats[i + 1].abs().max().item() for i in range(len(model.convs))]
        inv = invariance_error(model, x, group)
        fast = (model(x) - feats[-1].flatten(2).mean(-1)).abs().max().item()
    for i in range(len(model.convs)):
        log(f, f'{name}: layer {i + 1} max |f(gx) - g.f(x)| over {len(group)} elements: '
               f'{errs[:, i].max():.1e} (feature scale {scale[i]:.1e})')
    log(f, f'{name}: logits max |f(gx) - f(x)| over {len(group)} elements: {inv.max():.1e}; '
           f'pooled fast path vs explicit mean: {fast:.1e}')
    return inv


# ---------------------------------------------------------------- experiment
_data, _group = None, None


def setup():
    global _data, _group
    torch.set_num_threads(1)  # faster than 2 threads on a shared CPU; the ops are small
    _group = Group(N, D)
    _data = make_dataset(N, D, games=30000, n_test=2000, n_val=1000, seed=0)


def subset(size, seed):
    x, y = _data['pool']
    pick = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))[:size]
    return x[pick], y[pick]


def make_model(name, seed):
    torch.manual_seed(seed)
    return GCNN(_group, HIDDEN_GCNN) if name == 'G-CNN' else mlp(N ** D, HIDDEN_MLP)


def fit(job):
    name, size, seed, lr, steps = job
    t0 = time.time()
    model = make_model(name, seed)
    val = train(model, subset(size, seed), _data['val'], steps, lr, seed,
                augment=_group if 'augmentation' in name else None, eval_every=max(steps // 100, 10))
    row = dict(model=name, size=size, seed=seed, lr=lr, steps=steps, params=n_params(model),
               val_acc=round(val, 4), test_acc=round(accuracy(model, *_data['test']), 4))
    print(f'{name}, N={size}, seed {seed}, lr {lr}: val {val:.3f} test {row["test_acc"]:.3f} '
          f'({time.time() - t0:.0f}s)', flush=True)
    return row, model.state_dict()


def count_rule(train_xy, test_xy):
    """Majority label per piece count, fitted on train."""
    pieces = lambda x: x.abs().flatten(1).sum(1).long()
    (xt, yt), (xs, ys) = train_xy, test_xy
    vote = {k: int(yt[pieces(xt) == k].float().mean() > 0.5) for k in pieces(xt).unique().tolist()}
    major = int(yt.float().mean() > 0.5)
    pred = torch.tensor([vote.get(k, major) for k in pieces(xs).tolist()])
    return (pred == ys).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='smoke test: 2 sizes, 1 seed, 1/20 of the steps')
    args = ap.parse_args()
    sizes, seeds, steps = SIZES, SEEDS, STEPS
    if args.quick:
        sizes, seeds, steps = SIZES[:3:2], SEEDS[:1], {m: s // 20 for m, s in STEPS.items()}
    os.makedirs('figures', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    setup()
    f = open('results/checks.txt', 'w')
    run_checks(f)

    log(f, '\n## Data (3^3 board, label 1 = position has a completed line)')
    for k, (x, y) in _data.items():
        log(f, f'{k}: {len(y)} positions, {y.float().mean():.3f} positive')
    xs = torch.cat([x for x, _ in _data.values()]).flatten(1)
    ys = torch.cat([y for _, y in _data.values()]).numpy().astype(bool)
    lines = win_lines(N, D)
    keys = orbit_keys(xs.numpy().astype(np.int8), _group)
    sums = xs.numpy()[:, lines].sum(-1)
    diff = (xs == 1).sum(1) - (xs == -1).sum(1)
    log(f, f'label equals an independent line check: {bool((has_line(xs.numpy(), lines) == ys).all())}; '
           f'#X - #O in {{0, 1}}: {bool(((diff == 0) | (diff == 1)).all())}; '
           f'no board with lines for both players: {bool(~((sums == N).any(1) & (sums == -N).any(1)).any())}; '
           f'boards sharing an orbit (within or across splits): {len(keys) - len(np.unique(keys))}')
    f.flush()

    with ProcessPoolExecutor(WORKERS, multiprocessing.get_context('spawn'), initializer=setup) as pool:
        jobs = [(m, TUNE_SIZE, TUNE_SEED, lr, steps[m]) for m in MODELS for lr in LRS]
        tuned = [r for r, _ in pool.map(fit, jobs)]
        lr_of = {m: max((r for r in tuned if r['model'] == m), key=lambda r: r['val_acc'])['lr'] for m in MODELS}
        log(f, f'\n## Learning rate per model (best validation accuracy at N={TUNE_SIZE}, seed {TUNE_SEED})')
        log(f, ', '.join(f'{m}: {lr_of[m]}' for m in MODELS))
        jobs = [(m, s, seed, lr_of[m], steps[m]) for s in sizes for seed in seeds for m in MODELS]
        results = list(pool.map(fit, jobs))

    rows = [dict(r, stage='lr search') for r in tuned]
    for size in sizes:
        for seed in seeds:
            tr = subset(size, seed)
            major = int(tr[1].float().mean() > 0.5)
            base = dict(size=size, seed=seed, lr='', steps=0, params=0, val_acc='', stage='main')
            rows.append(dict(base, model='Majority class', test_acc=round((_data['test'][1] == major).float().mean().item(), 4)))
            rows.append(dict(base, model='Piece-count rule', test_acc=round(count_rule(tr, _data['test']), 4)))
    rows += [dict(r, stage='main') for r, _ in results]
    trained = {}
    for (r, state) in results:
        if r['size'] == sizes[-1] and r['seed'] == seeds[0]:
            trained[r['model']] = make_model(r['model'], 0)
            trained[r['model']].load_state_dict(state)
            trained[r['model']].eval()
    with open('results/runs.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['stage', 'model', 'size', 'seed', 'lr', 'steps', 'params', 'val_acc', 'test_acc'])
        w.writeheader()
        w.writerows(rows)
    write_table(rows, sizes, seeds, lr_of)
    plot_curve(rows, sizes, seeds)

    log(f, '\n## Equivariance / invariance on 500 test boards, all group elements')
    x = _data['test'][0][:500]
    torch.manual_seed(0)
    equivariance_report(f, GCNN(_group, HIDDEN_GCNN), x, _group, 'G-CNN untrained')
    inv = {'G-CNN': equivariance_report(f, trained['G-CNN'], x, _group, f'G-CNN trained (N={sizes[-1]})')}
    for m in MODELS[:2]:
        inv[m] = invariance_error(trained[m], x, _group)
        log(f, f'{m} trained (N={sizes[-1]}): logits max |f(gx) - f(x)|: {inv[m].max():.1e}')
    for m in MODELS:
        with torch.no_grad():
            preds = torch.stack([trained[m](x.flatten(1)[:, _group.cell_perm[g]].view_as(x)).argmax(1)
                                 for g in range(len(_group))])
        log(f, f'{m}: share of boards with the same prediction on all {len(_group)} group images: '
               f'{(preds == preds[0]).all(0).float().mean():.3f}')
    plot_invariance(inv)
    write_examples(trained, _data['test'], _group, sizes[-1])
    readout_rank(f)
    f.close()


def readout_rank(f):
    """Final group conv + global mean is linear in its kernel. Its rank bounds the free parameters."""
    conv = GroupConv(_group, 1, 1, N)
    eye = torch.eye(conv.kernel.numel())
    w = torch.stack([(e.view_as(conv.kernel).flatten(2)[:, :, conv.index].sum(2).view(-1, N ** D) @ conv.mask.T)
                     .flatten() for e in eye])
    rank = torch.linalg.matrix_rank(w).item()
    total = HIDDEN_GCNN * N ** D + HIDDEN_GCNN + 2 * HIDDEN_GCNN * rank + 2
    log(f, '\n## Free parameters of the G-CNN function')
    log(f, f'final layer: rank {rank} per channel pair (of {conv.kernel.numel()} weights); '
           f'whole G-CNN: at most {total} free parameters (of {HIDDEN_GCNN * N ** D + HIDDEN_GCNN + 2 * HIDDEN_GCNN * conv.kernel.numel() + 2} weights)')


def stats(rows, model, size):
    a = [r['test_acc'] for r in rows if r['model'] == model and r['size'] == size and r['stage'] == 'main']
    return 100 * np.mean(a), 100 * np.std(a)


def write_table(rows, sizes, seeds, lr_of):
    names = ['Majority class', 'Piece-count rule'] + MODELS
    params = {m: next(r['params'] for r in rows if r['model'] == m) for m in names}
    out = [f'Test accuracy (%), mean ± std over {len(seeds)} seeds. 2,000 test positions.\n',
           '| Model | Params | LR | ' + ' | '.join(f'N={s}' for s in sizes) + ' |',
           '|---|---:|---:|' + '---:|' * len(sizes)]
    for m in names:
        cells = ' | '.join('{:.1f} ± {:.1f}'.format(*stats(rows, m, s)) for s in sizes)
        out.append(f'| {m} | {params[m]:,} | {lr_of.get(m, "")} | {cells} |')
    out += ['', 'Seeds with test accuracy ≥ 99% (training often either finds the lines or does not):\n',
            '| Model | ' + ' | '.join(f'N={s}' for s in sizes) + ' |', '|---|' + '---:|' * len(sizes)]
    for m in MODELS:
        solved = [sum(r['test_acc'] >= 0.99 for r in rows if r['model'] == m and r['size'] == s and r['stage'] == 'main')
                  for s in sizes]
        out.append(f'| {m} | ' + ' | '.join(f'{k}/{len(seeds)}' for k in solved) + ' |')
    text = '\n'.join(out) + '\n'
    print(text)
    open('results/table.md', 'w').write(text)


def plot_curve(rows, sizes, seeds):
    fig, ax = plt.subplots(figsize=(6, 3.8), dpi=110)
    for m in MODELS:
        mu, sd = np.array([stats(rows, m, s) for s in sizes]).T
        ax.plot(sizes, mu, 'o-', color=COLORS[m], lw=2, ms=5, label=m)
        ax.fill_between(sizes, mu - sd, mu + sd, color=COLORS[m], alpha=0.15, lw=0)
        seed_pts = [(r['size'], 100 * r['test_acc']) for r in rows if r['model'] == m and r['stage'] == 'main']
        ax.scatter(*zip(*seed_pts), s=12, color=COLORS[m], alpha=0.6, lw=0)
    ax.axhline(np.mean([stats(rows, 'Majority class', s)[0] for s in sizes]), color='#666666', ls='--', lw=1,
               label='Majority class')
    ax.set_xscale('log')
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.minorticks_off()
    ax.set_xlabel('Training positions (one per symmetry orbit)')
    ax.set_ylabel('Test accuracy (%)')
    ax.set_title(f'3x3x3 "has a completed line": mean ± std, dots = {len(seeds)} single seeds', fontsize=10)
    ax.grid(alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc='center right')
    fig.tight_layout()
    fig.savefig('figures/sample_efficiency.png')


def plot_invariance(inv):
    fig, ax = plt.subplots(figsize=(6, 2.8), dpi=110)
    for m in MODELS:
        ax.plot(range(len(inv[m])), inv[m].clamp_min(1e-9), 'o', color=COLORS[m], ms=4, label=m)
    ax.set_yscale('log')
    ax.set_xlabel(f'Group element index ({len(inv["G-CNN"])} elements of B_3)')
    ax.set_ylabel('max |f(gx) - f(x)|')
    ax.set_title('Logit change under each symmetry (trained models, 500 test boards)', fontsize=10)
    ax.grid(alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig('figures/invariance.png')


def write_examples(models, test, group, size):
    x, y = test
    with torch.no_grad():
        probs = {m: torch.softmax(models[m](x), 1)[:, 1] for m in MODELS}
    picks = [int((y == 1).nonzero()[0]), int((y == 0).nonzero()[0])]
    # a board where the augmented MLP changes its answer under some group element, if any
    with torch.no_grad():
        for i in range(len(x)):
            imgs = x[i].flatten()[group.cell_perm].view(len(group), 1, *x.shape[2:])
            if models['MLP + augmentation'](imgs).argmax(1).unique().numel() > 1:
                picks.append(i)
                break
    out = [f'Models trained on N={size} positions, seed 0. P = predicted probability of "has a line".\n']
    for i in picks:
        imgs = x[i].flatten()[group.cell_perm].view(len(group), 1, *x.shape[2:])
        with torch.no_grad():
            pg = {m: torch.softmax(models[m](imgs), 1)[:, 1] for m in MODELS}
        g = int(pg['MLP + augmentation'].sub(probs['MLP + augmentation'][i]).abs().argmax())
        perm, flips = group.elements[g]
        out.append(f'Test board {i}, true label {int(y[i])} ({"line" if y[i] else "no line"}). '
                   f'Slices 0, 1, 2 of the first axis, left to right.')
        out.append(show_board(x[i]))
        out += [f'  {m}: P = {probs[m][i]:.3f}' for m in MODELS]
        out.append(f'Same board after group element g = (axis order {perm}, flips {tuple(int(v) for v in flips)}):')
        out.append(show_board(imgs[g]))
        out += [f'  {m}: P = {pg[m][g]:.3f}' for m in MODELS]
        out.append('')
    text = '\n'.join(out)
    print(text)
    open('results/examples.txt', 'w').write(text)


if __name__ == '__main__':
    main()
