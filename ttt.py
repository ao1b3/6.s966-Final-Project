"""n^d tic-tac-toe: game rules, hyperoctahedral group B_d, data, models, training."""
import copy
import itertools

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- game rules
def win_lines(n, d):
    """All winning lines as flat cell indices, shape [((n+2)^d - n^d) / 2, n]."""
    lines = []
    for v in itertools.product((1, 0, -1), repeat=d):
        nonzero = [x for x in v if x]
        if not nonzero or nonzero[0] != 1:  # v and -v give the same line
            continue
        free = [i for i in range(d) if v[i] == 0]
        for c in itertools.product(range(n), repeat=len(free)):
            fixed = dict(zip(free, c))
            cells = [[fixed[i] if v[i] == 0 else (t if v[i] == 1 else n - 1 - t)
                      for i in range(d)] for t in range(n)]
            lines.append(np.ravel_multi_index(np.array(cells).T, (n,) * d))
    return np.array(lines)


def has_line(boards, lines):
    """boards: [B, n^d] with +1 (X), -1 (O), 0 (empty). True where any player owns a full line."""
    return (np.abs(boards[:, lines].sum(-1)) == lines.shape[1]).any(-1)


def play_random_games(n, d, games, rng):
    """Uniform random play, X first, stop at the first completed line or a full board.
    Returns every position after each move and whether it contains a line."""
    lines = win_lines(n, d)
    through = [lines[(lines == c).any(1)] for c in range(n ** d)]
    boards, won = [], []
    for _ in range(games):
        b = np.zeros(n ** d, np.int8)
        for t, c in enumerate(rng.permutation(n ** d)):
            p = 1 if t % 2 == 0 else -1
            b[c] = p
            w = bool((b[through[c]] == p).all(1).any())
            boards.append(b.copy())
            won.append(w)
            if w:
                break
    return np.array(boards), np.array(won)


# ---------------------------------------------------------------- group B_d
def act(x, g):
    """Apply g = (axis permutation, axis flips) to the last d axes of x."""
    perm, flips = g
    lead = x.dim() - len(perm)
    x = x.permute(*range(lead), *(lead + p for p in perm))
    dims = [lead + i for i, f in enumerate(flips) if f]
    return x.flip(dims) if dims else x


class Group:
    """Hyperoctahedral group B_d acting on an n^d board. |B_d| = 2^d d!."""

    def __init__(self, n, d):
        self.n, self.d = n, d
        self.elements = [(p, f) for p in itertools.permutations(range(d))
                         for f in itertools.product((False, True), repeat=d)]
        probe = torch.arange(3 ** d).reshape((3,) * d)  # B_d acts faithfully on a 3^d grid
        index = {tuple(act(probe, g).flatten().tolist()): i for i, g in enumerate(self.elements)}
        assert len(index) == len(self.elements)
        # table[g, h] = index of g∘h (apply h first, then g)
        self.table = torch.tensor([[index[tuple(act(act(probe, h), g).flatten().tolist())]
                                    for h in self.elements] for g in self.elements])
        self.identity = index[tuple(range(3 ** d))]
        self.inv = (self.table == self.identity).int().argmax(1)
        self.cell_perm = self.cell_perm_of(n)

    def cell_perm_of(self, k):
        """[G, k^d] with act(x, g).flatten() == x.flatten()[perm[g]] for a k^d array x."""
        cells = torch.arange(k ** self.d).reshape((k,) * self.d)
        return torch.stack([act(cells, g).flatten() for g in self.elements])

    def __len__(self):
        return len(self.elements)

    def act_regular(self, f, g):
        """Action on features [B, C, |G|, *space]: (g.f)(h, x) = f(g^-1 h, g^-1 x)."""
        return act(f[:, :, self.table[self.inv[g]]], self.elements[g])


def orbit_keys(boards, group):
    """One integer per orbit: the smallest base-3 code over all group images. Needs n^d <= 39."""
    weights = 3 ** np.arange(boards.shape[1], dtype=np.int64)
    perm = group.cell_perm.numpy()
    return np.concatenate([((boards[i:i + 10000, perm].astype(np.int64) + 1) @ weights).min(1)
                           for i in range(0, len(boards), 10000)])


# ---------------------------------------------------------------- data
def make_dataset(n, d, games, n_test, n_val, seed=0):
    """Reachable positions from random play. Label 1 if the position has a completed line.
    One board per orbit, so no orbit is in two splits. Equal positives and negatives for
    each piece count, so the piece count carries no label information."""
    rng = np.random.default_rng(seed)
    boards, won = play_random_games(n, d, games, rng)
    _, first = np.unique(orbit_keys(boards, Group(n, d)), return_index=True)
    boards, won = boards[first], won[first]
    pieces = np.abs(boards).sum(1)
    keep = []
    for k in np.unique(pieces):
        pos = rng.permutation(np.flatnonzero((pieces == k) & won))
        neg = rng.permutation(np.flatnonzero((pieces == k) & ~won))
        m = min(len(pos), len(neg))
        keep += [pos[:m], neg[:m]]
    keep = rng.permutation(np.concatenate(keep))
    x = torch.tensor(boards[keep], dtype=torch.float32).reshape(-1, 1, *(n,) * d)
    y = torch.tensor(won[keep], dtype=torch.long)
    split = {'test': slice(0, n_test), 'val': slice(n_test, n_test + n_val), 'pool': slice(n_test + n_val, None)}
    return {k: (x[s], y[s]) for k, s in split.items()}


# ---------------------------------------------------------------- models
CONV = {2: F.conv2d, 3: F.conv3d}


class LiftingConv(nn.Module):
    """[B, c_in, *space] -> [B, c_out, |G|, *space]."""

    def __init__(self, group, c_in, c_out, k):
        super().__init__()
        self.group, self.k = group, k
        self.kernel = nn.Parameter(torch.empty(c_out, c_in, *(k,) * group.d))
        nn.init.kaiming_uniform_(self.kernel, a=5 ** 0.5)
        self.bias = nn.Parameter(torch.zeros(c_out))
        self.register_buffer('index', group.cell_perm_of(k), persistent=False)  # [G, k^d]

    def bank(self):
        """Filter g is act(kernel, g). Shape [out * G, in, k^d]."""
        w = self.kernel.flatten(2)[:, :, self.index].transpose(1, 2)  # [out, G, in, k^d]
        return w.reshape(-1, self.kernel.shape[1], *self.kernel.shape[2:])

    def forward(self, x):
        y = CONV[self.group.d](x, self.bank(), padding=self.k // 2)
        y = y.view(x.shape[0], -1, len(self.group), *x.shape[2:])
        return y + self.bias.view(1, -1, *[1] * (self.group.d + 1))


class GroupConv(nn.Module):
    """[B, c_in, |G|, *space] -> [B, c_out, |G|, *space]."""

    def __init__(self, group, c_in, c_out, k):
        super().__init__()
        self.group, self.k = group, k
        self.kernel = nn.Parameter(torch.empty(c_out, c_in, len(group), *(k,) * group.d))
        nn.init.kaiming_uniform_(self.kernel, a=5 ** 0.5)
        self.bias = nn.Parameter(torch.zeros(c_out))
        # filter for output element g: psi_g(h, x) = psi(g^-1 h, g^-1 x), as one gather index.
        # index[g, h * k^d + s] points at (g^-1 h, cell_perm[g, s]), i.e. group.act_regular.
        idx = group.table[group.inv][:, :, None] * k ** group.d + group.cell_perm_of(k)[:, None, :]
        self.register_buffer('index', idx.flatten(1), persistent=False)
        # mask[q, o] = 1 if kernel offset o reads input cell q from some output cell
        n, d = group.n, group.d
        cell = torch.cartesian_prod(*[torch.arange(n)] * d).view(-1, d)
        off = torch.cartesian_prod(*[torch.arange(k)] * d).view(-1, d)
        src = cell[:, None] - off[None] + k // 2
        self.register_buffer('mask', ((src >= 0) & (src < n)).all(-1).float(), persistent=False)

    def bank(self):
        out, c_in, G = self.kernel.shape[:3]
        w = self.kernel.flatten(2)[:, :, self.index]  # [out, in, G(g), G(h) * k^d]
        w = w.view(out, c_in, G, G, *self.kernel.shape[3:]).transpose(1, 2)  # [out, G, in, G, k^d]
        return w.reshape(out * G, c_in * G, *self.kernel.shape[3:])

    def forward(self, x):
        G = self.group
        y = CONV[G.d](x.flatten(1, 2), self.bank(), padding=self.k // 2)
        y = y.view(x.shape[0], -1, len(G), *x.shape[3:])
        return y + self.bias.view(1, -1, *[1] * (G.d + 1))

    def pooled(self, x):
        """forward(x) averaged over group and space, computed as one linear map.
        Same result as forward(x).flatten(2).mean(-1) with far fewer FLOPs."""
        out, c_in, G = self.kernel.shape[:3]
        summed = self.kernel.flatten(2)[:, :, self.index].sum(2).view(out, c_in, G, -1)  # sum over g
        w = summed @ self.mask.T / (G * self.mask.shape[0])
        return x.flatten(1) @ w.flatten(1).T + self.bias


class GCNN(nn.Module):
    """Lifting conv, group convs, then mean over group and space: a B_d-invariant classifier."""

    def __init__(self, group, hidden=12, n_classes=2, layers=2):
        super().__init__()
        k = group.n
        convs = [LiftingConv(group, 1, hidden, k)]
        convs += [GroupConv(group, hidden, hidden, k) for _ in range(layers - 2)]
        convs += [GroupConv(group, hidden, n_classes, k)]
        self.convs = nn.ModuleList(convs)

    def features(self, x):
        # ReLU, not leaky ReLU: the leak adds a linear term of every unit to the final mean,
        # which hides the few units that see a completed line.
        for conv in self.convs[:-1]:
            x = F.relu(conv(x))
        return self.convs[-1](x)

    def forward(self, x):
        for conv in self.convs[:-1]:
            x = F.relu(conv(x))
        return self.convs[-1].pooled(x)  # == self.features(x).flatten(2).mean(-1)


def mlp(n_cells, hidden, n_classes=2):
    return nn.Sequential(nn.Flatten(), nn.Linear(n_cells, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_classes))


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------- training
@torch.no_grad()
def accuracy(model, x, y, batch=1024):
    model.eval()
    pred = torch.cat([model(x[i:i + batch]).argmax(1) for i in range(0, len(x), batch)])
    return (pred == y).float().mean().item()


def train(model, train_xy, val_xy, steps, lr, seed, batch=64, augment=None, eval_every=100):
    """Adam for a fixed number of steps. Returns the weights with the best validation accuracy.
    augment: a Group; each sample gets a fresh uniform random group element."""
    x, y = train_xy
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr)
    best, best_state, order, pos = -1.0, None, torch.randperm(len(x), generator=gen), 0
    for step in range(1, steps + 1):
        if pos + batch > len(order):
            order, pos = torch.randperm(len(x), generator=gen), 0
        idx = order[pos:pos + batch]
        pos += batch
        xb = x[idx]
        if augment is not None:
            g = torch.randint(len(augment), (len(idx),), generator=gen)
            xb = xb.flatten(1).gather(1, augment.cell_perm[g]).view_as(xb)
        model.train()
        loss = F.cross_entropy(model(xb), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % eval_every == 0 or step == steps:
            acc = accuracy(model, *val_xy)
            if acc > best:
                best, best_state = acc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return best


@torch.no_grad()
def invariance_error(model, x, group):
    """Per group element: max |f(gx) - f(x)| over the batch."""
    model.eval()
    fx = model(x)
    flat = x.flatten(1)
    return torch.tensor([(model(flat[:, group.cell_perm[g]].view_as(x)) - fx).abs().max().item()
                         for g in range(len(group))])


def show_board(x):
    """Text picture of a board; for d = 3 the layers z = 0, 1, 2 are side by side."""
    b = x.squeeze()
    sym = {1: 'X', -1: 'O', 0: '.'}
    if b.dim() == 2:
        b = b[None]
    rows = []
    for r in range(b.shape[1]):
        rows.append('   '.join(' '.join(sym[int(v)] for v in layer[r]) for layer in b))
    return '\n'.join(rows)
