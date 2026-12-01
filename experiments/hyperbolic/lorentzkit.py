"""
lorentzkit: compact hyperbolic embeddings in the Lorentz model, with radius clipping.

The idea in one paragraph
-------------------------
Keep one small shared backbone (an audio, image, or text encoder) and replace the
big flat classifier with a tiny head that maps features onto a hyperboloid. Labels
that form a hierarchy (class > order > family > species, or an ontology like
AudioSet's) are embedded as points in a handful of dimensions, because hyperbolic
space grows exponentially, the same way a tree does. Classification is "nearest
prototype by hyperbolic distance". General categories sit near the centre, leaves
sit further out, and the radius is clipped so the far periphery cannot blow up
numerically.

Sections
  1. Lorentz geometry   expmap0, logmap0, distances, clipping, the MIPS trick
  2. Taxonomy           tree bookkeeping, plus embedding a tree on its own
  3. LorentzHead        drop-in classifier head with hierarchical backoff
  4. SubtreeRouter      lazy-loads per-branch experts under a memory cap
  5. Demo               python lorentzkit.py

Only dependency: PyTorch. geoopt is the natural upgrade if you want to optimise
points on the manifold directly (RiemannianAdam). This sketch avoids that by
storing everything as tangent vectors at the origin, so plain Adam works.
"""
from __future__ import annotations

import math
import time
from collections import OrderedDict, defaultdict
from typing import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Lorentz geometry
# ---------------------------------------------------------------------------
# A point is x = (x0, xs) in R^(n+1) with -x0^2 + |xs|^2 = -k and x0 > 0.
# k = 1/c where -c is the curvature, so k = 1 means curvature -1.
# The origin is (sqrt(k), 0, ..., 0). Coordinate 0 plays the role of "time",
# which is why this is the geometry of special relativity.

def _eps(t: torch.Tensor) -> float:
    return 1e-12 if t.dtype == torch.float64 else 1e-6


def _acosh(z: torch.Tensor) -> torch.Tensor:
    # acosh has an infinite slope at 1, so keep a little headroom
    return torch.acosh(z.clamp_min(1.0 + (1e-12 if z.dtype == torch.float64 else 1e-5)))


def _norm(v: torch.Tensor) -> torch.Tensor:
    # safe Euclidean norm (finite gradient at zero)
    return torch.sqrt((v * v).sum(-1, keepdim=True).clamp_min(_eps(v) ** 2))


def origin(dim: int, k: float = 1.0, dtype=torch.float32) -> torch.Tensor:
    o = torch.zeros(dim + 1, dtype=dtype)
    o[0] = math.sqrt(k)
    return o


def minkowski_dot(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Lorentz inner product <x, y>_L = -x0*y0 + xs.ys over the last dim."""
    return -x[..., 0] * y[..., 0] + (x[..., 1:] * y[..., 1:]).sum(-1)


def minkowski_matrix(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Pairwise <x_i, y_j>_L for x [B, n+1] and y [C, n+1], giving [B, C]."""
    return -x[:, :1] @ y[:, :1].T + x[:, 1:] @ y[:, 1:].T


def dist(x: torch.Tensor, y: torch.Tensor, k: float = 1.0) -> torch.Tensor:
    """Hyperbolic distance between matching rows (broadcasts)."""
    return math.sqrt(k) * _acosh(-minkowski_dot(x, y) / k)


def cdist(x: torch.Tensor, y: torch.Tensor, k: float = 1.0) -> torch.Tensor:
    """All pairwise hyperbolic distances, [B, C]."""
    return math.sqrt(k) * _acosh(-minkowski_matrix(x, y) / k)


def expmap0(v: torch.Tensor, k: float = 1.0) -> torch.Tensor:
    """Tangent vector at the origin (spatial part, [..., n]) to a point [..., n+1].
    The Euclidean length of v equals the hyperbolic distance of the result from
    the origin, which is what makes radius clipping in tangent space exact."""
    sk = math.sqrt(k)
    r = _norm(v)
    xs = sk * torch.sinh(r / sk) * v / r
    x0 = torch.sqrt(k + (xs * xs).sum(-1, keepdim=True))  # land exactly on the sheet
    return torch.cat([x0, xs], dim=-1)


def radius(x: torch.Tensor, k: float = 1.0) -> torch.Tensor:
    """Hyperbolic distance from the origin. asinh form is exact near zero."""
    sk = math.sqrt(k)
    return sk * torch.asinh(_norm(x[..., 1:]).squeeze(-1) / sk)


def logmap0(x: torch.Tensor, k: float = 1.0) -> torch.Tensor:
    """Point [..., n+1] back to a tangent vector at the origin [..., n]."""
    xs = x[..., 1:]
    return radius(x, k).unsqueeze(-1) * xs / _norm(xs)


def clip_tangent(v: torch.Tensor, r_max, mode: str = "soft") -> torch.Tensor:
    """Cap the hyperbolic radius of expmap0(v) at r_max (a float, or one per row).

    hard: rescale anything longer than r_max (the feature clipping in
          Guo et al. 2022, "Clipped Hyperbolic Classifiers Are Super-Hyperbolic").
    soft: r -> r_max * tanh(r / r_max). Smooth everywhere, so gradients never die,
          and points can approach the cap but never reach it.
    """
    r = _norm(v)
    r_max = torch.as_tensor(r_max, dtype=v.dtype, device=v.device)
    if r_max.dim() == 1:
        r_max = r_max.unsqueeze(-1)
    if mode == "hard":
        scale = (r_max / r).clamp(max=1.0)
    elif mode == "soft":
        scale = r_max * torch.tanh(r / r_max) / r
    elif mode == "none":
        return v
    else:
        raise ValueError(f"unknown clip mode {mode!r}")
    return v * scale


def mips_query(x: torch.Tensor) -> torch.Tensor:
    """Flip the sign of the time coordinate so that any ordinary
    max-inner-product index (FAISS, ScaNN, pgvector, ...) returns the
    hyperbolic nearest neighbour:

        argmax_j  mips_query(x) . y_j   ==   argmin_j  dist(x, y_j)

    Store database points y as-is (n+1 floats each); only queries get flipped.
    """
    return torch.cat([-x[..., :1], x[..., 1:]], dim=-1)


# ---------------------------------------------------------------------------
# 2. Taxonomy
# ---------------------------------------------------------------------------

class Taxonomy:
    """A rooted tree of labels, built from root-to-leaf paths:

        Taxonomy.from_paths([["Insecta", "Orthoptera", "Gryllidae", "Gryllus veletis"], ...])

    A shared root named "<root>" is added automatically. Node 0 is the root.
    """

    ROOT = "<root>"

    def __init__(self, parent: dict):
        self.names = list(parent)  # insertion order guarantees parents come first
        self.index = {n: i for i, n in enumerate(self.names)}
        self.parent = [-1 if parent[n] is None else self.index[parent[n]] for n in self.names]
        self.children = [[] for _ in self.names]
        self.depth = [0] * len(self.names)
        for i, p in enumerate(self.parent):
            if p >= 0:
                self.children[p].append(i)
                self.depth[i] = self.depth[p] + 1
        self.leaves = [i for i, c in enumerate(self.children) if not c]
        self.leaf_pos = {node: j for j, node in enumerate(self.leaves)}
        self.max_depth = max(self.depth)

    @classmethod
    def from_paths(cls, paths: Sequence[Sequence[str]]) -> "Taxonomy":
        parent = {cls.ROOT: None}
        for path in paths:
            prev = cls.ROOT
            for name in path:
                if name in parent and parent[name] != prev:
                    raise ValueError(f"{name!r} has two parents; this sketch needs a tree")
                parent.setdefault(name, prev)
                prev = name
        return cls(parent)

    def __len__(self) -> int:
        return len(self.names)

    def ancestors(self, i: int, include_self: bool = True) -> list:
        """i, parent(i), ..., root."""
        out = [i] if include_self else []
        while self.parent[i] >= 0:
            i = self.parent[i]
            out.append(i)
        return out

    def path(self, i: int) -> str:
        # the root means "something, but not sure what"
        return " > ".join(self.names[a] for a in reversed(self.ancestors(i)[:-1])) or self.ROOT

    def closure_pairs(self) -> list:
        """Every (node, strict ancestor) pair, root included."""
        return [(i, a) for i in range(len(self)) for a in self.ancestors(i, include_self=False)]

    def related_matrix(self) -> torch.Tensor:
        """[N, N] bool: True where one node is an ancestor of the other, or same node."""
        n = len(self)
        rel = torch.eye(n, dtype=torch.bool)
        for i, a in self.closure_pairs():
            rel[i, a] = rel[a, i] = True
        return rel

    def depth_caps(self, base: float, step: float, dtype=torch.float32) -> torch.Tensor:
        """Depth-adaptive radius caps: general nodes stay near the centre,
        specific ones may sit further out. cap = base + step * depth."""
        return torch.tensor([base + step * d for d in self.depth], dtype=dtype)


def _points(T: torch.Tensor, geometry: str, caps, k: float, clip: str = "soft") -> torch.Tensor:
    if geometry == "lorentz":
        return expmap0(clip_tangent(T, caps, clip), k)
    return T  # flat baseline: no caps, no map


def _pair_dist(x, y, geometry, k):
    return dist(x, y, k) if geometry == "lorentz" else (x - y).norm(dim=-1)


def _cdist(x, y, geometry, k):
    return cdist(x, y, k) if geometry == "lorentz" else torch.cdist(x, y)


def embed_taxonomy(tax: Taxonomy, dim: int = 8, k: float = 1.0, geometry: str = "lorentz",
                   epochs: int = 600, negatives: int = 32, lr: float = 0.05,
                   radius_base: float = 1.0, radius_step: float = 2.0, seed: int = 0,
                   dtype=torch.float64) -> torch.Tensor:
    """Embed the tree on its own, Nickel & Kiela (2017, 2018) style: pull each node
    towards its ancestors, push it away from unrelated nodes. Returns tangent vectors
    at the origin [N, dim]; pass them to LorentzHead(prototypes=...) or expmap0.

    Caps that are too tight cost accuracy: deep trees need room at the rim. On a
    1,365-node tree, caps of 0.5 + 1.0*depth scored 0.65 mAP at 5 dims, while
    1.0 + 2.0*depth scored 0.86. The 2-dim case is hard to optimise from a random
    start; Nickel & Kiela use a low-learning-rate "burn-in" phase for that."""
    g = torch.Generator().manual_seed(seed)
    n = len(tax)
    T = nn.Parameter(torch.randn(n, dim, generator=g, dtype=dtype) * 1e-3)
    caps = tax.depth_caps(radius_base, radius_step, dtype)
    pairs = torch.tensor(tax.closure_pairs())
    pairs = torch.cat([pairs, pairs.flip(1)])
    u, v = pairs[:, 0], pairs[:, 1]
    related = tax.related_matrix()
    target = torch.zeros(len(pairs), dtype=torch.long)
    opt = torch.optim.Adam([T], lr=lr)
    for _ in range(epochs):
        neg = torch.randint(0, n, (len(pairs), negatives), generator=g)
        P = _points(T, geometry, caps, k)
        d_pos = _pair_dist(P[u], P[v], geometry, k)
        d_neg = _pair_dist(P[u].unsqueeze(1), P[neg], geometry, k)
        d_neg = d_neg.masked_fill(related[u.unsqueeze(1), neg], float("inf"))
        loss = F.cross_entropy(torch.cat([-d_pos.unsqueeze(1), -d_neg], 1), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return clip_tangent(T, caps) if geometry == "lorentz" else T.detach().clone()


@torch.no_grad()
def reconstruction_map(tax: Taxonomy, T: torch.Tensor, geometry: str = "lorentz",
                       k: float = 1.0) -> float:
    """Mean average precision of recovering each node's ancestors and descendants
    from distances alone (the standard tree "reconstruction" score; 1.0 is perfect)."""
    P = expmap0(T, k) if geometry == "lorentz" else T
    D = _cdist(P, P, geometry, k)
    D.fill_diagonal_(float("inf"))
    rel = tax.related_matrix()
    rel.fill_diagonal_(False)
    order = D.argsort(dim=1)
    hits = rel.gather(1, order).to(D.dtype)
    ranks = torch.arange(1, len(tax) + 1, dtype=D.dtype)
    precision = hits.cumsum(1) / ranks
    ap = (precision * hits).sum(1) / hits.sum(1).clamp_min(1)
    return ap[hits.sum(1) > 0].mean().item()


# ---------------------------------------------------------------------------
# 3. LorentzHead
# ---------------------------------------------------------------------------

class LorentzHead(nn.Module):
    """A classifier head that lives in hyperbolic space.

        features [B, in_dim] -> Linear -> clip radius -> expmap0 -> point on hyperboloid
        logits = -scale * distance(point, prototype of every node in the taxonomy)

    One prototype per node (species, genus, family, ...), not just per leaf, so the
    same head can answer at any level. Set geometry="euclidean" for a flat baseline
    with the identical architecture.
    """

    def __init__(self, in_dim: int, tax: Taxonomy, dim: int = 8, k: float = 1.0,
                 r_max: float = 5.0, clip: str = "soft", prototypes: torch.Tensor | None = None,
                 learn_prototypes: bool = True, geometry: str = "lorentz",
                 radius_base: float = 0.5, radius_step: float = 1.0):
        super().__init__()
        self.tax, self.k, self.r_max, self.clip, self.geometry = tax, k, r_max, clip, geometry
        self.proj = nn.Linear(in_dim, dim)
        init = prototypes if prototypes is not None else torch.randn(len(tax), dim) * 1e-2
        self.proto = nn.Parameter(init.detach().clone().float(), requires_grad=learn_prototypes)
        self.log_scale = nn.Parameter(torch.zeros(()))
        self.register_buffer("caps", tax.depth_caps(radius_base, radius_step))
        # per-depth label tables for the hierarchical loss
        self.levels = []
        for d in range(1, tax.max_depth + 1):
            cols = [i for i in range(len(tax)) if tax.depth[i] == d]
            col_of = {node: c for c, node in enumerate(cols)}
            tgt = []
            for leaf in tax.leaves:
                anc = [a for a in tax.ancestors(leaf) if tax.depth[a] == d]
                tgt.append(col_of[anc[0]] if anc else -100)
            self.levels.append((torch.tensor(cols), torch.tensor(tgt)))
        self.leaf_cols = torch.tensor(tax.leaves)

    # geometry plumbing -----------------------------------------------------
    def _lorentz(self) -> bool:
        return self.geometry == "lorentz"

    def embed(self, feats: torch.Tensor) -> torch.Tensor:
        v = self.proj(feats)
        if self._lorentz():
            return expmap0(clip_tangent(v, self.r_max, self.clip), self.k)
        return v

    def prototypes(self) -> torch.Tensor:
        if self._lorentz():
            return expmap0(clip_tangent(self.proto, self.caps, self.clip), self.k)
        return self.proto

    def distances(self, feats: torch.Tensor):
        x, P = self.embed(feats), self.prototypes()
        return x, _cdist(x, P, self.geometry, self.k)

    def logits(self, feats: torch.Tensor) -> torch.Tensor:
        return -self.log_scale.exp() * self.distances(feats)[1]

    # training ---------------------------------------------------------------
    def loss(self, feats: torch.Tensor, leaf_labels: torch.Tensor,
             coarse_weight: float = 0.5, label_smoothing: float = 0.0) -> torch.Tensor:
        """Cross-entropy over leaves, plus cross-entropy at every coarser depth
        (genus among genera, family among families, ...). Training the coarse
        levels is what makes backoff and routing trustworthy."""
        logits = self.logits(feats)
        loss = F.cross_entropy(logits[:, self.leaf_cols], leaf_labels, label_smoothing=label_smoothing)
        coarse = [F.cross_entropy(logits[:, cols], tgt[leaf_labels], ignore_index=-100)
                  for cols, tgt in self.levels[:-1]]
        if coarse:
            loss = loss + coarse_weight * torch.stack(coarse).mean()
        return loss

    # inference ----------------------------------------------------------------
    @torch.no_grad()
    def predict_flat(self, feats: torch.Tensor) -> torch.Tensor:
        """Nearest leaf, no hedging. Returns leaf positions (0..num_leaves-1)."""
        return self.logits(feats)[:, self.leaf_cols].argmax(1)

    @torch.no_grad()
    def predict(self, feats: torch.Tensor, min_conf: float = 0.6,
                stop_depth: int | None = None) -> list:
        """Walk down from the root, taking the most likely child each step, but stop
        (back off) when the best child's probability among its siblings is below
        min_conf, or when stop_depth is reached. Returns node indices: a species
        when sure, a genus or family when not."""
        logits = self.logits(feats)
        out = []
        for row in logits:
            node = 0
            while self.tax.children[node] and (stop_depth is None or self.tax.depth[node] < stop_depth):
                kids = self.tax.children[node]
                p = row[kids].softmax(0)
                best = int(p.argmax())
                if len(kids) > 1 and p[best] < min_conf:
                    break
                node = kids[best]
            out.append(node)
        return out

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# 4. SubtreeRouter
# ---------------------------------------------------------------------------

class SubtreeRouter:
    """Route each input to the expert for its branch (say, one model per insect
    order) and keep at most max_loaded experts in memory, evicting the least
    recently used. The head makes the cheap coarse call; only the experts the
    batch actually needs get loaded, one branch at a time.

    loader(name) -> nn.Module is yours: torch.load from disk, a HF download, etc.
    """

    def __init__(self, head: LorentzHead, route_depth: int, loader: Callable[[str], nn.Module],
                 max_loaded: int = 2):
        self.head, self.route_depth, self.loader, self.max_loaded = head, route_depth, loader, max_loaded
        self.cache: OrderedDict = OrderedDict()
        self.loads = 0
        self.peak_loaded = 0

    def _get(self, name: str) -> nn.Module:
        if name in self.cache:
            self.cache.move_to_end(name)
            return self.cache[name]
        while len(self.cache) >= self.max_loaded:
            _, old = self.cache.popitem(last=False)
            del old
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        self.cache[name] = self.loader(name)
        self.loads += 1
        self.peak_loaded = max(self.peak_loaded, len(self.cache))
        return self.cache[name]

    @torch.no_grad()
    def __call__(self, feats: torch.Tensor, inputs: torch.Tensor | None = None):
        inputs = feats if inputs is None else inputs
        nodes = self.head.predict(feats, min_conf=0.0, stop_depth=self.route_depth)
        groups = defaultdict(list)
        for i, node in enumerate(nodes):
            groups[node].append(i)
        results = [None] * len(nodes)
        for node, idx in groups.items():
            expert = self._get(self.head.tax.names[node])
            out = expert(inputs[idx])
            for j, i in enumerate(idx):
                results[i] = out[j]
        return nodes, results


# ---------------------------------------------------------------------------
# 5. Demo
# ---------------------------------------------------------------------------

SOUND_TAXONOMY = [
    ["Insecta", "Orthoptera", "Gryllidae", "Gryllus pennsylvanicus"],      # fall field cricket
    ["Insecta", "Orthoptera", "Gryllidae", "Oecanthus fultoni"],           # snowy tree cricket
    ["Insecta", "Orthoptera", "Tettigoniidae", "Pterophylla camellifolia"],  # common true katydid
    ["Insecta", "Orthoptera", "Tettigoniidae", "Neoconocephalus ensiger"],   # sword-bearing conehead
    ["Insecta", "Hemiptera", "Cicadidae", "Neotibicen canicularis"],       # dog-day cicada
    ["Insecta", "Hemiptera", "Cicadidae", "Magicicada septendecim"],       # periodical cicada
    ["Aves", "Passeriformes", "Turdidae", "Turdus migratorius"],           # American robin
    ["Aves", "Passeriformes", "Turdidae", "Catharus guttatus"],            # hermit thrush
    ["Aves", "Passeriformes", "Cardinalidae", "Cardinalis cardinalis"],    # northern cardinal
    ["Aves", "Strigiformes", "Strigidae", "Strix varia"],                  # barred owl
    ["Aves", "Strigiformes", "Strigidae", "Bubo virginianus"],             # great horned owl
    ["Amphibia", "Anura", "Hylidae", "Pseudacris crucifer"],               # spring peeper
    ["Amphibia", "Anura", "Hylidae", "Hyla versicolor"],                   # gray treefrog
    ["Amphibia", "Anura", "Ranidae", "Lithobates catesbeianus"],           # American bullfrog
]


def synthetic_tree(branching: int = 4, depth: int = 5) -> Taxonomy:
    paths = [[]]
    for _ in range(depth):
        paths = [p + [f"{'.'.join(p[-1:] or ['n'])}.{b}"] for p in paths for b in range(branching)]
    return Taxonomy.from_paths(paths)


def synthetic_features(tax: Taxonomy, in_dim: int = 64, per_leaf: int = 80, noise: float = 2.0,
                       seed: int = 0):
    """Stand-in for backbone features: each node adds its own random offset, so a
    species' clips sit near its genus, which sits near its family, and so on.
    Confusions therefore happen mostly between close relatives, as in real audio."""
    g = torch.Generator().manual_seed(seed)
    scales = [0.0] + [2.5 / (d ** 0.5) for d in range(1, tax.max_depth + 1)]
    offset = torch.stack([torch.randn(in_dim, generator=g) * scales[tax.depth[i]]
                          for i in range(len(tax))])
    feats, labels = [], []
    for pos, leaf in enumerate(tax.leaves):
        mean = offset[tax.ancestors(leaf)].sum(0)
        feats.append(mean + noise * torch.randn(per_leaf, in_dim, generator=g))
        labels.append(torch.full((per_leaf,), pos))
    feats, labels = torch.cat(feats), torch.cat(labels)
    perm = torch.randperm(len(labels), generator=g)
    return feats[perm], labels[perm]


def _train(head: LorentzHead, X, y, steps: int = 400, lr: float = 1e-2) -> LorentzHead:
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    for _ in range(steps):
        loss = head.loss(X, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return head


def _demo():
    torch.manual_seed(0)
    t0 = time.time()

    print("1) Geometry checks")
    v = torch.randn(64, 6, dtype=torch.float64)
    x = expmap0(v)
    assert torch.allclose(minkowski_dot(x, x), -torch.ones(64, dtype=torch.float64), atol=1e-9)
    assert torch.allclose(logmap0(x), v, atol=1e-9)
    assert torch.allclose(radius(x), v.norm(dim=-1), atol=1e-9)
    assert torch.allclose(dist(origin(6, dtype=torch.float64), x), v.norm(dim=-1), atol=1e-6)
    db, q = expmap0(torch.randn(2000, 8, dtype=torch.float64)), expmap0(torch.randn(200, 8, dtype=torch.float64))
    agree = (cdist(q, db).argmin(1) == (mips_query(q) @ db.T).argmax(1)).float().mean().item()
    clipped = radius(expmap0(clip_tangent(torch.randn(1000, 8) * 20, 5.0, "hard")))
    print(f"   on-manifold, exp/log round trip, distance from origin: ok")
    print(f"   MIPS trick finds the true hyperbolic nearest neighbour: {agree:.0%} of 200 queries")
    print(f"   hard clip at r=5: largest radius after clipping {clipped.max():.3f}")

    print("\n2) Embedding a 1,365-node tree (branching 4, depth 5). "
          "Score: mAP of recovering every ancestor/descendant, 1.0 = perfect")
    tree = synthetic_tree(4, 5)
    print(f"   {'dims':>4}  {'hyperbolic':>10}  {'flat':>6}")
    for dim in (2, 5, 10):
        scores = [reconstruction_map(tree, embed_taxonomy(tree, dim=dim, geometry=g), g)
                  for g in ("lorentz", "euclidean")]
        print(f"   {dim:>4}  {scores[0]:>10.3f}  {scores[1]:>6.3f}")

    print("\n3) A sound-ID head over a toy taxonomy (14 species of insects, birds, and frogs)")
    tax = Taxonomy.from_paths(SOUND_TAXONOMY)
    X, y = synthetic_features(tax, noise=2.6)
    n_train = int(0.7 * len(y))
    Xtr, ytr, Xte, yte = X[:n_train], y[:n_train], X[n_train:], y[n_train:]
    true_leaf = [tax.leaves[i] for i in yte.tolist()]
    tree_init = embed_taxonomy(tax, dim=4, radius_base=0.5, radius_step=1.0, epochs=300)
    heads = {
        "hyperbolic, 4 dims": LorentzHead(64, tax, dim=4, prototypes=tree_init),
        "flat, 4 dims": LorentzHead(64, tax, dim=4, geometry="euclidean"),
    }
    for name, head in heads.items():
        _train(head, Xtr, ytr)
        flat_acc = (head.predict_flat(Xte) == yte).float().mean().item()
        pred = head.predict(Xte, min_conf=0.95)
        exact = sum(p == t for p, t in zip(pred, true_leaf))
        safe = sum(p != t and p in tax.ancestors(t) for p, t in zip(pred, true_leaf))
        wrong = len(pred) - exact - safe
        n = len(pred)
        print(f"   {name}: always guess a species -> {flat_acc:.0%} right, {1 - flat_acc:.0%} wrong")
        print(f"      back off below 95% sure -> {exact / n:.0%} exact species, "
              f"{safe / n:.0%} coarser but right, {wrong / n:.0%} wrong")
    head = heads["hyperbolic, 4 dims"]
    examples = head.predict(Xte[:200], min_conf=0.95)
    shown = 0
    for p, t in zip(examples, true_leaf[:200]):
        if p != t and p in tax.ancestors(t) and shown < 2:
            print(f"   e.g. a {tax.names[t]} clip it wasn't sure about -> answered '{tax.path(p)}'")
            shown += 1

    print("\n4) Head size for 10,000 classes on a 768-dim backbone")
    flat_head = 768 * 10_000 + 10_000
    hyp_head = 768 * 16 + 16 + 10_000 * 16 + 1
    print(f"   ordinary softmax layer: {flat_head:,} params")
    print(f"   16-dim prototype head: {hyp_head:,} params ({flat_head / hyp_head:.0f}x smaller; "
          f"same size in either geometry)")

    print("\n5) Router: one expert per class (insects, birds, frogs), at most 1 in memory")
    loaded = []

    def loader(name):
        loaded.append(name)
        return nn.Linear(64, 3)

    router = SubtreeRouter(head, route_depth=1, loader=loader, max_loaded=1)
    nodes, _ = router(Xte[:60])
    print(f"   60 clips routed to {len(set(nodes))} branches; loaded {router.loads} times "
          f"({', '.join(loaded)}); peak in memory: {router.peak_loaded}")
    print(f"\nDone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    _demo()
