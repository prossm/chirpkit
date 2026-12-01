#!/usr/bin/env python3
"""
Compare ChirpKit's production classifier with hyperbolic and flat prototype heads.

Uses the BirdNET embeddings already saved in data/embeddings/combined (no audio needed)
and one of the released ensemble checkpoints. Runs on a laptop CPU in minutes.

Variants
  A  production          ensemble_model_N.pth exactly as released (sanity check: about 77%)
  B  swap, hyperbolic    A's trained layers frozen, last layer replaced by a hyperbolic head
  C  swap, flat          same as B but with a flat prototype head of the same size (the control)
  D  retrain, hyperbolic (--retrain) whole network trained from scratch with the hyperbolic head
  E  retrain, softmax    (--retrain) whole network from scratch with the production recipe

Every variant is scored the same way: species, genus, family, and order accuracy, plus
backoff: answer at the most specific level (species, genus, family, order) the model is
sure enough of. Label smoothing caps how confident a model gets, so backoff is compared
at a matched error rate: how many exact-species answers each model gives while keeping
wrong answers at or under 5% (--max-wrong).

Usage (from the chirpkit repo root):
    python experiments/hyperbolic/compare_heads.py
    python experiments/hyperbolic/compare_heads.py --merge-duplicates --retrain
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lorentzkit import LorentzHead, Taxonomy, embed_taxonomy  # noqa: E402


# --- the production architecture, copied from train_on_kaggle.py so checkpoints load ---
class DeepMLPClassifier(nn.Module):
    def __init__(self, n_classes, embedding_dim=1024, hidden_dims=(512, 256, 128), dropout=0.4):
        super().__init__()
        self.input_proj = nn.Linear(embedding_dim, hidden_dims[0])
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden_dims[i], hidden_dims[i + 1]), nn.ReLU(), nn.Dropout(dropout))
            for i in range(len(hidden_dims) - 1))
        self.output = nn.Linear(hidden_dims[-1], n_classes)

    def features(self, x):
        x = torch.relu(self.input_proj(x))
        for layer in self.layers:
            x = layer(x)
        return x

    def forward(self, x):
        return self.output(self.features(x))


class Net(nn.Module):
    """Optional trunk plus a head. Exposes species logits and a training loss."""

    def __init__(self, trunk: nn.Module | None, head: nn.Module, label_smoothing: float = 0.1):
        super().__init__()
        self.trunk, self.head, self.ls = trunk, head, label_smoothing

    def _feats(self, x):
        return self.trunk.features(x) if self.trunk is not None else x

    def leaf_logits(self, x):
        f = self._feats(x)
        if isinstance(self.head, LorentzHead):
            return self.head.logits(f)[:, self.head.leaf_cols]
        return self.head(f)

    def loss(self, x, y):
        f = self._feats(x)
        if isinstance(self.head, LorentzHead):
            return self.head.loss(f, y, label_smoothing=self.ls)
        return F.cross_entropy(self.head(f), y, label_smoothing=self.ls)


# --- data -------------------------------------------------------------------------------
def load_npy(path: Path) -> np.ndarray:
    if not path.exists():
        sys.exit(f"Missing {path}")
    if path.stat().st_size < 1024 and path.read_bytes().startswith(b"version https://git-lfs"):
        sys.exit(f"{path} is a Git LFS pointer, not the data. Run:\n"
                 f"  git lfs pull --include=\"{path.parent}/*\"")
    return np.load(path)


def load_embeddings(d: Path):
    X_tr, y_tr = load_npy(d / "X_train_embeddings.npy"), load_npy(d / "y_train.npy")
    X_va, y_va = load_npy(d / "X_val_embeddings.npy"), load_npy(d / "y_val.npy")
    labels = json.loads((d / "metadata.json").read_text())["species"]
    t = lambda a, dt: torch.from_numpy(np.asarray(a)).to(dt)  # noqa: E731
    return t(X_tr, torch.float32), t(y_tr, torch.long), t(X_va, torch.float32), t(y_va, torch.long), labels


class Context:
    """Taxonomy, label merging, and everything the scorer needs."""

    def __init__(self, labels: list, taxonomy_csv: Path, merge: bool):
        if not taxonomy_csv.exists():
            sys.exit(f"Missing {taxonomy_csv}. Run build_taxonomy.py first.")
        with taxonomy_csv.open() as f:
            rows = {r["label"]: r for r in csv.DictReader(f)}
        missing = [lab for lab in labels if lab not in rows]
        if missing:
            sys.exit(f"{len(missing)} labels missing from {taxonomy_csv}, e.g. {missing[:3]}. Rebuild it.")

        # merge labels that are the same species (keep the scientific-name label if there is one)
        canon = {}
        if merge:
            groups = {}
            for lab in labels:
                if rows[lab]["duplicate_group"]:
                    groups.setdefault(rows[lab]["duplicate_group"], []).append(lab)
            for g, members in groups.items():
                keep = next((m for m in members if m == g), members[0])
                for m in members:
                    canon[m] = keep
        self.labels = []
        for lab in labels:
            c = canon.get(lab, lab)
            if c not in self.labels:
                self.labels.append(c)
        idx = {lab: i for i, lab in enumerate(self.labels)}
        self.old_to_new = torch.tensor([idx[canon.get(lab, lab)] for lab in labels])
        self.merged = len(labels) - len(self.labels)
        L = len(self.labels)

        # tree: order > family > genus > label (missing ranks are skipped)
        paths = []
        for lab in self.labels:
            r = rows[lab]
            paths.append([f"{k}:{r[k]}" for k in ("order", "family", "genus") if r[k]] + [lab])
        try:
            self.tax = Taxonomy.from_paths(paths)
        except ValueError as e:
            sys.exit(f"Taxonomy problem: {e}. Two rows give different parents for the same "
                     "genus or family; make them agree in taxonomy.csv.")
        assert [self.tax.names[n] for n in self.tax.leaves] == self.labels, "leaf order mismatch"

        def ids(key):
            vals = [rows[lab][key] for lab in self.labels]
            uniq = {v: i for i, v in enumerate(sorted({v for v in vals if v}))}
            return np.array([uniq.get(v, -1) for v in vals])

        self.rank_ids = {k: ids(k) for k in ("genus", "family", "order")}
        self.species_ids = ids("accepted_species")

        N = len(self.tax)
        self.member = np.zeros((N, L), dtype=np.float32)  # node n is the leaf or an ancestor of it
        for j, leaf in enumerate(self.tax.leaves):
            for a in self.tax.ancestors(leaf):
                self.member[a, j] = 1.0
        self.leaf_node = np.array(self.tax.leaves)
        K = max(len(c) for c in self.tax.children)
        self.child_pad = -np.ones((N, K), dtype=int)
        for n, kids in enumerate(self.tax.children):
            self.child_pad[n, :len(kids)] = kids
        self.rank_of_node = {n: (name.split(":", 1)[0] if ":" in name else ("none" if n == 0 else "species"))
                             for n, name in enumerate(self.tax.names)}


# --- scoring ----------------------------------------------------------------------------
def backoff_nodes(node_p: np.ndarray, ctx: Context, tau: float) -> np.ndarray:
    """Walk down from the root, always to the most likely child, while that child's
    probability is at least tau. Returns the node each clip ends up answering with."""
    B = node_p.shape[0]
    rows = np.arange(B)
    cur = np.zeros(B, dtype=int)
    active = np.ones(B, dtype=bool)
    for _ in range(ctx.tax.max_depth):
        kids = ctx.child_pad[cur]
        valid = kids >= 0
        kp = np.where(valid, node_p[rows[:, None], np.where(valid, kids, 0)], -1.0)
        j = kp.argmax(1)
        best, pb = kids[rows, j], kp[rows, j]
        move = active & (best >= 0) & (pb >= tau)
        cur = np.where(move, best, cur)
        active = move
    return cur


def outcome(ans: np.ndarray, y: np.ndarray, ctx: Context) -> dict:
    exact = ans == ctx.leaf_node[y]
    none = ans == 0
    on_path = ctx.member[ans, y] > 0
    coarser = on_path & ~exact & ~none
    levels = {}
    for a in ans[coarser]:
        r = ctx.rank_of_node[int(a)]
        levels[r] = levels.get(r, 0) + 1
    return {"exact": float(exact.mean()), "coarser_but_right": float(coarser.mean()),
            "no_answer": float(none.mean()), "wrong": float((~on_path).mean()),
            "coarser_levels": levels}


def score(probs: torch.Tensor, y: torch.Tensor, ctx: Context, taus, check_dups: bool,
          max_wrong: float) -> dict:
    p, y = probs.numpy(), y.numpy()
    pred = p.argmax(1)
    out = {"species": float((pred == y).mean())}
    for rank, rid in ctx.rank_ids.items():
        known = rid[y] >= 0
        out[rank] = float((rid[pred][known] == rid[y][known]).mean()) if known.any() else float("nan")
    if check_dups:
        sid = ctx.species_ids
        out["errors_between_duplicate_labels"] = int(((pred != y) & (sid[y] >= 0) & (sid[pred] == sid[y])).sum())
        out["errors_total"] = int((pred != y).sum())
    node_p = p @ ctx.member.T  # probability of every node: the sum over the species under it
    for tau in taus:
        out[f"backoff@{tau}"] = outcome(backoff_nodes(node_p, ctx, tau), y, ctx)
    # matched error rate: the least cautious threshold that keeps wrong answers <= max_wrong
    for tau in np.round(np.arange(0.05, 1.0, 0.01), 2):
        o = outcome(backoff_nodes(node_p, ctx, tau), y, ctx)
        if o["wrong"] <= max_wrong:
            break
    o["threshold"] = float(tau)
    o["reached"] = o["wrong"] <= max_wrong
    out["at_max_wrong"] = o
    return out


# --- training ---------------------------------------------------------------------------
@torch.no_grad()
def leaf_probs(net: Net, X: torch.Tensor, bs: int = 4096) -> torch.Tensor:
    net.eval()
    return torch.cat([net.leaf_logits(X[i:i + bs]).softmax(1) for i in range(0, len(X), bs)])


def fit(net: Net, X, y, Xv, yv, args, seed: int) -> Net:
    """Production recipe: AdamW, lr 1e-3, weight decay 1e-4, batch 512, LR halving on
    plateau, early stopping on validation accuracy (patience 20). Prototype heads get a
    higher learning rate of their own (--head-lr); at 1e-3 they train several times slower."""
    torch.manual_seed(seed)
    head_lr = args.head_lr if isinstance(net.head, LorentzHead) else args.lr
    groups = [{"params": [p for p in net.head.parameters() if p.requires_grad], "lr": head_lr}]
    if net.trunk is not None:
        groups.append({"params": list(net.trunk.parameters()), "lr": args.lr})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=10)
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, epoch = -1.0, None, 0, 0
    for epoch in range(1, args.epochs + 1):
        net.train()
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), args.batch):
            idx = perm[i:i + args.batch]
            loss = net.loss(X[idx], y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = (leaf_probs(net, Xv).argmax(1) == yv).float().mean().item()
        sched.step(acc)
        if acc > best:
            best, best_state, bad = acc, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    net.load_state_dict(best_state)
    print(f"      stopped after {epoch} epochs, best validation species accuracy {best:.1%}")
    return net


def head_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


# --- main -------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", type=Path, default=Path("data/embeddings/combined"))
    ap.add_argument("--taxonomy", type=Path, default=HERE / "taxonomy.csv")
    ap.add_argument("--checkpoint", type=Path,
                    default=Path("models/trained/chirpkit-ensemble/ensemble_model_1.pth"))
    ap.add_argument("--dims", type=int, nargs="+", default=[8, 16, 32],
                    help="prototype head sizes to try for the swap variants")
    ap.add_argument("--retrain", action="store_true", help="also train whole networks from scratch (D, E)")
    ap.add_argument("--retrain-dim", type=int, default=16)
    ap.add_argument("--merge-duplicates", action="store_true",
                    help="treat labels that are the same species as one class")
    ap.add_argument("--max-wrong", type=float, default=0.05,
                    help="error rate at which backoff is compared (default 0.05)")
    ap.add_argument("--taus", type=float, nargs="+", default=[0.5, 0.7, 0.85],
                    help="fixed confidence thresholds, saved to results.json")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--head-lr", type=float, default=1e-2, help="learning rate for prototype heads")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=HERE / "results.json")
    args = ap.parse_args()
    t_start = time.time()

    print("Loading embeddings and taxonomy")
    X_tr, y_tr_old, X_va, y_va_old, labels = load_embeddings(args.embeddings)
    ctx = Context(labels, args.taxonomy, args.merge_duplicates)
    y_tr, y_va = ctx.old_to_new[y_tr_old], ctx.old_to_new[y_va_old]
    L = len(ctx.labels)
    print(f"   train {tuple(X_tr.shape)}, val {tuple(X_va.shape)}, {L} classes"
          + (f" ({ctx.merged} duplicate labels merged)" if ctx.merged else ""))
    print(f"   tree: {len(ctx.tax)} nodes, depth {ctx.tax.max_depth}")
    check_dups = not args.merge_duplicates
    merge_matrix = F.one_hot(ctx.old_to_new, L).float()  # [original labels, merged labels]

    if not args.checkpoint.exists():
        sys.exit(f"Missing {args.checkpoint}. Download the released models with:\n"
                 "  curl -L -o ens.zip https://github.com/prossm/chirpkit/releases/download/v0.2.0/"
                 "chirpkit-ensemble.zip && unzip ens.zip -d models/trained/")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    prod = DeepMLPClassifier(n_classes=len(labels))
    prod.load_state_dict(ck["model_state_dict"])
    prod.eval()
    seed = int(ck.get("seed", args.seed))
    results = {}

    def report(name, probs, params):
        r = score(probs, y_va, ctx, args.taus, check_dups, args.max_wrong)
        r["head_params"] = params
        results[name] = r
        b = r["at_max_wrong"]
        print(f"   -> species {r['species']:.1%}, genus {r['genus']:.1%}, family {r['family']:.1%}; "
              f"keeping wrong <= {args.max_wrong:.0%}: {b['exact']:.1%} exact species, "
              f"{b['coarser_but_right']:.1%} coarser, {b['no_answer']:.1%} no answer")

    # A: the production model as released
    print(f"\nA  production model ({args.checkpoint.name}, released val accuracy {ck.get('val_acc', 0):.1f}%)")
    with torch.no_grad():
        probs_A = prod(X_va).softmax(1) @ merge_matrix
    report("A production", probs_A, head_params(prod.output))

    # B and C: freeze the trained layers, swap only the last layer
    with torch.no_grad():
        F_tr, F_va = prod.features(X_tr), prod.features(X_va)
    for dim in args.dims:
        for geom, tag in (("lorentz", "B swap hyperbolic"), ("euclidean", "C swap flat")):
            name = f"{tag} {dim}d"
            print(f"\n{name}")
            t0 = time.time()
            kw = {}
            if geom == "lorentz":
                kw["prototypes"] = embed_taxonomy(ctx.tax, dim=dim, radius_base=0.5, radius_step=1.0, seed=seed)
            torch.manual_seed(seed)
            head = LorentzHead(F_tr.shape[1], ctx.tax, dim=dim, geometry=geom, **kw)
            net = fit(Net(None, head), F_tr, y_tr, F_va, y_va, args, seed)
            report(name, leaf_probs(net, F_va), head_params(head))
            results[name]["seconds"] = round(time.time() - t0, 1)

    # D and E: train everything from scratch
    if args.retrain:
        def hyperbolic_head():
            init = embed_taxonomy(ctx.tax, dim=args.retrain_dim, radius_base=0.5, radius_step=1.0, seed=seed)
            return LorentzHead(128, ctx.tax, dim=args.retrain_dim, prototypes=init)

        for tag, make_head in ((f"D retrain hyperbolic {args.retrain_dim}d", hyperbolic_head),
                               ("E retrain softmax", lambda: nn.Linear(128, L))):
            print(f"\n{tag}")
            t0 = time.time()
            torch.manual_seed(seed)
            net = fit(Net(DeepMLPClassifier(n_classes=L), make_head()), X_tr, y_tr, X_va, y_va, args, seed)
            report(tag, leaf_probs(net, X_va), head_params(net.head))
            results[tag]["seconds"] = round(time.time() - t0, 1)

    # summary table
    mw = f"{args.max_wrong:.0%}"
    print("\n" + "=" * 106)
    print(f"{'variant':<26}{'head params':>12}{'species':>9}{'genus':>8}{'family':>8}{'order':>8}"
          f"   wrong <= {mw}: exact / coarser / none (threshold)")
    for name, r in results.items():
        b = r["at_max_wrong"]
        print(f"{name:<26}{r['head_params']:>12,}{r['species']:>9.1%}{r['genus']:>8.1%}{r['family']:>8.1%}"
              f"{r['order']:>8.1%}   {b['exact']:>6.1%} / {b['coarser_but_right']:>5.1%} / "
              f"{b['no_answer']:>5.1%} ({b['threshold']:.2f})" + ("" if b["reached"] else f"  never under {mw}"))
    if check_dups:
        r = results["A production"]
        print(f"\nProduction model: {r['errors_between_duplicate_labels']} of its {r['errors_total']} "
              "validation errors are between two labels for the same species (see --merge-duplicates).")
    print("Note: like production training, early stopping uses the validation set, so every number "
          "is slightly optimistic in the same way.")
    args.out.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "results": results},
                                   indent=2))
    print(f"\nSaved {args.out}  (total {time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
