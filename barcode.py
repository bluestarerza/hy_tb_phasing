"""
Real MTBC phase states derived from the published TBtypeR SNP barcode.

Section 1 of the analysis simulates variant sites from an assumed prior over
phase states (40/40/20) at uniformly scattered genomic positions. Both of those
are inventions. This module replaces them with empirical values taken from the
TBtypeR barcode (Munro et al., Commun Biol 2025;8:260), which covers 10,903
sites across 164 MTBC phylotypes.

How it works
------------
Each barcode row assigns a SNP to the phylotype in which it arose, and records
that phylotype's parent. Walking a phylotype up to the root therefore gives
every SNP it inherits. Doing this for two phylotypes yields, at each barcode
position, which of the two carries the ALT allele -- i.e. the TRUE phase state,
read directly off a published phylogeny instead of assumed.

Positions where neither lineage carries ALT are dropped: they would not appear
as variants in a VCF.

Important caveat
----------------
Barcode sites are SELECTED to be lineage-distinguishing, so they are not a
random sample of genomic variation. In particular they understate how often two
lineages share an ALT allele relative to H37Rv, because a SNP shared by both
lineages is not useful as a distinguishing marker. What the barcode provides
here is an empirically grounded joint distribution of (position, phase state)
for variants that differ between two real lineages -- a far better template
than a uniform scatter, but still a template.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

PANEL_PATH = "tbt_panel.csv"
H37RV_LENGTH = 4_411_532


@lru_cache(maxsize=1)
def load_panel(path: str = PANEL_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["pos"] = df["pos"].astype(int)
    df["genotype"] = df["genotype"].astype(int)
    return df


@lru_cache(maxsize=1)
def _parent_map(path: str = PANEL_PATH) -> dict:
    df = load_panel(path)
    return dict(zip(df.phylotype, df.parent_phylotype))


def ancestry(phylotype: str, path: str = PANEL_PATH) -> set:
    """Every phylotype on the path from `phylotype` up to (not incl.) the root."""
    parent = _parent_map(path)
    out, seen = [], set()
    node = phylotype
    while node not in seen:
        seen.add(node)
        out.append(node)
        node = parent.get(node, "root")
        if node == "root":
            break
    return set(out)


def phylotypes(path: str = PANEL_PATH) -> list[str]:
    return sorted(load_panel(path).phylotype.unique())


def _alleles(phylotype: str, path: str = PANEL_PATH) -> dict:
    """pos -> allele (0/1) that this phylotype carries, over barcode sites."""
    df = load_panel(path)
    sub = df[df.phylotype.isin(ancestry(phylotype, path))]
    return dict(zip(sub.pos, sub.genotype))


# --------------------------------------------------------------------------

@dataclass
class LineagePair:
    """True phase states for two real MTBC lineages at barcode sites."""

    lineage_a: str
    lineage_b: str
    pos: np.ndarray                 # sorted genomic positions
    state: list[tuple[int, int]]    # (carries_a, carries_b) at each position

    @property
    def n_sites(self) -> int:
        return len(self.pos)

    def counts(self) -> dict:
        from collections import Counter
        return dict(Counter(self.state))

    def proportions(self) -> dict:
        c = self.counts()
        total = sum(c.values())
        return {k: v / total for k, v in c.items()} if total else {}

    def median_gap(self) -> float:
        return float(np.median(np.diff(self.pos))) if len(self.pos) > 1 else np.nan

    def linked_fraction(self, insert_size: int = 500) -> float:
        """Fraction of sites sharing a read-pair insert with at least one other."""
        linked = set()
        p = self.pos
        for i in range(len(p)):
            j = i + 1
            while j < len(p) and p[j] - p[i] <= insert_size:
                linked.add(i)
                linked.add(j)
                j += 1
        return len(linked) / max(len(p), 1)


def lineage_pair(a: str, b: str, path: str = PANEL_PATH) -> LineagePair:
    """True phase states for lineages `a` and `b` across barcode sites."""
    A, B = _alleles(a, path), _alleles(b, path)
    positions = sorted(set(A) | set(B))
    pos, state = [], []
    for p in positions:
        g = (int(A.get(p, 0)), int(B.get(p, 0)))
        if g == (0, 0):
            continue            # not a variant site in either lineage
        pos.append(p)
        state.append(g)
    return LineagePair(a, b, np.array(pos), state)


def sample_pairs(
    n: int,
    min_sites: int = 50,
    min_discriminating: int = 20,
    seed: int = 0,
    path: str = PANEL_PATH,
) -> list[LineagePair]:
    """
    Draw `n` random lineage pairs from the barcode.

    Pairs are rejected when they carry too few sites overall, or too few sites
    that actually DISCRIMINATE the two lineages (states (1,0) and (0,1)).
    TBtypeR applies a comparable filter when building its own simulated
    mixtures, avoiding combinations differing at fewer than 10 SNPs.
    """
    rng = np.random.default_rng(seed)
    names = phylotypes(path)
    out, tried = [], set()
    while len(out) < n and len(tried) < 20000:
        a, b = rng.choice(names, size=2, replace=False)
        key = tuple(sorted((a, b)))
        if key in tried:
            continue
        tried.add(key)
        lp = lineage_pair(a, b, path)
        if lp.n_sites < min_sites:
            continue
        c = lp.counts()
        if c.get((1, 0), 0) + c.get((0, 1), 0) < min_discriminating:
            continue
        out.append(lp)
    return out


def relatedness(a: str, b: str, path: str = PANEL_PATH) -> str:
    """Rough descriptor of how closely two phylotypes are related."""
    anc_a, anc_b = ancestry(a, path), ancestry(b, path)
    if a in anc_b or b in anc_a:
        return "nested"
    shared = anc_a & anc_b
    return "same clade" if shared else "distant"
