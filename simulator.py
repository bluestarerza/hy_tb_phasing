"""
In silico mixture simulator for TB mixed-infection variant phasing.

Simulates a mixed MTBC infection of K strains present at known proportions pi,
and generates, at each variant site:

  - the TRUE phase vector g in {0,1}^K  (which strains carry the ALT allele)
  - sequencing depth D
  - ALT allele count B ~ Binomial(D, p_hat)

where p_hat follows TBtypeR Eq. 1 (Munro et al. 2025, Commun Biol 8:260):

    p_i     = sum_k pi_k * g_ik          (true ALT fraction in the mixture)
    p_hat_i = p_i*(1 - e) + (1 - p_i)*e  (after basecalling error e)

It additionally emits READ-LINKAGE observations for pairs of sites that fall
within one read-pair insert, which Model B (the block HMM) consumes.
Model A ignores these.

Design notes
------------
* State (0,0) -- ALT on no strain -- is excluded: such a site would not appear
  as a variant in the VCF.
* Sites are placed along a genome of realistic length, so the sparsity of read
  linkage in MTBC falls out of the simulation rather than being assumed.
* Depth is Negative-Binomial (overdispersed Poisson) to mimic real WGS coverage
  variation; set depth_dispersion=None for exact Poisson.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

@dataclass
class SimConfig:
    """Parameters of one simulated mixed-infection sample."""

    # --- mixture ---
    pi: tuple[float, ...] = (0.9, 0.1)   # strain proportions, must sum to 1
    error_rate: float = 0.005            # basecalling error e

    # --- sites ---
    n_sites: int = 3000                  # number of variant sites
    genome_length: int = 4_411_532       # H37Rv length, drives linkage sparsity

    # --- coverage ---
    mean_depth: float = 60.0
    depth_dispersion: float | None = 10.0  # NB shape; None -> Poisson
    min_depth: int = 5                     # sites below this are dropped

    # --- phase-state prior (probability a site is of each type) ---
    # Keys are added automatically for K strains; if left None a default is
    # used that favours strain-private variants, as expected for distinct
    # lineages in a mixed infection.
    state_prior: dict | None = None

    # --- read linkage ---
    insert_size: int = 500               # max distance spanned by a read pair
    read_length: int = 150
    seed: int = 0

    # --- within-strain (subclonal) variation ---
    # The phase state g in {0,1}^K assumes each strain is CLONAL: every cell of
    # strain k either carries the ALT allele or none does. Real infections
    # violate this -- a variant that arose during infection may sit in only part
    # of one strain's population. Setting subclonal_rate > 0 generates such
    # sites: one strain carrying ALT does so in only a fraction w of its cells,
    # so the site's true ALT fraction falls OFF the ladder of allowed states.
    subclonal_rate: float = 0.0          # fraction of sites that are subclonal
    subclonal_range: tuple[float, float] = (0.2, 0.8)   # within-strain fraction w

    def __post_init__(self):
        pi = np.asarray(self.pi, dtype=float)
        if not np.isclose(pi.sum(), 1.0):
            raise ValueError(f"pi must sum to 1, got {pi.sum()}")
        if np.any(pi <= 0):
            raise ValueError("all strain proportions must be > 0")
        self.pi = tuple(pi)

    @property
    def K(self) -> int:
        return len(self.pi)

    @property
    def minor_fraction(self) -> float:
        return float(min(self.pi))


def enumerate_states(K: int) -> list[tuple[int, ...]]:
    """All phase vectors in {0,1}^K except the all-reference vector."""
    return [g for g in product((0, 1), repeat=K) if any(g)]


def default_state_prior(K: int) -> dict[tuple[int, ...], float]:
    """
    Prior over phase states.

    Strain-private variants (ALT on exactly one strain) are the common case in
    a mixture of distinct lineages; shared variants (ALT on all strains) arise
    where both strains differ from the H37Rv reference at the same site.
    """
    states = enumerate_states(K)
    weights = {}
    for g in states:
        n_alt = sum(g)
        if n_alt == 1:
            weights[g] = 1.0
        elif n_alt == K:
            weights[g] = 0.5
        else:
            weights[g] = 0.25
    total = sum(weights.values())
    return {g: w / total for g, w in weights.items()}


# --------------------------------------------------------------------------
# Core simulation
# --------------------------------------------------------------------------

@dataclass
class SimData:
    """One simulated sample."""

    config: SimConfig
    states: list[tuple[int, ...]]        # state space, index order used throughout
    pos: np.ndarray                      # (n,) genomic position, sorted
    depth: np.ndarray                    # (n,) total depth D_i
    alt: np.ndarray                      # (n,) ALT count B_i
    true_state_idx: np.ndarray           # (n,) index into `states`
    p_hat: np.ndarray                    # (n,) expected ALT fraction used to draw B
    is_subclonal: np.ndarray | None = None   # (n,) True where ALT sits in only
                                             # part of one strain's population
    subclonal_w: np.ndarray | None = None    # (n,) within-strain fraction; 1.0
                                             # at clonal sites
    linkage: list = field(default_factory=list)
    # linkage entries: (i, j, counts) where counts is a 2x2 array
    # counts[a, b] = number of read pairs showing allele a at site i, b at site j

    @property
    def n_sites(self) -> int:
        return len(self.pos)

    @property
    def baf(self) -> np.ndarray:
        return self.alt / np.maximum(self.depth, 1)

    def true_states(self) -> list[tuple[int, ...]]:
        return [self.states[k] for k in self.true_state_idx]


def expected_baf(state: tuple[int, ...], pi, error_rate: float) -> float:
    """TBtypeR Eq. 1: expected ALT fraction for a phase state."""
    p = float(np.dot(np.asarray(pi, dtype=float), np.asarray(state, dtype=float)))
    return p * (1.0 - error_rate) + (1.0 - p) * error_rate


def simulate(config: SimConfig) -> SimData:
    rng = np.random.default_rng(config.seed)
    K = config.K
    states = enumerate_states(K)
    state_index = {g: i for i, g in enumerate(states)}

    prior = config.state_prior or default_state_prior(K)
    prior_vec = np.array([prior[g] for g in states], dtype=float)
    prior_vec = prior_vec / prior_vec.sum()

    # --- site positions -----------------------------------------------------
    pos = np.sort(rng.choice(config.genome_length, size=config.n_sites, replace=False))

    # --- true phase states --------------------------------------------------
    true_idx = rng.choice(len(states), size=config.n_sites, p=prior_vec)

    # --- depth --------------------------------------------------------------
    if config.depth_dispersion is None:
        depth = rng.poisson(config.mean_depth, size=config.n_sites)
    else:
        # NB parameterised by mean and shape r: var = mu + mu^2 / r
        r = float(config.depth_dispersion)
        p_nb = r / (r + config.mean_depth)
        depth = rng.negative_binomial(r, p_nb, size=config.n_sites)

    keep = depth >= config.min_depth
    pos, true_idx, depth = pos[keep], true_idx[keep], depth[keep]

    # --- within-strain (subclonal) variation --------------------------------
    n = len(pos)
    pi_arr = np.asarray(config.pi, dtype=float)
    w = np.ones(n)
    is_sub = np.zeros(n, dtype=bool)

    if config.subclonal_rate > 0:
        # A site can only be subclonal if at least one strain carries ALT; pick
        # one such strain and shrink its contribution to a fraction w of its
        # population.
        cand = rng.random(n) < config.subclonal_rate
        lo, hi = config.subclonal_range
        for i in np.where(cand)[0]:
            g = np.asarray(states[true_idx[i]])
            carriers = np.where(g == 1)[0]
            if len(carriers) == 0:
                continue
            k = rng.choice(carriers)
            w[i] = rng.uniform(lo, hi)
            is_sub[i] = True
            # store which strain was shrunk by folding it into p below
            g_eff = g.astype(float).copy()
            g_eff[k] = w[i]
            # p for this site uses the shrunken carrier
            p_true_i = float(np.dot(pi_arr, g_eff))
            w[i] = p_true_i  # reuse slot to carry the true ALT fraction

    # --- ALT counts ---------------------------------------------------------
    p_true = np.array(
        [
            w[i] if is_sub[i]
            else float(np.dot(pi_arr, np.asarray(states[true_idx[i]], dtype=float)))
            for i in range(n)
        ]
    )
    e = config.error_rate
    p_hat = p_true * (1.0 - e) + (1.0 - p_true) * e
    alt = rng.binomial(depth, p_hat)

    data = SimData(
        config=config,
        states=states,
        pos=pos,
        depth=depth,
        alt=alt,
        true_state_idx=true_idx,
        p_hat=p_hat,
        is_subclonal=is_sub,
        subclonal_w=p_true,
    )
    data.linkage = _simulate_linkage(data, rng)
    return data


def simulate_from_states(
    pos,
    true_states,
    config: SimConfig,
) -> SimData:
    """
    Generate read counts for a GIVEN set of positions and true phase states,
    instead of drawing both from a prior.

    This is the entry point used for the barcode-derived analysis, where `pos`
    and `true_states` come from a real pair of MTBC lineages (see barcode.py)
    rather than from assumed values. Depth, sequencing error, subclonality and
    read linkage are generated exactly as in `simulate`, so the two analyses
    differ ONLY in where the sites and phase states came from.
    """
    rng = np.random.default_rng(config.seed)
    pos = np.asarray(pos)
    order = np.argsort(pos)
    pos = pos[order]
    true_states = [tuple(true_states[i]) for i in order]

    states = enumerate_states(config.K)
    index = {g: i for i, g in enumerate(states)}
    true_idx = np.array([index[g] for g in true_states])

    # --- depth ---
    n = len(pos)
    if config.depth_dispersion is None:
        depth = rng.poisson(config.mean_depth, size=n)
    else:
        r = float(config.depth_dispersion)
        depth = rng.negative_binomial(r, r / (r + config.mean_depth), size=n)

    keep = depth >= config.min_depth
    pos, true_idx, depth = pos[keep], true_idx[keep], depth[keep]
    n = len(pos)

    # --- subclonality (off by default) ---
    pi_arr = np.asarray(config.pi, dtype=float)
    is_sub = np.zeros(n, dtype=bool)
    p_true = np.array(
        [float(pi_arr @ np.asarray(states[k], dtype=float)) for k in true_idx]
    )
    if config.subclonal_rate > 0:
        cand = rng.random(n) < config.subclonal_rate
        lo, hi = config.subclonal_range
        for i in np.where(cand)[0]:
            g = np.asarray(states[true_idx[i]])
            carriers = np.where(g == 1)[0]
            if len(carriers) == 0:
                continue
            k = rng.choice(carriers)
            g_eff = g.astype(float).copy()
            g_eff[k] = rng.uniform(lo, hi)
            p_true[i] = float(pi_arr @ g_eff)
            is_sub[i] = True

    e = config.error_rate
    p_hat = p_true * (1.0 - e) + (1.0 - p_true) * e
    alt = rng.binomial(depth, p_hat)

    data = SimData(
        config=config,
        states=states,
        pos=pos,
        depth=depth,
        alt=alt,
        true_state_idx=true_idx,
        p_hat=p_hat,
        is_subclonal=is_sub,
        subclonal_w=p_true,
    )
    data.linkage = _simulate_linkage(data, rng)
    return data


def _simulate_linkage(data: SimData, rng) -> list:
    """
    Generate read-pair linkage observations for site pairs within one insert.

    For each spanning read pair we draw the strain of origin from pi, read off
    that strain's alleles at both sites, and apply independent basecall error.
    The result is a 2x2 contingency table of observed allele pairs.
    """
    cfg = data.config
    pi = np.asarray(cfg.pi, dtype=float)
    e = cfg.error_rate
    out = []

    pos = data.pos
    n = len(pos)
    j = 0
    for i in range(n):
        if j <= i:
            j = i + 1
        while j < n and pos[j] - pos[i] <= cfg.insert_size:
            # Expected number of read pairs spanning both sites: scales with
            # local depth and falls off as the gap approaches the insert size.
            gap = pos[j] - pos[i]
            span_frac = max(0.0, 1.0 - gap / cfg.insert_size)
            lam = 0.5 * (data.depth[i] + data.depth[j]) * span_frac
            n_pairs = rng.poisson(lam)
            if n_pairs > 0:
                gi = np.asarray(data.states[data.true_state_idx[i]])
                gj = np.asarray(data.states[data.true_state_idx[j]])
                origin = rng.choice(len(pi), size=n_pairs, p=pi)
                ai = gi[origin]
                aj = gj[origin]
                # basecall error flips an allele with probability e
                ai = np.where(rng.random(n_pairs) < e, 1 - ai, ai)
                aj = np.where(rng.random(n_pairs) < e, 1 - aj, aj)
                counts = np.zeros((2, 2), dtype=int)
                np.add.at(counts, (ai, aj), 1)
                out.append((i, j, counts))
            j += 1
    return out


# --------------------------------------------------------------------------
# Identifiability diagnostic
# --------------------------------------------------------------------------

def state_separation(config: SimConfig) -> dict:
    """
    Report the expected BAF of every phase state and the minimum gap between
    any two of them.

    When two states share an expected BAF the model CANNOT distinguish them at
    any sequencing depth: the difference is not statistical but structural.
    This is what happens at pi = (0.5, 0.5), where a variant private to strain 1
    and a variant private to strain 2 both sit at BAF 0.5.
    """
    states = enumerate_states(config.K)
    bafs = {g: expected_baf(g, config.pi, config.error_rate) for g in states}
    vals = sorted(bafs.values())
    gaps = [b - a for a, b in zip(vals[:-1], vals[1:])]
    return {
        "expected_baf": bafs,
        "min_gap": min(gaps) if gaps else float("nan"),
        "identifiable": (min(gaps) if gaps else 1.0) > 1e-9,
    }


def linkage_summary(data: SimData) -> dict:
    """How much read linkage actually exists -- the sparsity is the point."""
    linked_sites = set()
    for i, j, _ in data.linkage:
        linked_sites.add(i)
        linked_sites.add(j)
    return {
        "n_sites": data.n_sites,
        "n_linked_pairs": len(data.linkage),
        "n_sites_in_any_pair": len(linked_sites),
        "frac_sites_linked": len(linked_sites) / max(data.n_sites, 1),
    }
