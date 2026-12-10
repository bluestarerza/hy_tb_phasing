"""
Model A -- per-site Bayesian phase classifier (baseline).

For each variant site independently, compute the posterior over phase states
g in {0,1}^K given the observed ALT count B and depth D, using the TBtypeR
binomial emission model (Munro et al. 2025, Eqs. 1-2):

    p_hat(g) = (sum_k pi_k g_k)(1 - e) + (1 - sum_k pi_k g_k) e
    P(B | D, g) = Binomial(B; D, p_hat(g))

    posterior(g) ∝ prior(g) * P(B | D, g)

An additional UNRESOLVED state carries a flat emission over B in {0..D}
(likelihood 1/(D+1)), so that sites the data cannot discriminate are absorbed
rather than being forced into a confident wrong call.

There is deliberately NO chain here. Model A is the control against which the
block HMM (Model B) is measured: because MTBC is clonal and non-recombining,
phase assignment carries no genomic autocorrelation, so the only information a
chain can add is read linkage. Model B must therefore match Model A at
unlinked sites and beat it only inside linked blocks.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import binom

from simulator import default_state_prior, enumerate_states, expected_baf


UNRESOLVED = "unresolved"


class PerSiteClassifier:
    """Per-site Bayesian classifier over phase states."""

    def __init__(
        self,
        pi,
        error_rate: float = 0.005,
        state_prior: dict | None = None,
        unresolved_prior: float = 0.05,
    ):
        """
        Parameters
        ----------
        pi : sequence of float
            Strain proportions, as estimated by TBtypeR. Held fixed.
        error_rate : float
            Basecalling error e, as estimated by TBtypeR.
        state_prior : dict or None
            Prior over phase states; defaults to favouring strain-private
            variants.
        unresolved_prior : float
            Prior mass given to the flat UNRESOLVED state. Raising it makes the
            model abstain more readily.
        """
        self.pi = np.asarray(pi, dtype=float)
        self.K = len(self.pi)
        self.error_rate = float(error_rate)
        self.states = enumerate_states(self.K)
        self.unresolved_prior = float(unresolved_prior)

        prior = state_prior or default_state_prior(self.K)
        p = np.array([prior[g] for g in self.states], dtype=float)
        p = p / p.sum() * (1.0 - self.unresolved_prior)
        # last entry of the prior vector is the UNRESOLVED state
        self.log_prior = np.log(np.concatenate([p, [self.unresolved_prior]]))

        # expected ALT fraction per state, used by the emission model
        self.p_hat = np.array(
            [expected_baf(g, self.pi, self.error_rate) for g in self.states]
        )

    @property
    def labels(self) -> list:
        return list(self.states) + [UNRESOLVED]

    # -- emissions ---------------------------------------------------------

    def log_emission(self, alt: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """
        Log P(B_i | D_i, state) for every site and state.

        Returns an (n_sites, n_states + 1) array; the final column is the flat
        UNRESOLVED emission.
        """
        alt = np.asarray(alt)
        depth = np.asarray(depth)
        # (n, S) binomial log-pmf
        loglik = binom.logpmf(alt[:, None], depth[:, None], self.p_hat[None, :])
        flat = -np.log(depth + 1.0)[:, None]
        return np.concatenate([loglik, flat], axis=1)

    # -- inference ---------------------------------------------------------

    def posterior(self, alt: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Posterior over states for each site. Shape (n_sites, n_states + 1)."""
        log_post = self.log_emission(alt, depth) + self.log_prior[None, :]
        log_post -= log_post.max(axis=1, keepdims=True)
        post = np.exp(log_post)
        return post / post.sum(axis=1, keepdims=True)

    def call(
        self,
        alt: np.ndarray,
        depth: np.ndarray,
        min_posterior: float = 0.9,
    ) -> dict:
        """
        Assign each site to a phase state, abstaining where the posterior is
        diffuse or the UNRESOLVED state wins.

        Returns
        -------
        dict with:
            posterior   (n, S+1) posterior matrix
            call_idx    (n,) index into self.labels; -1 where abstained
            confidence  (n,) posterior mass on the chosen state
            abstained   (n,) bool
        """
        post = self.posterior(alt, depth)
        best = post.argmax(axis=1)
        conf = post[np.arange(len(best)), best]

        is_unresolved = best == len(self.states)
        abstained = is_unresolved | (conf < min_posterior)

        call_idx = np.where(abstained, -1, best)
        return {
            "posterior": post,
            "call_idx": call_idx,
            "confidence": conf,
            "abstained": abstained,
        }

    # -- why a site was not called ------------------------------------------

    def consistency(self, alt: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """
        Two-sided exact binomial p-value of the observed ALT count under each
        phase state: 2 x min(P(X <= B), P(X >= B)), capped at 1.

        A small p-value means the count is incompatible with that state.
        Shape (n_sites, n_states).
        """
        alt = np.asarray(alt)[:, None]
        depth = np.asarray(depth)[:, None]
        p = self.p_hat[None, :]
        lower = binom.cdf(alt, depth, p)
        upper = binom.sf(alt - 1, depth, p)
        return np.minimum(1.0, 2.0 * np.minimum(lower, upper))

    def classify(
        self,
        alt: np.ndarray,
        depth: np.ndarray,
        min_posterior: float = 0.9,
        alpha: float = 0.01,
    ) -> dict:
        """
        Call each site, and where it cannot be called, say WHY.

        The plain `call` method lumps every uncalled site into one bucket. That
        hides a real distinction:

        ASSIGNED    one phase state carries enough posterior mass.

        AMBIGUOUS   the count is compatible with two or more states but the
                    posterior is split between them. This is the identifiability
                    failure -- at 50/50 the states (1,0) and (0,1) predict the
                    SAME frequency, so no depth resolves it.

        SUBCLONAL   the count is compatible with NO state at all. The phase
                    state space assumes each strain is clonal; a variant present
                    in only part of one strain's population has a frequency that
                    falls off that ladder. Flagging these is the point: they are
                    candidate within-strain variants, not phasing failures, and
                    in Mtb they are often exactly the drug-resistance mutations
                    that arose during treatment.

        `direction` distinguishes SUBCLONAL sites sitting BELOW every state from
        those sitting BETWEEN two states.
        """
        res = self.call(alt, depth, min_posterior=min_posterior)
        pvals = self.consistency(alt, depth)
        compatible = pvals > alpha
        n_compatible = compatible.sum(axis=1)

        off_ladder = n_compatible == 0
        category = np.where(
            ~res["abstained"], "ASSIGNED",
            np.where(off_ladder, "SUBCLONAL", "AMBIGUOUS"),
        )

        baf = np.asarray(alt) / np.maximum(np.asarray(depth), 1)
        direction = np.where(
            ~off_ladder, "",
            np.where(baf < self.p_hat.min(), "below_all_states", "between_states"),
        )

        res.update({
            "category": category,
            "direction": direction,
            "state_pvalues": pvals,
            "n_compatible_states": n_compatible,
        })
        return res


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def evaluate(result: dict, true_state_idx: np.ndarray) -> dict:
    """
    Accuracy among sites the model was willing to call, plus abstention rate.

    Reporting accuracy WITHOUT the abstention rate would be misleading: a model
    can reach high accuracy simply by refusing every hard site.
    """
    called = ~result["abstained"]
    n = len(true_state_idx)
    n_called = int(called.sum())
    correct = int((result["call_idx"][called] == true_state_idx[called]).sum())
    return {
        "n_sites": n,
        "n_called": n_called,
        "abstention_rate": 1.0 - n_called / n if n else float("nan"),
        "accuracy_on_called": correct / n_called if n_called else float("nan"),
        "accuracy_overall": correct / n if n else float("nan"),
    }


def calibration(result: dict, true_state_idx: np.ndarray, n_bins: int = 10) -> dict:
    """
    Do sites reported at confidence ~c come out right ~c of the time?

    This is the direct test of the 'reports posterior confidence' claim: a
    well-calibrated model is usable even where its accuracy is modest, because
    the downstream user can threshold on confidence.
    """
    called = ~result["abstained"]
    conf = result["confidence"][called]
    hit = (result["call_idx"][called] == true_state_idx[called]).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)

    mean_conf, mean_acc, counts = [], [], []
    for b in range(n_bins):
        m = idx == b
        counts.append(int(m.sum()))
        mean_conf.append(float(conf[m].mean()) if m.any() else np.nan)
        mean_acc.append(float(hit[m].mean()) if m.any() else np.nan)
    return {
        "bin_centres": (edges[:-1] + edges[1:]) / 2,
        "mean_confidence": np.array(mean_conf),
        "mean_accuracy": np.array(mean_acc),
        "counts": np.array(counts),
    }
