# Phasing non-barcode variants onto strains in mixed TB infections

Himani Yarlagadda — AM 99r, Fall 2026

```bash
pip install -r requirements.txt
jupyter lab
```

Run the notebooks `01` through `04` in order. Each is saved with its outputs
already executed, so they can also be read without running anything. Figures and
tables are written to `results/`.

---

## Modules

Imported by the notebooks.

**`simulator.py`**
Generates mixed-infection read counts with known ground-truth phase. Draws a
true phase state per site, converts it to an expected ALT fraction via the
TBtypeR binomial model, and samples an ALT count at a simulated depth. Also
emits read-pair linkage tables and optional subclonal variants.
`simulate()` draws sites from a prior; `simulate_from_states()` takes positions
and phase states as given.

**`model_a.py`**
The per-site Bayesian classifier. Computes a posterior over phase states from
the ALT count and depth, with an UNRESOLVED state so the model can abstain.
`classify()` additionally separates abstentions into AMBIGUOUS and SUBCLONAL.

**`barcode.py`**
Reads the TBtypeR SNP barcode and reconstructs the phylogeny from
`parent_phylotype`. Walking a phylotype to the root gives the SNPs it inherits;
comparing two phylotypes gives their true phase state at every barcode
position. `sample_pairs()` draws random usable lineage pairs.

---

## Notebooks

**`01_section1_figures.ipynb`**
Simulation 1 — simulation with an assumed phase-state prior at uniformly
scattered positions.
→ `fig1_identifiability.png`, `fig2_performance.png`, `fig3_calibration.png`,
`fig4_subclonal.png`, `results_grid.csv`

**`02_section2_figures.ipynb`**
Simulation 2 — the same analysis with phase states and positions taken from
random real lineage pairs in the barcode.
→ `fig5_lineage_priors.png`, `fig6_real_performance.png`,
`section2_pairs.csv`, `section2_performance.csv`

**`03_sensitivity.ipynb`**
Generates data under correct values and hands the model wrong ones, for both
fixed inputs: the state prior, and TBtypeR's mixture proportions.
→ `sensitivity_prior.csv`, `sensitivity_pi.csv`

**`04_identifiability.ipynb`**
Analytic, no simulation. Minimum separation between phase states as the number
of strains grows, the degeneracy of TBtypeR's 3:2:1 trio ratio, and the
distribution of separations for random three-strain mixtures.
→ `identifiability_k.csv`

---

## Data

**`tbt_panel.csv`** — the TBtypeR SNP barcode, 10,903 sites across 164 MTBC
phylotypes. Exported unchanged from `data/tbt_panel.rda` in
[github.com/bahlolab/TBtypeR](https://github.com/bahlolab/TBtypeR).

---

## Reference

Munro JE, Coussens AK, Bahlo M. TBtypeR: Sensitive detection and sublineage
classification of *Mycobacterium tuberculosis* complex mixed-strain infections.
*Communications Biology.* 2025;8:260.
