# Protein Surface Similarity Pipeline

**Version:** 2.0 | **Python:** 3.9+ | **Purpose:** IgG cross-reactivity prediction

Computes a surface similarity score **S ∈ [0, 1]** between a reference protein and one or more test proteins by comparing their solvent-accessible surfaces. Designed to predict whether an antibody raised against the reference will cross-react with each test protein.

**Core formula:** `S = COV × Q_norm`
- **COV** — what fraction of the reference's surface is still exposed in the test protein
- **Q_norm** — how chemically similar the amino acids are at those shared surface positions

Supports **pair mode** (one reference vs one test) and **batch mode** (one reference vs N test proteins), with full diagnostic CSV outputs, plots (PNG + SVG), and a per-run log.

---

## 1. Installation

```bash
cd protein_surface_similarity

# Create and activate a dedicated virtual environment (recommended)
pyenv virtualenv 3.11.8 pssenv && pyenv activate pssenv

# Install all dependencies
pip install -e .
```

**Dependencies** (installed automatically):

| Package | Purpose |
|---|---|
| `biopython >= 1.80` | PDB parsing, sequence alignment |
| `freesasa >= 2.1.0` | SASA computation (primary) |
| `numpy`, `pandas` | Numerics and tabular data |
| `matplotlib`, `seaborn` | Plots |
| `click >= 8.1` | CLI |
| `pytest` | Test runner |

---

## 2. TM-align (Optional Structure Alignment)

TM-align enables structure-based alignment, which is more accurate than sequence alignment for divergent proteins. The pipeline auto-detects it and falls back to sequence alignment silently if absent.

```bash
# Download from: https://zhanggroup.org/TM-align/
sudo cp TMalign /usr/local/bin/ && chmod +x /usr/local/bin/TMalign
```

Force a specific method: `--alignment-method structure` or `--alignment-method sequence`

---

## 3. Quick Start

```bash
# Pair mode: compare a reference against one test protein
python -m surface_similarity pair \
  --ref reference.pdb \
  --test candidate.pdb \
  --output-dir ./results

# With a known epitope (computes S_epitope in addition to S_global)
python -m surface_similarity pair \
  --ref reference.pdb \
  --test candidate.pdb \
  --epitope epitope.tsv \
  --output-dir ./results

# Batch mode: compare reference against a panel of test proteins
python -m surface_similarity batch \
  --ref reference.pdb \
  --tests ./test_proteins/ \
  --output-dir ./results/batch_run

# Batch with a manifest TSV
python -m surface_similarity batch \
  --ref reference.pdb \
  --tests panel_manifest.tsv \
  --epitope epitope.tsv \
  --output-dir ./results/batch_run
```

**Expected output structure (pair mode):**
```
results/
├── summary.json              # S_global, COV, Q_norm, top divergent positions
├── per_residue_scores.csv    # Per-residue scores and annotations
├── charge_map.csv            # Surface charge comparison
├── run.log                   # Runtime log with alignment stats and warnings
└── plots/
    ├── per_residue_track.png/svg
    ├── top_divergent.png/svg
    ├── score_decomposition.png/svg
    ├── sasa_scatter.png/svg
    └── charge_map.png/svg
```

All plots are saved as both **PNG** (screen) and **SVG** (vector, publication quality).

---

## 4. CLI Reference

---

### `pair` — compare one reference against one test protein

```bash
python -m surface_similarity pair [OPTIONS]
```

#### Input

| Flag | Default | Description |
|---|---|---|
| `--ref <path>` | — | PDB file for the **reference** protein (the one the antibody was raised against). |
| `--test <path>` | — | PDB file for the **test** protein (the candidate to check for cross-reactivity). |
| `--ref-chain <id>` | `A` | Chain ID to use from the reference PDB. |
| `--test-chain <id>` | `A` | Chain ID to use from the test PDB. |
| `--sasa-ref <path>` | — | Pre-computed SASA table for the reference (CSV/TSV). Use instead of `--ref` if SASA is already available. |
| `--sasa-test <path>` | — | Pre-computed SASA table for the test protein. |
| `--epitope <path>` | — | TSV file listing which residue numbers in the reference form the binding epitope. When provided, computes **S_epitope** — the score restricted to those positions only. Highly recommended if the epitope is known. |

---

### `batch` — compare one reference against N test proteins

```bash
python -m surface_similarity batch [OPTIONS]
```

#### Input

| Flag | Default | Description |
|---|---|---|
| `--ref <path>` | *required* | PDB file for the reference protein. |
| `--tests <path>` | *required* | Either a **directory** of `.pdb` files, or a **TSV manifest** listing test proteins explicitly (see §5). |
| `--ref-chain <id>` | `A` | Chain ID for the reference. |
| `--epitope <path>` | — | Epitope file applied to every test protein in the batch. |

---

### Shared options (apply to both `pair` and `batch`)

#### Surface classification — how "surface-exposed" is defined

| Flag | Default | Description |
|---|---|---|
| `--threshold <float>` | `30.0` | SASA cutoff that separates **surface-exposed** from **buried** residues. Residues below this value are excluded from scoring entirely — they are considered inaccessible to the antibody. With `--threshold-type absolute` this is in Å²; with `--threshold-type relative` it is a fraction (0–1). Raise this to be more strict (fewer surface residues); lower it to include borderline residues. |
| `--threshold-type` | `absolute` | `absolute` = raw SASA in Å² (recommended). `relative` = SASA as fraction of the maximum possible SASA for that amino acid type (useful for size-normalised comparisons). |
| `--partial-zone` | off | When enabled, residues with rSASA between 0.10–0.20 are included with half weight (0.5) instead of being hard-excluded. Softens the buried/exposed boundary. |

#### Scoring

| Flag | Default | Description |
|---|---|---|
| `--components <list>` | `cov,q` | Which scoring components to include. **Default `cov,q` is recommended for cross-reactivity.** Options: `cov` (surface coverage), `q` (substitution quality at shared positions), `t` (topology penalty for residues buried in test but exposed in reference). Add `t` only if topology changes are important for your use case. |
| `--alpha <float>` | `1.0` | Balance between Q and T when both are active: `S = COV × (alpha·Q + (1-alpha)·T)`. Default 1.0 means T is completely ignored even if `t` is in `--components`. Lower alpha to weight topology change more. Only relevant when `--components cov,q,t`. |
| `--sasa-weighted` | off | By default, all surface residues count equally regardless of how exposed they are (SASA is a binary threshold only). Set this flag to weight each residue proportionally to its SASA value — more exposed residues contribute more. Use with caution: SASA from static crystal structures has uncertainty, and antibody contacts are determined by the antibody geometry, not by how exposed a residue is in the free antigen. |
| `--mode` | `baseline` | `baseline` (recommended for cross-reactivity): COV = shared surface / reference surface. New residues exposed only in the test protein do not affect COV — an antibody raised against the reference does not care about them. `symmetric`: COV = shared surface / (reference + test), penalising gains and losses equally. |

#### Alignment

| Flag | Default | Description |
|---|---|---|
| `--alignment-method` | `auto` | `auto` = use TM-align if available, else sequence alignment. `sequence` = always sequence-only (faster). `structure` = require TM-align (error if not found). |

#### SASA computation

| Flag | Default | Description |
|---|---|---|
| `--probe-radius <float>` | `1.4` | Probe radius in Å for SASA computation. 1.4 Å = water. Rarely needs changing. |
| `--include-hetero` | off | Include HETATM records (ligands, modified residues) in SASA computation. |

#### Output

| Flag | Default | Description |
|---|---|---|
| `--matrix <path>` | auto-detected | Path to the surface substitution matrix CSV. Defaults to the bundled `surface_matrix.csv`. |
| `--top-n <int>` | `10` | Number of most-divergent positions to highlight in plots and `summary.json`. Ranked by `s_i` (most negative first). |
| `--no-plots` | off | Skip all plot generation (faster for large batches). |
| `--output-dir <path>` | `./results` | Output directory. Created automatically. In batch mode each test protein gets a subdirectory; batch summaries go into `output-dir/batch/`. |

---

### `matrix-info` — inspect the substitution matrix

```bash
python -m surface_similarity matrix-info --matrix surface_matrix.csv
```

Prints matrix statistics and validates all invariants (symmetry, diagonal = 1, entries in [−1,1], all buried penalties ≤ 0). Run this after any edits to the matrix.

---

## 5. Input Formats

### PDB files

Standard PDB format, one chain per run. Specify chain with `--ref-chain` / `--test-chain`. Non-standard residues are mapped to standard equivalents automatically; unmappable residues are treated as gaps.

### Pre-computed SASA table

Required columns: `residue_number`, `chain_id`, `amino_acid`, `sasa` (Å²).

```
residue_number  chain_id  amino_acid  sasa
1               A         K           85.0
2               A         A           15.0
```

### Epitope file (TSV)

Required columns: `residue_number`, `chain_id`.

```
residue_number  chain_id
42              A
78              A
```

### Test protein manifest (TSV, batch mode)

| Column | Required | Description |
|---|---|---|
| `name` | yes | Label used in all outputs |
| `pdb` | yes | Path to PDB (relative to manifest location) |
| `chain` | no | Chain ID (overrides `--ref-chain`) |
| `group` | no | Grouping label for batch plots |

---

## 6. The Surface Substitution Matrix

`surface_matrix.csv` — a **21×21 symmetric matrix** (20 amino acids + `b`, the buried pseudo-residue) encoding how similar two amino acids are when they appear at a surface position.

**Conventions:**
- `M(a, a) = 1.0` — identical amino acid, maximum similarity
- `M(a, b) ≤ 0` — penalty when a surface residue becomes buried (or vice versa)
- All entries ∈ [−1, 1]

**Current values** (bootstrapped from BLOSUM62, then domain-refined):
- Charge-reversing substitutions (K↔E, R↔D, etc.): **−0.9** — severe penalty, likely to disrupt antibody binding
- Conservative same-charge substitutions (K↔R, D↔E): **+0.8**

**To update the matrix:**
```bash
# 1. Edit surface_matrix.csv
# 2. Validate all invariants:
python -m surface_similarity matrix-info
```

---

## 7. Output Guide

| File | When to use |
|---|---|
| `summary.json` | Quick overview; S_global, COV, Q_norm; top divergent positions; charge summary |
| `per_residue_scores.csv` | Full per-residue analysis; s_i scores, regimes, SASA, charge, epitope flags |
| `charge_map.csv` | Surface charge by position; charge reversals listed |
| `run.log` | Debugging; alignment stats; SASA engine used; all warnings |
| `plots/per_residue_track` | Scan the full surface for divergent hotspots; SASA strip below |
| `plots/top_divergent` | Immediately see the N worst positions; negative bars = divergent |
| `plots/score_decomposition` | Understand which component drives S |
| `plots/sasa_scatter` | Identify topology changes (burial/exposure shifts) |
| `plots/charge_map` | Surface charge distribution; charge reversals highlighted |
| `batch/batch_summary.csv` | Ranked panel table; input for downstream prioritisation |
| `batch/plots/batch_ranking` | Visual ranking of all test proteins by S_global |
| `batch/plots/batch_component_heatmap` | COV vs Q_norm per test protein at a glance |
| `batch/plots/batch_per_residue_heatmap` | Which positions are consistently divergent across the panel |

---

## 8. Score Interpretation

**S ∈ [0, 1]:** Higher = more similar surface → higher cross-reactivity expected.

| S value | Interpretation |
|---|---|
| 1.0 | Identical surface (same sequence, same exposure) |
| 0.8–1.0 | Highly similar; cross-reactivity likely |
| 0.5–0.8 | Moderate similarity; partial cross-reactivity possible |
| < 0.5 | Substantially divergent; cross-reactivity unlikely |

> **Important:** These ranges are qualitative guides. Calibrate against your own experimental binding data for quantitative thresholds.

**Component meanings:**

- **COV** — fraction of the reference's surface residues that are also surface-exposed in the test protein. Drops when the test protein buries previously exposed residues. An antibody raised against the reference cannot bind residues that are buried in the test.
- **Q_norm** — quality of amino acid substitutions at shared surface positions (both proteins exposed). Captures whether the amino acids at those positions are chemically compatible with the same antibody contacts. Uses the surface substitution matrix.
- **T_norm** — optional. Penalises reference surface residues that become buried in the test (regime B). T_norm = 1.0 means no topology change. Enable with `--components cov,q,t`.

**Per-residue CSV columns:**

| Column | Meaning |
|---|---|
| `aa_ref` / `aa_test` | Amino acid one-letter code at this alignment position |
| `regime` | `A` = exposed in both, `B` = ref only, `C` = test only, `buried` = buried in both |
| `s_i` | Substitution score ∈ [−1, 1] from the matrix. −1 = maximally divergent, 1 = identical |
| `weighted_contribution` | `weight × s_i`. Negative = this position contributes to surface divergence |
| `charge_change` | Formal charge difference (test − ref). Large negatives = charge reversal |
| `glycosylation_risk` | `True` if this Asn is in an N-X-S/T sequon (X ≠ Pro) on the surface — potential glycosylation site that could mask the epitope |
| `in_epitope` | `True` if this position is in the user-defined epitope region |

**Top divergent positions:** Residues with the most negative `s_i` are most responsible for surface divergence. These are the positions to inspect first when interpreting a cross-reactivity result.

---

## 9. Tests

```bash
cd protein_surface_similarity
pytest tests/ -v
```

77 tests covering: matrix invariants, identical pair → S = 1.0, charge reversal scoring, regime classification, batch mode, per-variant failure isolation, and all plots.

---

## 10. Scientific Limitations

This tool provides a **first-pass screening score**, not a quantitative binding affinity prediction. Key limitations:

1. **The substitution matrix is not empirically trained.** Current values are BLOSUM62-bootstrapped with manual domain adjustments. Ideally, train on deep mutational scanning or neutralisation assay data.
2. **No null model.** A score of S = 0.7 is only interpretable relative to a background distribution for proteins at that sequence identity. A bootstrap null distribution is not yet implemented.
3. **SASA from monomer structure.** If your protein forms a complex (dimer, receptor-bound), some antibody-accessible surfaces may be incorrectly included or excluded. Compute SASA on the relevant biological assembly.
4. **Static structure.** SASA reflects a single crystal conformation. Flexible loops may be more or less exposed in solution.
