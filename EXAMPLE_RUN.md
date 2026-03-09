# Example Run — Walk-through with Explanation

This document runs the pipeline on small synthetic PDB fixtures (3-residue proteins from the test suite) and explains every number in the output. After reading this, you will understand exactly what the pipeline computes and why each option matters.

---

## What the fixtures contain

All PDB files used here come from `tests/fixtures/`.

| File | Sequence | Surface charges |
|------|----------|-----------------|
| `identical_pair/ref.pdb` | K–A–E | +1, 0, −1 (net 0) |
| `charge_reversal/ref.pdb` | K–A–E | same |
| `charge_reversal/variant.pdb` | **E**–A–E | −1, 0, −1 (net −2) |

Position 0 has a **K→E charge reversal** (lysine → glutamate). The other two residues are identical. All three residues are surface-exposed (SASA > 30 Å²) in both proteins.

---

## Run 1 — Default settings (`--components cov,q`)

```bash
python -m surface_similarity pair \
  --ref   tests/fixtures/identical_pair/ref.pdb \
  --test  tests/fixtures/charge_reversal/variant.pdb \
  --output-dir test_run/demo_run/run1_basic
```

**Result: `S_global = 0.6833`**

### What happened step by step

**1. SASA is computed (FreeSASA)**

Each residue in both proteins is assigned a raw SASA value (Å²) and a relative SASA (rSASA = raw/max-for-that-amino-acid).

| Pos | aa_ref | sasa_ref | aa_test | sasa_test | Regime |
|-----|--------|----------|---------|-----------|--------|
| 0   | K      | 206 Å²   | E       | 182 Å²    | A      |
| 1   | A      | 51 Å²    | A       | 54 Å²     | A      |
| 2   | E      | 183 Å²   | E       | 189 Å²    | A      |

All three residues are surface-exposed in **both** proteins (SASA > 30 Å²). This means:
- **Regime A** = exposed in reference AND test → scored normally
- No **Regime B** positions (ref exposed, test buried)
- No **Regime C** positions (test exposed, ref buried)

**2. Surface coverage (COV) is computed**

`COV = A_shared / R_ref = 3 / 3 = 1.0`

All reference surface residues are also exposed in the test protein — full coverage.

**3. Per-residue substitution scores (s_i) are looked up from the matrix**

| Pos | aa_ref → aa_test | s_i | Reason |
|-----|-----------------|-----|--------|
| 0   | K → E | **−0.90** | Charge reversal: positive → negative. The antibody's ionic contacts are broken. |
| 1   | A → A | **+1.00** | Identical amino acid — perfect match. |
| 2   | E → E | **+1.00** | Identical amino acid — perfect match. |

**4. Positional weights**

Default (`--sasa-weighted` is OFF): every surface residue gets weight = 1.0 regardless of exposure.

**5. Q_norm is computed**

```
Q_norm = mean(w_i × s_i)
       = (1.0 × −0.90 + 1.0 × 1.00 + 1.0 × 1.00) / 3
       = 1.10 / 3
       = 0.6833
```

Clipped to [0, 1] → **Q_norm = 0.6833**.

> The −0.90 from the charge reversal pulls the mean down, but the two identical positions counteract it. With more residues in a real protein this effect would be diluted.

**6. Final score**

```
S = COV × Q_norm = 1.0 × 0.6833 = 0.6833
```

### `summary.json` (annotated)

```json
{
  "version": "2.0",
  "scores": {
    "S_global": 0.6833,      ← final cross-reactivity score
    "COV":      1.0,          ← 100% of reference surface is exposed in test
    "Q_norm":   0.6833,       ← substitution quality at shared surface
    "T_norm":   1.0           ← no topology changes (T not active)
  },
  "charge_map_summary": {
    "ref_net_surface_charge":  0.0,
    "test_net_surface_charge": -2.0,
    "charge_difference":       -2.0,   ← test protein is 2 units more negative
    "charge_reversals": [
      { "position": 0, "ref_charge": 1.0, "test_charge": -1.0 }
    ]
  }
}
```

The **charge reversal at position 0** is flagged explicitly — K→E is a classic epitope-disrupting mutation.

---

## Run 2 — Including topology penalty (`--components cov,q,t --alpha 0.7`)

```bash
python -m surface_similarity pair \
  --ref   tests/fixtures/identical_pair/ref.pdb \
  --test  tests/fixtures/charge_reversal/variant.pdb \
  --components cov,q,t --alpha 0.7 \
  --output-dir test_run/demo_run/run2_with_topology
```

**Result: `S_global = 0.7783`**

### What changed?

When you activate `t`, the formula becomes:

```
S = COV × (alpha × Q_norm + (1 − alpha) × T_norm)
  = 1.0 × (0.7 × 0.6833 + 0.3 × 1.0)
  = 1.0 × (0.4783 + 0.3)
  = 0.7783
```

**T_norm = 1.0** because there are no topology changes — every reference surface residue is also surface-exposed in the test protein (COV = 1.0, no B-regime residues). So adding T does not penalise this pair.

In fact, T_norm = 1.0 inflates the score here: adding topology to the formula blends a perfect T_norm with a below-average Q_norm, giving a *higher* final S than run 1. This is why `--components cov,q` (the default) is more conservative for cross-reactivity screening — it purely reflects amino acid substitution quality.

**When should you activate `t`?**

When you expect your test proteins to differ significantly in fold — for example, comparing a structured reference against truncated, disordered, or heavily mutated variants where topology changes are the main driver of surface divergence.

---

## Run 3 — Charge reversal reference pair (`charge_reversal/ref.pdb`)

```bash
python -m surface_similarity pair \
  --ref   tests/fixtures/charge_reversal/ref.pdb \
  --test  tests/fixtures/charge_reversal/variant.pdb \
  --output-dir test_run/demo_run/run3_charge_reversal
```

**Result: `S_global = 0.6833`** (same as run 1 — both fixtures have the same K→E at position 0)

---

## Output files explained

```
test_run/demo_run/run1_basic/
├── summary.json            ← Top-level scores + charge summary + top divergent positions
├── per_residue_scores.csv  ← One row per aligned position (regime, s_i, charge, flags)
├── charge_map.csv          ← Surface positions with charge in ref and test
├── run.log                 ← Alignment details, SASA engine used, timing
└── plots/
    ├── per_residue_track.png/svg   ← s_i along the sequence, SASA sub-panel
    ├── top_divergent.png/svg       ← Bar chart of worst positions by s_i
    ├── score_decomposition.png/svg ← S, COV, Q_norm decomposition bars
    ├── sasa_scatter.png/svg        ← ref SASA vs test SASA scatter (topology view)
    └── charge_map.png/svg          ← Surface charge per position (ref vs test)
```

All plots are saved as **PNG** (for display) and **SVG** (vector, for publications or further editing).

---

## Choosing the right configuration

| Goal | Recommended flags |
|------|------------------|
| Quick screening of a large panel | `--components cov,q` (default), `--no-plots` |
| Known epitope available | add `--epitope epitope.tsv` |
| Proteins with significant fold differences | `--components cov,q,t --alpha 0.7` |
| Stricter surface definition | `--threshold 50` (raise threshold) |
| Proportional SASA weighting (advanced) | add `--sasa-weighted` |
| Force sequence alignment only | `--alignment-method sequence` |
| Publication figures | use the `.svg` outputs in `plots/` |

---

## Interpreting the per-residue CSV

```
position, aa_ref, aa_test, regime, s_i,  weighted_contribution, charge_change, glycosylation_risk
0,        K,      E,        A,     -0.90, -0.90,                -2.0,          False
1,        A,      A,        A,     +1.00, +1.00,                 0.0,          False
2,        E,      E,        A,     +1.00, +1.00,                 0.0,          False
```

- **`regime = A`** means the residue is surface-exposed in **both** proteins and was scored using the substitution matrix.
- **`s_i = −0.90`** at position 0 is the K→E charge reversal penalty from `surface_matrix.csv`.
- **`weighted_contribution = −0.90`** (= weight × s_i = 1.0 × −0.90) — this is what the top-divergent plot displays. More negative = this position contributes more to surface divergence.
- **`charge_change = −2.0`** at position 0: the test protein lost 2 units of formal charge at this position (K = +1 → E = −1).
- **`glycosylation_risk = False`**: no Asn in an N-X-S/T sequon at any surface position in this example.

---

## Validating the matrix

Run this any time you edit `surface_matrix.csv`:

```bash
python -m surface_similarity matrix-info
```

Expected output:
```
Matrix size: 21 × 21
Diagonal entries all 1.0: PASS
All entries in [-1, 1]:   PASS
Symmetry check:            PASS
Buried penalties <= 0:     PASS
```
