# Methodology — Detailed Technical Documentation

## 1. Physics-Based Acoustic Simulation

### 1.1 Acoustic Impedance Model

Every material has an acoustic impedance Z = ρ × c (density × speed of sound). The reflection coefficient at an air-material boundary is:

```
R = (Z_material - Z_air) / (Z_material + Z_air)
```

Since Z_air = 0.000413 MRayl and all solid materials have Z > 2 MRayl, reflection coefficients exceed 0.999 for all target materials. The discrimination therefore comes NOT from reflection amplitude but from **frequency-dependent attenuation** in the material wall.

### 1.2 Frequency-Dependent Attenuation

Ultrasonic attenuation in solids follows a power law:

```
α(f) = α₀ × fⁿ
```

where n is the **frequency exponent** — the key physical parameter that differs between material types:

- **PET (n = 1.8):** Semi-crystalline polymer with spherulite structures (1–10 μm). These cause strong Rayleigh scattering that scales as ~f². The 60 kHz signal loses dramatically more energy than 40 kHz.
- **Glass (n = 0.7):** Amorphous structure with primarily viscous absorption. Weak frequency dependence.
- **Aluminum (n = 0.5):** Polycrystalline metal with grain-boundary scattering. Minimal frequency dependence.
- **HDPE (n = 1.3):** Partially crystalline polymer. Moderate scattering from crystalline domains.

### 1.3 Effective Interaction Distance

For thin-walled containers (wall thickness w << wavelength λ), the ultrasound undergoes guided-wave behavior within the wall, effectively interacting with the material over a much longer path than a single wall transit:

```
d_eff = w × max(1, λ/w)
```

For PET at 40 kHz: λ = 2330/40000 = 58.25 mm, w = 0.3 mm → d_eff = 58.25 mm

The echo amplitude is then: A = exp(-α_eff × d_eff)

### 1.4 R_A Computation

```
R_A = A₆₀ / A₄₀ = exp(-α₆₀ × d_eff_60) / exp(-α₄₀ × d_eff_40)
```

Results: PET = 0.3437, Glass = 1.0094, Aluminum = 1.0054, HDPE = 0.6914

## 2. Synthetic Dataset Generation

### 2.1 Parameterization

Each of the 13 features for each of the 7 classes is defined by a (mean, std) Gaussian distribution. The means are derived from the physics simulation. The standard deviations represent 10–15% coefficient of variation, modeling:

- ADC quantization noise
- Amplifier thermal noise
- Temperature fluctuations (±5°C)
- Manufacturing variation in container wall thickness
- Positioning variation in the detection chamber

### 2.2 Physical Constraints

Generated samples are clipped to physically valid ranges:
- Amplitudes A₄₀, A₆₀, R_A: [0.01, 1.0]
- Attenuation coefficients, Q-factor, τ, f_res: [0.1, ∞)
- ΔA: [0.0, 1.0]

### 2.3 Dataset Size

700 samples (100 per class × 7 classes). This is sufficient for:
- Random Forest with 50 trees of depth 8 (~12,750 leaf nodes max, but Gini pruning keeps actual complexity much lower)
- 5-fold CV with 140 test samples per fold (20 per class)
- Statistical significance of accuracy differences > 2%

## 3. Machine Learning Pipeline

### 3.1 Preprocessing

StandardScaler: z-score normalization (x - μ) / σ, fitted on training data only (via Pipeline).

### 3.2 Random Forest Configuration

- `n_estimators=50`: 50 independent decision trees
- `max_depth=8`: Maximum 8 sequential decisions per tree (prevents overfitting)
- `criterion='gini'`: Splits chosen by Gini impurity reduction
- `max_features='sqrt'`: Each split considers √13 ≈ 3.6 → 4 random features
- `bootstrap=True`: Each tree trained on ~63.2% of data (with replacement)

### 3.3 SVM Configuration

- `kernel='rbf'`: Radial Basis Function kernel for non-linear boundaries
- `C=10`: Moderate regularization (balances margin width vs. misclassification)
- `gamma=0.1`: RBF kernel width parameter

### 3.4 Evaluation

- **5-fold stratified CV**: Primary metric. Reports mean ± std across 5 splits.
- **80/20 holdout**: Secondary. Provides per-class confusion matrix and detailed classification report.
- **Pairwise accuracy**: Tests specific material pair discrimination (e.g., PET_empty vs. Glass).
- **Feature importance**: Gini impurity reduction, normalized to sum = 1.0.

## 4. Reproducibility

All random processes are seeded with `np.random.seed(42)`:
- Synthetic data generation
- Train/test splitting
- Cross-validation fold assignment
- Random Forest tree construction
- SVM internal randomness

Running the script on any machine with the specified package versions will produce **byte-identical results**.
