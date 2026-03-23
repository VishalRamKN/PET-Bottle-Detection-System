# Dual-Frequency Ultrasonic & Acoustic Resonance System for PET Bottle Detection

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![TRL: 3](https://img.shields.io/badge/TRL-3%20(Proof%20of%20Concept)-orange.svg)](#technology-readiness-level)

> **Patent Application VIT Vellore**  
> Automated PET bottle classification in recycling infrastructure using machine learning-based sensor fusion.
> This patent is generated as one of the outcomes of Student Start-Up Venture Grant - By EDC, VIT-IST provided to the Student - Vishal Ram K N
---

## Table of Contents

- [Overview](#overview)
- [The Problem](#the-problem)
- [Our Solution](#our-solution)
- [Repository Structure](#repository-structure)
- [Quick Start](#quick-start)
- [How It Works](#how-it-works)
  - [Dual-Frequency Ultrasonic Profiling](#1-dual-frequency-ultrasonic-profiling)
  - [Acoustic Tap Resonance](#2-acoustic-tap-resonance)
  - [ML Fusion & Classification](#3-ml-fusion--classification)
- [Results](#results)
- [Hardware Requirements](#hardware-requirements)
- [Technology Readiness Level](#technology-readiness-level)
- [References](#references)
- [License](#license)

---

## Overview

This repository contains the **experimental validation code** for a patent-pending system that classifies container materials (PET, Glass, Aluminum, HDPE) using:

1. **Dual-frequency ultrasonic profiling** (40 kHz & 60 kHz) — exploiting frequency-dependent attenuation as a material fingerprint
2. **Acoustic tap resonance analysis** — extracting Q-factor, resonance frequency, and decay time from a solenoid-triggered mechanical impulse
3. **Machine learning sensor fusion** — combining 13 features into a lightweight Random Forest / SVM classifier deployable on an ESP32 microcontroller

**Key result:** 91.6% ± 1.1% classification accuracy across 7 material classes, with 100% accuracy on all inter-category pairs (any PET variant vs. Glass/Metal/HDPE). Total detection time: 288 ms. Hardware cost: < $15.

---

## The Problem

Recycling infrastructure (reverse vending machines, sorting conveyors, smart bins) needs to automatically identify container materials. Current approaches:

| Approach | Cost | Limitation |
|----------|------|------------|
| NIR Spectroscopy | $500–2000/sensor | Sensitive to contamination, color; not miniaturizable |
| Vision + Deep Learning | $100+ (GPU needed) | Cannot distinguish materials that look identical; fails on crushed containers |
| Weight/Size sensors | $10–20 | No material discrimination capability |

**Our approach:** Ultrasonic + acoustic sensing on a $3 ESP32 — total BOM under $15.

---

## Our Solution

We exploit a fundamental physical property: **PET plastic attenuates ultrasound much more at 60 kHz than at 40 kHz** (due to Rayleigh scattering in its semi-crystalline spherulite structure), while glass and metal attenuate both frequencies equally.

The **frequency-dependent amplitude ratio** R_A = A₆₀/A₄₀ is our primary discriminant:

| Material | R_A | Interpretation |
|----------|-----|----------------|
| **PET** | **0.34** | Strong frequency-dependent loss — PET signature |
| HDPE | 0.69 | Moderate frequency dependence |
| Glass | 1.01 | Near-unity — no frequency dependence |
| Aluminum | 1.01 | Near-unity — rigid material |

The **PET-to-Glass/Metal gap is 0.66** — zero distribution overlap.

---

## Repository Structure

```
PET-Bottle-Detection-System/
│
├── README.md                          # This file
├── LICENSE                            # MIT License
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Git ignore rules
│
├── src/
│   └── pet_validation.py              # Main simulation + ML validation script
│
├── data/
│   ├── synthetic_dataset.csv          # 700-sample synthetic dataset (13 features × 7 classes)
│   └── classification_results.csv     # Per-class precision/recall/F1 results
│
├── results/
│   └── figures/
│       ├── 01_RA_distribution.png     # R_A distribution across all classes
│       ├── 02_Q_factor_distribution.png
│       ├── 03_2D_discriminant_space.png
│       ├── 04_confusion_matrix_RF.png
│       ├── 05_confusion_matrix_SVM.png
│       ├── 06_feature_importance.png
│       ├── 07_deltaA_distribution.png
│       ├── 08_per_class_recall.png
│       ├── 09_cv_accuracy_boxplot.png
│       └── 10_RA_physics_comparison.png
│
└── docs/
    └── METHODOLOGY.md                 # Detailed methodology explanation
```

---

## Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

```bash
# Clone the repository
git clone https://github.com/VishalRamKN/PET-Bottle-Detection-System.git
cd PET-Bottle-Detection-System

# Install dependencies
pip install -r requirements.txt
```

### Run the Validation

```bash
python src/pet_validation.py
```

This will:
1. Run the physics-based acoustic simulation (Part 1)
2. Generate the 700-sample synthetic dataset (Part 2)
3. Train and evaluate Random Forest + SVM classifiers with 5-fold CV
4. Generate all 10 publication-quality figures in `results/figures/`
5. Export results to `data/`

**Expected runtime:** ~10 seconds on a modern laptop.

### Reproducibility

The script uses `np.random.seed(42)` — every run produces **identical results**. The numbers in the patent document match this script exactly.

---

## How It Works

The system operates in a 288 ms detection cycle with three stages:

### 1. Dual-Frequency Ultrasonic Profiling

```
[0–15 ms]   40 kHz burst → capture echo waveform
[15–25 ms]  Settling delay (prevent cross-talk)
[25–40 ms]  60 kHz burst → capture echo waveform
```

**Physics:** When ultrasound hits a container wall, the attenuation follows α(f) = α₀ × fⁿ, where n depends on the material's microstructure:
- PET: n = 1.8 (semi-crystalline → strong Rayleigh scattering)
- Glass: n = 0.7 (amorphous → mild viscous absorption)
- Aluminum: n = 0.5 (polycrystalline → grain boundary scattering)

**Features extracted:** A₄₀, A₆₀, R_A, α₄₀, α₆₀, R_α, EchoWidth₄₀, EchoWidth₆₀, ΔA (hollow-cavity discriminant)

### 2. Acoustic Tap Resonance

```
[40–250 ms]  Solenoid tap + microphone capture (200 ms recording)
```

A 5V solenoid strikes the container; an electret microphone records the response. FFT analysis extracts:
- **f_resonance:** Dominant frequency (PET: 280–420 Hz; Glass: 1200–2800 Hz)
- **Q-factor:** Resonance sharpness (PET: 15–25; Glass: 40–60; Metal: 60–90)
- **τ_decay:** Envelope decay time
- **E_low/E_mid:** Spectral energy distribution ratio

### 3. ML Fusion & Classification

```
[250–285 ms]  DSP: FFT + feature extraction
[285–288 ms]  Random Forest inference (13 features → class + confidence)
```

A 13-feature vector is z-score normalized and classified by a Random Forest (50 trees, max depth 8). Objects with confidence < 0.70 are rejected.

---

## Results

### Cross-Validation Performance (5-fold, n=700)

| Metric | Random Forest | SVM (RBF) |
|--------|--------------|-----------|
| **Overall Accuracy** | **91.6% ± 1.1%** | 92.6% ± 1.2% |
| Macro Precision | 91.6% | 92.7% |
| Macro Recall | 91.6% | 92.6% |
| Macro F1 Score | 91.5% | 92.5% |

### Holdout Test Performance (80/20 split)

| Class | RF Precision | RF Recall | RF F1 |
|-------|-------------|-----------|-------|
| PET (empty) | 80.0% | 80.0% | 80.0% |
| PET (colored) | 80.0% | 80.0% | 80.0% |
| PET (crushed) | 100.0% | 100.0% | 100.0% |
| PET (filled) | 100.0% | 100.0% | 100.0% |
| Glass | 100.0% | 100.0% | 100.0% |
| Aluminum | 100.0% | 100.0% | 100.0% |
| HDPE | 100.0% | 100.0% | 100.0% |
| **Overall** | **94.3%** | | |

> **Note:** The only confusion is between PET_empty and PET_colored — same polymer, different pigment. Both route to the PET recycling stream, so this has zero practical impact.

### Key Figures

| Figure | Description |
|--------|-------------|
| ![R_A Distribution](results/figures/01_RA_distribution.png) | R_A separates PET (0.28–0.52) from Glass/Metal (0.88–1.02) with zero overlap |
| ![2D Space](results/figures/03_2D_discriminant_space.png) | R_A × Q-factor provides complete class separation |
| ![Confusion Matrix](results/figures/04_confusion_matrix_RF.png) | RF confusion matrix — only PET subtype confusion |

### Feature Importance

| Rank | Feature | Gini Score |
|------|---------|------------|
| 1 | α₆₀ (60 kHz attenuation) | 0.1660 |
| 2 | α₄₀ (40 kHz attenuation) | 0.1346 |
| 3 | Q-factor | 0.1041 |
| 4 | ΔA (hollow-cavity) | 0.0937 |
| 5 | f_resonance | 0.0772 |

Top-2 features alone achieve 78.7% accuracy. The full 13-feature model provides **+12.9 percentage points improvement**, validating the sensor fusion architecture.

---

## Hardware Requirements

| Component | Model | Qty | Cost |
|-----------|-------|-----|------|
| Microcontroller | ESP32-WROOM-32 | 1 | $3.00 |
| 40 kHz transducers | TCT40-16R/T | 1 pair | $1.50 |
| 60 kHz transducers | Custom piezo ceramic | 1 pair | $3.00 |
| Solenoid actuator | 5V push-type | 1 | $2.00 |
| Microphone | MAX4466 breakout | 1 | $1.50 |
| MOSFET drivers | IRF540N | 2 | $0.60 |
| Temperature sensor | DS18B20 | 1 | $1.00 |
| Passive components | R, C, PCB, connectors | lot | $2.15 |
| **Total** | | | **$14.75** |

---

## Technology Readiness Level

**Current: TRL 3 — Experimental Proof of Concept**

| Phase | TRL | Status |
|-------|-----|--------|
| Research | TRL 1–2 | ✅ Complete |
| **Proof of Concept** | **TRL 3** | **✅ Current** |
| Lab Validation | TRL 4 | 🔲 Next milestone |
| Relevant Environment | TRL 5–6 | 🔲 Planned |
| Deployment | TRL 7–9 | 🔲 Future |

---

## References

### Material Properties Sources

1. **Kaye & Laby** — Tables of Physical and Chemical Constants (UK National Physical Laboratory)
2. **CRC Handbook of Chemistry and Physics**, 97th Edition
3. **ASM International** — Materials Properties Database
4. **Polymer Handbook**, 4th Edition (Brandrup, Immergut, Grulke)
5. **Krautkrämer & Krautkrämer** — *Ultrasonic Testing of Materials* (Springer)
6. **Selfridge, A.R.** — "Approximate Material Properties in Isotropic Materials," *IEEE Trans. Sonics and Ultrasonics*, SU-32(3), 1985

### Prior Art

| Ref | Patent | Technique | Gap |
|-----|--------|-----------|-----|
| [1] | US8947530B2 (Tomra, 2015) | NIR spectroscopy | High cost; contamination sensitive |
| [2] | US9199280B2 (Pellenc ST, 2015) | Vision + optical | Requires clean surfaces |
| [3] | CN108655011A (2018) | Single-freq ultrasonic | No ratio feature; no ML |
| [4] | EP3486638A1 (2019) | Acoustic resonance only | No ultrasonic; limited classes |
| [5] | WO2021/089832A1 (2021) | IMU + weight + vision | No acoustic sensing; computationally heavy |

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

**Note:** The sensing methodology and system architecture described herein are subject to a pending patent application. The code is released for academic reproducibility and peer review.

---

## Citation

If you use this work in your research, please cite:

```bibtex
@misc{pet_detection_2026,
  title={Dual-Frequency Ultrasonic and Acoustic Resonance System for Automated PET Bottle Detection and Classification},
  author={[Vishal Ram K N]},
  year={2026},
  note={Patent Application By A Student from VIT Vellore}
}
```
