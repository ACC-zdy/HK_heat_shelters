# Vertical Barriers, Nocturnal Closures, and Housing Inequity: Physiological 3D Accessibility of Hong Kong's Temporary Heat Shelters for Older Adults

**Author:** Danyang Zhang (UID: 3030139130), Department of Urban Planning and Design, The University of Hong Kong  
**Repository:** https://github.com/ACC-zdy/HK_heat_shelters

## Overview
This repository accompanies the study evaluating 15-minute physiological 3D pedestrian accessibility, nocturnal operating closures, and public-rental housing (PRH) equity across Hong Kong's public temporary heat shelters for adults aged 65 and older.

Main highlights:
- **Five-Stage Accessibility Contraction:** Coverage among 1,451,444 older adults drops from **26.8%** (flat 720 m buffers) to **15.2%** (14:00 3D streets), **13.7%** (daytime slope, stair, and lift impedance), **10.0%** (23:00 overnight operations), and **7.4%** (23:00 step-free routes), leaving **1,344,470** older residents outside 15-minute reach.
- **Ecological Confounding and PRH Paradox:** Adjusting for older population density (`aOR = 2.42`, `p < 0.001`) and solo living (`aOR = 1.55`, `p = 0.002`) removes the apparent pro-poor tilt (`p = 0.563`). Inside the poorest income quartile (Q1), PRH estates (346,835 older adults) receive **9.3%** overnight coverage versus **20.7%** in older private tenements.
- **Pareto Hall Activation:** Screening all 28 daytime-extension pairs against all 3,081 candidate hall pairs shows that activating unused HAD community halls overnight nearly doubles two-site older reach (`35,613` vs. `19,806`) and raises Q1 PRH reach more than tenfold (`20,262-23,561` vs. `1,941`). **Lai Kok Community Hall (H072)** anchors every Pareto-optimal pair.
- **Four-Corridor Field Audit (30 November 2026):** Verified level ground-floor entry at Lai Kok (`07:48`), an indoor Temple Mall lift bypass (reducing `53` outdoor steps to `0` until `23:30` mall closure), a `21:46` climb over `93` steps in Lam Tin alongside Tak Tin Plaza escalator E1 under repair, a `05:17` escalator walk in Sai Ying Pun (`06:00-00:15` plaque), and widespread gaps in posted closing hours and street-to-door signage.

## Repository Contents (Code and Appendix S1-S3 Data)
```text
HK_heat_shelters/
├── analysis/                  # Python analytics, HKO scraper, figure generation, and audit scripts
├── data_ext/                  # HKO 38-station daily summaries (2021-2026), HQ series (1980-2026), SHA-256 ledger
├── field_audit/               # Verified 30 Nov 2026 route logs, route JSON, and corridor audit maps
├── figures/                   # Publication figures (fig1 to fig7 in vector PDF and 300 DPI PNG; privacy-anonymized)
├── paper/                     # Main submission PDF, Complete PDF with Appendix S1-S3, main.tex, references.bib
├── results_v2/                # Full CSV, JSON, and NPZ analytical outputs and origin/LSUG matrices
├── supplementary/             # Direct CSV tables for Tables 1-3 and Appendix Tables S1-S5
├── requirements.txt
└── LICENSE
```

### Appendix S1-S3 Data Mapping
- **Table S1 (Ecological Logistic & 18-District FE-OLS):** `supplementary/Table_S1_ecological_regression.csv` and `supplementary/Table_S1_fe_ols_robustness.csv`
- **Table S2 (Physiological Sensitivity Matrix):** `supplementary/Table_S2_physiological_sensitivity.csv`
- **Table S3 (18-District Day/Night Accessibility Ledger):** `supplementary/Table_S3_district_accessibility.csv`
- **Table S4 (Reconciled 115-Hall HAD Facility Registry):** `supplementary/Table_S4_facility_registry_115_halls.csv`
- **Table S5 (HKO Weather Station Thermal Benchmarks):** `supplementary/Table_S5_hko_station_benchmarks.csv`
- **Main Tables 1-3:** `supplementary/Table_1_accessibility_cascade.csv`, `supplementary/Table_2_pareto_frontier.csv`, `supplementary/Table_3_field_audit_20261130.csv`
- **Formatted Appendix S1-S3 PDF:** `paper/HK_heat_shelters_term_paper_complete.pdf` (pages 9-10)

## Reproducibility Notes
1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. **Figures and Downstream Audits:** `analysis/generate_figures_v2.py` (Figures 1-5) and `analysis/audit_manuscript.py` run directly from the archived CSV/NPZ outputs in `results_v2/` and `data_ext/`.
3. **Full Network Routing from Raw Portals:** `analysis/run_enhanced_analysis.py` computes shortest paths across the full Lands Department CSDI 3D Pedestrian Network, Census and Statistics Department (C&SD) 2021 LSUG/SSUG polygons, and Home Affairs Department registries, which can be downloaded from open HKSAR portals (`data.gov.hk`, `portal.csdi.gov.hk`, `censtatd.gov.hk`, `had.gov.hk`) if re-running from scratch.
4. **LaTeX Build:**
   ```bash
   cd paper
   xelatex main.tex && bibtex main && xelatex main.tex && xelatex main.tex
   ```

## Data Sources, Ethics, and Generative AI Disclosure
All spatial, census, facility, and climate inputs come exclusively from public HKSAR Government portals (`C&SD`, `Lands Department CSDI`, `HAD`, and `HKO`). No human-subject data were collected, and field corridor photos included in `figures/` have background bystanders privacy-blurred. In accordance with course and APA 7th citation practices (McAdoo, 2023), OpenAI Codex, Google Gemini, and Grammarly were used as coding, LaTeX formatting, and English grammar-checking assistants rather than for unassisted prose generation. The author conducted the fieldwork, verified all scripts and outputs, and takes full responsibility for the work.
