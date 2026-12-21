# Soil as the Seismic Fuse

**What machine learning can, and cannot, learn about the settlement of rocking foundations from experiments that were never designed to be combined.**

[Presentation (PDF)](reports/presentation.pdf) · [01 · Exploratory analysis](notebooks/01_eda.ipynb) · [02 · Modelling](notebooks/02_modeling.ipynb) · [Pipeline](src/pipeline.py) · [Metrics](reports/metrics.json)

## TL;DR

- **The data.** 402 slow-cyclic tests from 10 campaigns (4 laboratories) and 132 earthquake tests from two public databases. An algorithm that sees only the test conditions recovers the campaigns: every campaign leaves a fingerprint.
- **XGBoost fails silently.** The best classical model reaches **R² 0.86** on campaigns it knows. That drops to **0.54** on a campaign it has never seen and to **0.21** on earthquake tests, with no warning.
- **A Bayesian band keeps its promise.** The same footing settles about **×3.0** more or less depending on the campaign (×13 between the extremes); soil properties explain only 5 % of that spread. The hierarchical model widens its band for an unseen campaign, and its 90 % band holds **86 %** of a campaign it never saw (**80 %** of the earthquake tests).
- **The limit is the data design, not the algorithm.**
  - Sensors repeat within 3–5 %, while campaigns differ by ×3.0.
  - A physics-constrained network (CANN) does not beat one fixed law.
  - Training on more campaigns of the same kind barely lowers the error on a new one.

## The problem

During an earthquake, a **rocking footing** is allowed to lift on one edge and press into the soil on the other. The soil under the loaded edge yields and dissipates energy, acting as a *seismic fuse*, like a plastic hinge placed on purpose in the soil. The price is **settlement**, which accumulates cycle after cycle.

Forty years of model tests exist, compiled in two public databases. They come from campaigns with their own sand, scale, protocol and even their own definition of "residual settlement". Can a learning model predict the settlement of a footing tested **somewhere else**? And if not, can it at least say how far to trust its prediction?

<p align="center"><img src="reports/figures/01_schematic.png" width="780" alt="Footing at rest and rocking on yielding soil"></p>

## Data

| | FoRCy (slow cyclic) | FoRDy (earthquake shaking) |
|---|---|---|
| published | 456 packets × 120 columns | 200 events |
| used after physical checks | **402 packets, 10 campaigns** | **132 events, 7 test series** |
| role | training + cross-validation | external test only |

Both databases are public (DataCenterHub, **CC BY-NC-SA 4.0**) and **not included** here; see [`data/README.md`](data/README.md) for download, checksums and the variable dictionary.

**Target:** residual settlement s/L (% of footing length).

**Inputs:**
- rotation demand: θ_cum;
- design: A/Ac, M/VL, D/L;
- test type: centrifuge or 1 g;
- soil: Dr, Bolton's I_R, ρ, w.

**Data quality, found before any model**, using seven physical rules (G1–G7) written in advance:
- **Sentinel codes.** 28 % of the FoRCy cells hold "not measured" codes (7777/8888/9999), which are set to missing.
- **Impossible values.** 20 packets report A/Ac = −9.3; they are removed.
- **Hidden clay.** 56 tests sit on clay that appears only in a deeper layer; they are removed.
- **Two length scales.** 126 packets entered at model scale are converted to prototype scale.
- **The target itself is not standardised.** The labs read the residual settlement in 3 different ways (zero shear, zero moment, local minimum).
- **Metadata contradictions.** LJD01's relative densities contradict its densities (rule G7).

## Approach

| Step | Method | Validation |
|---|---|---|
| Exploration | univariate → bivariate → multivariate; k-means + Gaussian mixtures on the test conditions; PCA | stability over 20 seeds; agreement with campaigns (ARI) |
| Diagnosis | **XGBoost** with monotone (physical) constraints | training · known campaigns (GroupKFold by footing test) · **new campaign (GroupKFold by campaign)** · earthquake tests |
| Treatment 1 | **Bayesian hierarchical model**: physics law × campaign factor, Student-t noise, hand-written Hamiltonian Monte Carlo in PyTorch | **coverage** of the predictive band on held-out campaigns and on earthquake tests |
| Treatment 2 | **Constitutive ANN (CANN)**: a network chooses only the parameters of an admissible moment–rotation law | whole campaigns held out; vs one fixed law and the published laws of de Silva et al. (2023) |
| Diagnosis of the error | **uncertainty budget**: repeatability vs simplified laws vs campaign (ISO 5725 logic) | measured on the same data |
| Robustness | sensitivity without the largest campaign; **learning curve over the number of campaigns** | same validation schemes |

## Key findings

**1. The campaign leaves a fingerprint on every variable.** k-means on the test conditions alone (no settlement, no campaign name) finds groups that match laboratories and test families: ARI 0.44, stable across seeds.

<p align="center"><img src="reports/figures/05_clusters_pca_plane.png" width="820" alt="PCA plane coloured by campaign and by k-means cluster"></p>

**2. The best classical model fails silently.** XGBoost drops from R² 0.86 to 0.54 on a new campaign and to 0.21 on earthquake tests. Three random seeds change R² by at most 0.03. Every held-out campaign is pulled towards the average of the others: the sign of the bias matches the campaign factor in 9 of 10 campaigns.

<p align="center"><img src="reports/figures/07_xgb_three_tests.png" width="820" alt="Measured vs predicted settlement under three validations"></p>

**3. A band, not a line.** The Bayesian model gives each campaign a multiplicative factor.
- **Spread between campaigns.** τ = 1.11, i.e. ×3.0 for a typical campaign. Even the 6 campaigns of one laboratory differ by ×8: it is protocol, preparation and definitions, not "lab quality".
- **A new campaign gets a wider band.** The band is ×3.7 wider, and its 90 % band holds 86 % of the unseen data.
- **Limitation.** The central 50 % band holds only 24 %: the tails are right, the centre is too confident.

<p align="center"><img src="reports/figures/09_lab_factors.png" width="820" alt="Campaign factors and the band of one footing in different campaigns"></p>
<p align="center"><img src="reports/figures/10_calibration.png" width="820" alt="Promised vs observed coverage"></p>

**4. Denser sand settles less, as a probability, and mostly thanks to one campaign.** The density coefficient is negative with P = 1.00. Without the largest campaign (P2011SQF, 40 % of the packets), P drops to 0.87 and the chains disagree (r̂ 1.31). In the one clean comparison inside a campaign (same sand, same pressure), the denser specimens settle 35 % less per unit of rotation.

**5. Physics inside the network is learned, but buys nothing here.** The CANN finds on its own that heavy footings yield the soil and light ones uplift (Spearman ρ(η, A/Ac) = -0.60). On unseen campaigns, one fixed law does as well: moment NRMSE 0.49 vs 0.51; stiffness within ×2 in 96 % vs 93 % of cycles. Stiffness transfers; damping does not (β within ×2: 62 %; published law 36 %).

<p align="center"><img src="reports/figures/13_cann_loops.png" width="820" alt="Measured loops and the learned macro-element"></p>

**6. Where the error comes from.**
- **Sensors:** 3–5 %.
- **Simplified published laws:** ×1.5–2.6.
- **Campaign:** ×3.0.

More repetitions shrink only the smallest bar.

<p align="center"><img src="reports/figures/16_uncertainty_budget.png" width="640" alt="Uncertainty budget"></p>

**7. More campaigns of the same kind do not fix it.** Each campaign in turn is held out, and the models are trained on 3, 5, 7 or 9 of the others. XGBoost's median error on the new campaign goes from 1.39 to 1.20 % of L, flat after five campaigns. The Bayesian band narrows (median width 7.7 → 4.4 % of L) as the spread is estimated better; with five or fewer campaigns the spread is barely identifiable.

<p align="center"><img src="reports/figures/17_campaign_curve.png" width="820" alt="Learning curve over the number of training campaigns"></p>

## Results

| Model | Validation | Accuracy | Says how far to trust it? |
|---|---|---|---|
| XGBoost (monotone) | training data (in-sample) | R² 0.99 | – |
| XGBoost (monotone) | known campaigns | R² 0.86, MAE 0.92 % of L | no |
| XGBoost (monotone) | **new campaign** | **R² 0.54**, MAE 1.81 % of L | no |
| XGBoost (monotone) | earthquake tests | R² 0.21, MAE 2.21 % of L | no |
| Bayesian hierarchical | known campaigns | 90 % band holds 84 % | yes |
| Bayesian hierarchical | **new campaign** | 90 % band holds **86 %** (median R² 0.39) | yes, band ×3.7 wider |
| Bayesian hierarchical | earthquake tests | 90 % band holds 80 % | yes |
| CANN macro-element | new campaign (loops) | stiffness within ×2: 93 % · damping: 57 % | admissible by construction |
| One fixed macro-element | new campaign (loops) | stiffness within ×2: 96 % · damping: 62 % | admissible by construction |

All numbers come from [`reports/metrics.json`](reports/metrics.json), written by the pipeline; the notebooks assert that they match it.

## Key decisions and why

| Decision | Why | Trade-off |
|---|---|---|
| **GroupKFold by campaign** as the headline validation | random splits put packets of the same campaign (often of the same footing) in train and test | lower, but honest, scores |
| Hold out whole **footing tests** for "known campaigns" | packets of one footing are near-duplicates | – |
| **Physical rules before modelling** (G1–G7) | impossible rows, hidden clay and scale errors would be learned as signal | 54 FoRCy packets and 68 FoRDy events dropped, each with a named rule |
| **Monotone constraints** in XGBoost | settlement must not grow with A/Ac, embedment or density | slightly less flexible; physically consistent predictions |
| **Bayesian campaign factor** | the campaign effect is the largest error source; ignoring it overstates skill | the median is less accurate than XGBoost; the band is the product |
| **Coverage, not R²**, for the probabilistic model | an engineer designs with a fractile, not a mean | needs enough campaigns to estimate the spread |
| **Hand-written HMC** (PyTorch) | every step visible, few dependencies, diagnostics (r̂, ESS) checked on every fit | slower than a tuned library |
| **Physics-constrained CANN** with campaign-balanced loss | admissible loops by construction; the largest campaign must not dictate the law | no gain over a fixed law on these data, which is reported as such |
| No hyperparameter search | with ten campaigns, tuning on held-out data would be leakage in disguise | possibly a few points of R² left on the table |
| Keep negative settlements (net uplift) | physically possible after rocking | asinh transform instead of log |

## Recommendations (and the potential benefit)

1. **Report a calibrated band and its coverage on held-out campaigns, not one R².** On a new campaign the band holds 86 % of the data, against no warning at all from a point model.
2. **Run a benchmark campaign:** one reference sand; density and load varied independently; at least two laboratories; repeated tests. It targets the largest bar of the budget (×3.0). Repeating tests in one lab only addresses the smallest bar (3–5 %).
3. **Adopt a reporting standard:** one settlement definition, units and scale, actuator and connection details, and rules G1–G7 as upload checks. The 3 settlement definitions are scatter that no model can remove afterwards.
4. **Go numerical-first:** calibrate the macro-element on the benchmark, then spend new experiments where the band is widest.

## Limitations and open hypotheses

**Limitations**
- Ten campaigns from 4 laboratories, so the shape of the between-campaign distribution is uncertain (the 50 % band is too narrow).
- The density effect rests mainly on one campaign.
- The target is not standardised.
- Sand index properties are literature values.
- The earthquake archive used has no time histories, so the CANN is tested on slow cycles only.
- Three earthquake test series share their programme with FoRCy series; the scores on the others are reported separately.

**Open hypotheses**
- A single settlement definition, re-read from the raw records, would shrink τ.
- Low-stress friction angles explain the A/Ac bias of 1 g tests: computed/reported A/Ac = 0.46 for P2011SQF.
- A benchmark with independent density and load would identify the density effect without relying on one campaign.

## Repository structure

```
soil-seismic-fuse/
├── README.md
├── data/README.md            origin, licence, download, checksums, dictionary (no data)
├── notebooks/
│   ├── 01_eda.ipynb          data quality, univariate → multivariate, deep dives, clustering
│   └── 02_modeling.ipynb     XGBoost, Bayesian model, CANN, budget, sensitivity, learning curve, leakage checks
├── src/
│   ├── pipeline.py           CLI: every step, metrics.json and figures
│   └── rockml/               data, models (XGBoost, HMC, CANN), plots, cache
├── reports/
│   ├── presentation.pdf
│   ├── metrics.json          single source of truth for every number
│   └── figures/*.png
└── requirements.txt
```

## How to run

```bash
git clone https://github.com/CAFJgs/soil-seismic-fuse.git
cd soil-seismic-fuse
python -m venv .venv && source .venv/bin/activate      # Python 3.10.12 was used
pip install -r requirements.txt
mkdir -p data/raw                                     # then download the FoRCy .zip and the FoRDy .tgz into it (data/README.md)
python src/pipeline.py --data-dir data/raw             # ≈ 35–40 min on one CPU the first time, cached afterwards
jupyter lab notebooks/                                  # 01_eda, then 02_modeling
```

**Reproducibility.**
- Seed 42 everywhere, one CPU thread, and a fingerprinted result cache.
- A run from a clean copy reproduced `metrics.json` and every figure **byte for byte**.
- Leakage checks are documented in `02_modeling` (Section 8). No campaign or footing test is shared between train and test, and no identical input rows are shared. Standardisation is fitted inside each fit, hyperparameters were fixed in advance, and the earthquake database is never used for training.

## Disclaimer

- **Academic context.** This work grew out of an individual project in a graduate course on AI in materials mechanics at ETH Zürich (autumn 2026). The course is mentioned only as context. This repository was rewritten and extended by the author; it is not the graded submission and contains no course material.
- **Data.** The databases are not included or redistributed, and this is not an official product of them. They belong to their authors and are used under their licence.
- **No affiliation.** This work is not affiliated with, or endorsed by, ETH Zürich, DataCenterHub, the database authors or the laboratories whose test series are analysed. Campaign names are used only to trace results to the published data.
- **Not professional advice.** This is a research and learning exercise, not engineering advice; do not use it to design foundations.
- **Proxy, not judgement.** The *campaign factor* is a statistical proxy for unrecorded differences in protocol, specimen preparation, scale and definitions. It is not a judgement of the quality of any laboratory or researcher.
- **Dated references.** Datasets as downloaded in 2026 (versions and checksums in `data/README.md`). Literature as cited below.
- **Use of AI.** Generative AI (Claude, Anthropic) assisted with code structure, plotting and drafting text. All analyses, results and conclusions were checked and validated by the author.

## Copyright and licences

© 2026 Jimena Campos. **All rights reserved.** The code and text are published for viewing as a portfolio sample; please contact the author before reusing them.

The figures and derived results in `reports/` are based on FoRCy and FoRDy (CC BY-NC-SA 4.0). They credit the database authors and are shared under the same licence.

## References

- Hakhamaneshi, M., Kutter, B. L., Gavras, A. G., et al. (2020). Database of rocking shallow foundation performance: Slow-cyclic and monotonic loading. *Earthquake Spectra*, 36(3). doi:10.1177/8755293020906564. Data: doi:10.13019/t0cq-qf64.
- Gavras, A. G., Kutter, B. L., Hakhamaneshi, M., et al. (2020). Database of rocking shallow foundation performance: Dynamic shaking. *Earthquake Spectra*, 36(2), 960–982. doi:10.1177/8755293019891727. Data: doi:10.13019/3rqyd929.
- Deng, L., & Kutter, B. L. (2012). Characterization of rocking shallow foundations using centrifuge model tests. *Earthquake Engineering & Structural Dynamics*, 41(5), 1043–1060.
- de Silva, F., et al. (2023). Prediction of foundation stiffness and damping ratio under horizontal translation and rocking.
- Gajan, S., & Kutter, B. L. (2008). Capacity, settlement, and energy dissipation of shallow footings subjected to rocking. *J. Geotech. Geoenviron. Eng.*, 134(8), 1129–1141.
- Anastasopoulos, I., et al. (2010). Seismic performance of bar-mat reinforced-soil retaining wall. *Soil Dynamics and Earthquake Engineering*, 30(10), 1089–1105 (Longstone sand properties).
- Anastasopoulos, I., Gelagoti, F., Kourkoulis, R., & Gazetas, G. (2011). Simplified constitutive model for simulation of cyclic response of shallow foundations. *J. Geotech. Geoenviron. Eng.*, 137(12), 1154–1168.
- Bolton, M. D. (1986). The strength and dilatancy of sands. *Géotechnique*, 36(1), 65–78.
- Masing, G. (1926). Eigenspannungen und Verfestigung beim Messing. *Proc. 2nd Int. Congress of Applied Mechanics*, Zürich.
- Linka, K., et al. (2021). Constitutive artificial neural networks. *Journal of Computational Physics*, 429, 110010.
- Hoffman, M. D., & Gelman, A. (2014). The No-U-Turn Sampler. *JMLR*, 15, 1593–1623 (dual-averaging step size).
- Gelman, A., et al. (2013). *Bayesian Data Analysis*, 3rd ed. CRC Press.
- Satopää, V., et al. (2011). Finding a "kneedle" in a haystack. *ICDCS Workshops*, 166–171.
- ISO 5725-2:2019. Accuracy (trueness and precision) of measurement methods and results, Part 2.

## Author

**Jimena Campos** · [LinkedIn](https://www.linkedin.com/in/jimena-camposf17/) · [GitHub](https://github.com/CAFJgs)
