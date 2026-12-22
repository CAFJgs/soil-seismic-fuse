# Data: origin, licence, download and dictionary

**No data are included in this repository.** Both databases are public and are hosted by DataCenterHub, which lists its databases at <https://datacenterhub.org/post-nees.html> (NEES and post-NEES databases) and <https://datacenterhub.org/nees.html> (legacy DataStore databases). They are published by their authors under **Creative Commons BY-NC-SA 4.0** (attribution, non-commercial, share-alike).

| Database | Content | Publisher page | DOI | Licence |
|---|---|---|---|---|
| **FoRCy**: Rocking Shallow Foundation Performance in Slow Cyclic and Monotonic Experiments | 456 loading packets × 120 columns + moment–rotation records | resource 14307 in DataCenterHub's [legacy DataStore databases](https://datacenterhub.org/nees.html) (download link on that page) | [10.13019/t0cq-qf64](https://doi.org/10.13019/t0cq-qf64) | CC BY-NC-SA 4.0 |
| **FoRDy**: Rocking Shallow Foundation Performance in Dynamic Experiments (v1.0) | 200 earthquake events | [DEEDS publication 529](https://datacenterhub.org/deedsdv/publications/view/529) on DataCenterHub | [10.13019/3rqyd929](https://doi.org/10.13019/3rqyd929) | CC BY-NC-SA 4.0 |

Database papers: Hakhamaneshi et al. (2020), *Earthquake Spectra* 36(3), doi:10.1177/8755293020906564 (FoRCy); Gavras et al. (2020), *Earthquake Spectra* 36(2), 960–982, doi:10.1177/8755293019891727 (FoRDy).

## How to get the files

1. Download the FoRCy resource archive (`.zip`; it contains the DesignSafe-format archive `PRJ-2122`) and the FoRDy publication bag (`.tgz`).
2. Put both files in `data/raw/`. Any file names work: the pipeline takes the `.zip` as FoRCy and the `.tgz` as FoRDy.
3. Run `python src/pipeline.py --data-dir data/raw`. It extracts only what it needs into `results/extracted/`.

Versions used for every number in this repository (downloaded in 2026). An identical checksum means a byte-identical file:

| File | SHA-256 |
|---|---|
| FoRCy archive (`14307` resource zip) | `4be8f4fbc0a95e7bc19d60fc740eb8e702c4d2bbe517c67304a2c3b0dd8f415a` |
| FoRDy bag (`529_bag_2023-10-09.tgz`) | `5c897fd81aa65b0904b65330f30645444c8ad40bcd4358c15353759d8a096824` |

## What the pipeline extracts

- **FoRCy mastersheet:** one row per loading *packet*, i.e. cycles of similar amplitude.
- **FoRCy moment–rotation records** of six test series: LJD01, MAH01/03, SSG, P2011SQF, PWRI cyclic loading and TRISEE. Each lab uses its own file format, and some file names are spelled differently in the mastersheet and in the archive. `rockml.data.th_key` reconciles them.
- **FoRDy parameter table:** one row per earthquake *event*.

## Dictionary of the variables used

| Name in code | Meaning | Unit | Source column(s) | Role |
|---|---|---|---|---|
| `series` | campaign (test series) | – | Test Series / Case Name | grouping for validation |
| `event` | one footing test | – | Event ID | grouping for "known campaign" validation |
| `sL` | residual settlement / footing length | % of L | Norm. Cumm. Res. Ftg. Uplift/Sett. · resSet | **target** |
| `th_cum` | cumulative footing rotation | rad | Tot. Cum. Prim. Ftg. Rotation · ccRot | input (demand) |
| `AAc` | A/Ac, footing area over critical contact area (FoRCy reports Ac/A) | – | A_c/A · A/A_ca | input (design) |
| `MVL` | moment-to-shear ratio M/(V·L), slenderness | – | M/VL · M/(VL) | input (design) |
| `DL` | embedment D/L | – | Embed't / L | input (design) |
| `centrifuge` | 1 = centrifuge test, 0 = 1 g test | – | Test Type | input (test type) |
| `Dr` | relative density of the sand | % | Dr_L1 | input (soil) |
| `IR` | Bolton's relative dilatancy index (low-stress rule) | – | computed from Dr and q | input (soil) |
| `rho`, `w` | bulk density, water content | kg/m³, % | Density_L1, wc_L1 · rho_L1, w_L1 | input (soil) |
| `q` | bearing pressure | kPa | q | soil stress level, EDA |
| `L`, `B`, `D` | footing length, width, embedment at **prototype scale** | m | L, B, Embed't (× N if entered at model scale) | EDA, physics chain |
| `m_max` | peak normalised moment 2M/(P·L) | – | Norm. Max. Ftg. Moment | constraint G2 only |
| `th_pk` | peak footing rotation | rad | Pk. Ftg. Rotation | constraint G5 only |
| `settlement_at` | how the lab reads the residual settlement | text | Method for determining the residual settlement | data quality |
| `on_clay` | a clay layer (reported Su) within one footing length | bool | Su_L*, H_L* | exclusion rule |
| `Gs`, `emax`, `emin` | index properties of each sand (literature) | – | not in the databases | constraint G7 |

## Known data-quality issues (all handled in `src/rockml/data.py`)

- **Sentinel codes.** 7777, 8888 and 9999 mean "not applicable / not measured / not reported". About 28 % of the FoRCy cells hold one. They are set to missing.
- **Impossible values.** 20 packets report Ac/A < 0. They are removed (rule G1).
- **Hidden clay.** One programme is a sand layer over clay; the clay appears only in the second soil layer. It is removed.
- **Two scales.** Some centrifuge series give lengths at model scale. They are converted to prototype scale.
- **Three settlement definitions.** Labs read the residual settlement at zero shear, zero moment or a local minimum. This is not fixable; it is reported.
- **Contradictory metadata.** LJD01's reported relative densities contradict its densities (rule G7).
- **Index properties.** The sand index properties are typical literature values. Batch-to-batch variation is a limitation.

## Attribution

If you use these data, cite the two databases and, for results that rely on one or two test series, the original studies listed in the databases, as their authors request. The database pages give the recommended citations, for example:

- Kutter, B. L., Gavras, A. G., Anastasopoulos, I., Deng, L., Gajan, S., Tsatsis, A., Sharma, K., Kouno, T., Hakhamaneshi, M., Gazetas, G., & Athipotta Variam, K. (2019). FoRDy: Rocking Shallow Foundation Performance in Dynamic Experiments. https://datacenterhub.org/deedsdv/publications/view/529, doi:10.13019/3rqyd929.
- FoRCy: Rocking Shallow Foundation Performance in Slow Cyclic and Monotonic Experiments, DataCenterHub resource 14307, doi:10.13019/t0cq-qf64; database paper: Hakhamaneshi et al. (2020), *Earthquake Spectra* 36(3).

All three notebooks use the same tables, built from the archives by `src/rockml/data.py`; nothing in this repository modifies the downloaded files.
