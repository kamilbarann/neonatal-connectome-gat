# First consultation

## One-minute overview

> We want to see whether neonatal structural connectivity can distinguish infants born preterm from infants born at term. In our first graph, nodes represent brain regions, edges come from tractography and the entire graph carries the birth-group label. Gestational age at birth defines the label, so we keep it out of the model inputs. Since postmenstrual age at scan can differ between groups, we propose starting with infants scanned at comparable ages. We have a small synthetic example of the graph format and will build one real connectome before training a baseline.

## What we can show

Run `python3 scripts/connectome_demo.py`. Point out how a positive entry in the symmetric connectivity matrix becomes one undirected edge. A node has a regional diffusion feature, an edge has a connection weight and the classifier makes one prediction per graph.

## First data milestone

- Confirm access to the neonatal subset of dHCP. The official download guide routes access through the NIMH Data Archive. Ask whether the course already provides a small subset and identify which preprocessed diffusion volumes, parcellations, transforms and QC reports are available. [dHCP release notes](https://biomedia.github.io/dHCP-release-notes/) · [Download guide](https://biomedia.github.io/dHCP-release-notes/supplementary_files/Guidelines%20downloading%20data%20v3.pdf)
- Build an inventory with participant ID, session ID, `birth_age`, `scan_age`, sex, imaging availability and QC. Summarize class counts and the distribution of scan age. Start with one eligible scan per infant at comparable term-equivalent postmenstrual age. [Data layout](https://biomedia.github.io/dHCP-release-notes/structure.html) · [Example term-equivalent comparison](https://pubmed.ncbi.nlm.nih.gov/37539754/)
- Build and inspect one real connectome. Verify anatomical alignment, a consistent region order and that matrix entries correspond to tractography-derived connections. Then run the logistic regression baseline with subject-level splits.

## Questions for the instructor

1. Is there a course-provided dHCP subset or a set of precomputed connectomes we can use for the pilot?
2. Is one quality-controlled scan per infant at comparable term-equivalent postmenstrual age a suitable primary analysis?
3. For a two-person project, how should we prioritize tract-specific graphs and an image-based baseline after the region-level comparison?
