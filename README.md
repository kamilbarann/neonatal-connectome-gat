# Explainable Graph Attention Networks for Preterm Birth Classification Using Neonatal Diffusion MRI

Project 3 for *Machine Learning applied to Neuroimaging and Neuroscience*.

**Research question.** Can a graph attention network (GAT) distinguish preterm-born from term-born infants using neonatal structural connectomes, and which regions or connections contribute consistently to its predictions?

## Run the starter demo

From the repository root with Python 3 installed, run

```bash
python3 scripts/connectome_demo.py
```

The demo turns a synthetic streamline-count matrix into a graph for one example infant. The four nodes have regional mean fractional anisotropy (FA) as a feature. The three edges carry streamline counts as weights. In the planned experiment, the birth group labels the entire graph.

## Proposed experiment

1. **Cohort.** Use neonatal diffusion MRI and metadata from the Developing Human Connectome Project (dHCP). Define preterm birth as birth before 37 completed weeks. Reserve gestational age at birth for label construction and use postmenstrual age at scan to select comparable scans across groups. [dHCP data layout](https://biomedia.github.io/dHCP-release-notes/structure.html) · [WHO definition](https://www.who.int/news-room/fact-sheets/detail/preterm-birth)
2. **Connectomes.** Start by building one region-level connectome from available diffusion derivatives, using a neonatal parcellation. Check alignment and quality before extracting FA, mean diffusivity, axial diffusivity and radial diffusivity and assembling tractography-derived edges. [dHCP diffusion pipeline](https://pmc.ncbi.nlm.nih.gov/articles/PMC6299258/)
3. **Models and evaluation.** Compare regularized logistic regression on diffusion features with a graph convolutional network and a GAT using the same subject-level folds. Include an age-at-scan and sex baseline to assess how much those covariates predict on their own. Report ROC-AUC, balanced accuracy, sensitivity, specificity and F1.
4. **Explanations.** Compare GAT attention with an explainer or edge ablation. Assess whether important connections recur across folds and visualize them on a neonatal anatomical reference.

The [first consultation notes](docs/first-consultation.md) cover the data access route, pilot milestones and questions for the instructor.
