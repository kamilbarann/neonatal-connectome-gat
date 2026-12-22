# Preterm birth classification from neonatal diffusion MRI

Project 3 for *Machine Learning applied to Neuroimaging and Neuroscience*.

We want to see whether a graph attention network (GAT) can distinguish infants born preterm from infants born at term using their structural brain connections. We also want to see which connections the model uses to make a prediction.

## Data

We used the neonatal dHCP connectomes shared by Mousley et al. Each scan gives us a symmetric matrix of streamline counts between 90 brain regions. The main release has 630 distinct matrices with one scan per infant. We also checked the matched download and found only 9 distinct matrices across its 120 term-born rows. We used the main release for the baseline to keep identical matrices out of different folds. [Paper](https://doi.org/10.1038/s41467-024-55178-x) · [Data](https://osf.io/ng43c/)

We labeled births before 37 weeks as preterm. We kept scans taken at a postmenstrual age of at least 37 weeks, which left 40 preterm-born and 447 term-born infants. The median scan ages were 39.64 and 41.14 weeks, respectively. [Study methods](https://www.nature.com/articles/s41467-024-55178-x.pdf#page=11)

## Baseline results

We compared four models on the same five stratified folds. For both models that used connectome edges, we used `log(1 + count)` for each of the 4,005 pairs of regions in the upper triangle of the matrix. All three logistic regressions used balanced class weights and scaled their inputs using the training fold.

| Model | ROC-AUC | Balanced accuracy | Preterm sensitivity |
| --- | ---: | ---: | ---: |
| Majority class | 0.500 | 0.500 | 0.000 |
| Logistic regression on scan age | 0.632 | 0.600 | 0.575 |
| Logistic regression on connectome edges | 0.807 | 0.535 | 0.075 |
| Logistic regression on connectome edges and scan age | 0.809 | 0.535 | 0.075 |

The table gives the mean over five folds. Adding scan age to the connectome model changed mean ROC-AUC from 0.807 to 0.809. At the 0.5 cutoff, each connectome model detected 3 of 40 preterm infants. The scan-age baseline and the plot show why we still need to check model performance among infants scanned at comparable ages.

![Example 90-region connectome and scan-age distributions by birth group](docs/figures/pilot-connectomes.png)

## Run the pilot

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these commands from the repository directory. The project defaults to Python 3.13 and also supports Python 3.11.

```bash
uv sync --locked
uv run --locked python scripts/run_pilot.py --download --audit-matched
```

The script downloads the matrices and age metadata from OSF into `data/mousley/`. It saves the figure, one graph's edge list and `baseline_scores.csv` in `outputs/pilot/`. You can drop `--download` for later runs with the same files.

## Next steps

We plan to check how the results change when the groups have more similar scan ages. Then we can compare a graph convolutional network and a GAT with these baselines on the same splits. To understand the GAT's predictions, we want to see what happens to its scores when we remove connections with high attention.
