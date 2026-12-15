"""Check real dHCP connectomes and run our first classification baseline."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from baselines import evaluate_baselines
from pilot_data import download_pilot, load_pilot

BIRTH_GROUPS = {0: "Term-born", 1: "Preterm-born"}


def get_edges(matrices):
    # Each symmetric matrix stores both directions of every connection.
    if not np.all(np.isfinite(matrices)) or np.any(matrices < 0):
        raise ValueError("Streamline counts must be finite and nonnegative.")
    if not np.array_equal(matrices, matrices.swapaxes(1, 2)):
        raise ValueError("Expected symmetric connectomes.")
    if np.any(matrices.diagonal(axis1=1, axis2=2)):
        raise ValueError("Expected a zero diagonal in each connectome.")

    rows, columns = np.triu_indices(matrices.shape[1], k=1)
    return matrices[:, rows, columns], rows, columns


def audit_matched_release(data_dir):
    matrices, birth_age, _ = load_pilot(data_dir, matched=True)
    edges, _, _ = get_edges(matrices)
    birth_group = (birth_age < 37).astype(int)
    print("\nMatched release audit")
    for label, name in BIRTH_GROUPS.items():
        group_edges = edges[birth_group == label]
        unique = len(np.unique(group_edges, axis=0))
        print(f"{name}: {len(group_edges)} rows, {unique} distinct connectomes")


def plot_pilot(matrix, scan_age, birth_group, output_path):
    fig = Figure(figsize=(10, 4), layout="constrained")
    connectome_ax, age_ax = fig.subplots(1, 2)
    extent = (0.5, len(matrix) + 0.5, len(matrix) + 0.5, 0.5)
    image = connectome_ax.imshow(np.log1p(matrix), cmap="viridis", extent=extent)
    connectome_ax.set(title="Example preterm-born infant", xlabel="Region", ylabel="Region")
    colorbar = fig.colorbar(image, ax=connectome_ax, shrink=0.85)
    colorbar.set_label("log(1 + streamline count)")

    group_ages = [scan_age[birth_group == label] for label in BIRTH_GROUPS]
    group_names = [
        f"{name} (n={len(ages)})" for name, ages in zip(BIRTH_GROUPS.values(), group_ages)
    ]
    boxplot = age_ax.boxplot(
        group_ages, tick_labels=group_names, orientation="horizontal", patch_artist=True
    )
    for box, color in zip(boxplot["boxes"], ("#B4DAEB", "#F4CF86")):
        box.set_facecolor(color)
    age_ax.set(title="Scan ages by birth group", xlabel="Postmenstrual age (weeks)")
    age_ax.grid(axis="x", alpha=0.25)

    fig.savefig(output_path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mousley"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/pilot"))
    parser.add_argument("--download", action="store_true", help="Download the released MAT files.")
    parser.add_argument(
        "--audit-matched", action="store_true", help="Also check the matched release for duplicates."
    )
    args = parser.parse_args()

    try:
        if args.download:
            download_pilot(args.data_dir)
            if args.audit_matched:
                download_pilot(args.data_dir / "matched", matched=True)
        if args.audit_matched:
            audit_matched_release(args.data_dir / "matched")
        matrices, birth_age, scan_age = load_pilot(args.data_dir)
    except FileNotFoundError as error:
        parser.exit(1, f"{error}\nRun with --download to get the pilot data.\n")

    edges, rows, columns = get_edges(matrices)
    if len(np.unique(edges, axis=0)) != len(edges):
        raise ValueError("The cohort has duplicate connectomes. Check the data before splitting.")
    print(
        f"\nFull release: {len(edges)} distinct "
        f"{matrices.shape[1]} × {matrices.shape[2]} connectomes"
    )

    # Use the same lower age limit as the paper's term-equivalent subset.
    eligible = scan_age >= 37
    birth_group = (birth_age[eligible] < 37).astype(int)
    scan_age = scan_age[eligible]
    matrices = matrices[eligible]
    edges = edges[eligible]

    print("Pilot cohort (scanned at 37 weeks or later)")
    for label, name in BIRTH_GROUPS.items():
        group = birth_group == label
        median_edges = np.median(np.count_nonzero(edges[group], axis=1))
        print(
            f"{name}: {group.sum()} infants, median scan age {np.median(scan_age[group]):.2f} weeks, "
            f"median {median_edges:.1f} edges"
        )

    results = evaluate_baselines(np.log1p(edges), scan_age, birth_group)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    example = np.flatnonzero(birth_group == 1)[0]
    present = edges[example] > 0
    with (args.output_dir / "example_edges.csv").open("w", newline="") as edge_file:
        writer = csv.writer(edge_file)
        writer.writerow(("region_1", "region_2", "streamline_count"))
        writer.writerows(zip(rows[present] + 1, columns[present] + 1, edges[example, present]))
    plot_pilot(matrices[example], scan_age, birth_group, args.output_dir / "connectomes.png")

    print("\nFive-fold cross-validation (mean ± SD)")
    with (args.output_dir / "baseline_scores.csv").open("w", newline="") as score_file:
        writer = csv.writer(score_file)
        writer.writerow(("model", "metric", "mean", "fold_sd"))
        for model, metrics in results:
            print(model)
            for name, (mean, sd) in metrics.items():
                print(f"  {name:<20} {mean:.3f} ± {sd:.3f}")
                writer.writerow((model, name, mean, sd))
    print(f"\nSaved figure, example edges and scores to {args.output_dir}")


if __name__ == "__main__":
    main()
