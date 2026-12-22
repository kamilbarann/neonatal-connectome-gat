"""Build a regional structural connectome from a paired dHCP Release 2 session."""

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
import nibabel as nib
import numpy as np
from dipy.core.gradients import gradient_table
from dipy.data import default_sphere
from dipy.direction import peaks_from_model
from dipy.io.streamline import save_trk
from dipy.io.stateful_tractogram import Space, StatefulTractogram
from dipy.reconst.dti import TensorModel
from dipy.reconst.shm import CsaOdfModel
from dipy.tracking.local_tracking import LocalTracking
from dipy.tracking.stopping_criterion import BinaryStoppingCriterion
from dipy.tracking.utils import seeds_from_mask
from nibabel.affines import apply_affine
from nibabel.streamlines import ArraySequence
from scipy import ndimage
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SESSION = ROOT / "data/dhcp-release2/sample"
DEFAULT_OUTPUT = ROOT / "outputs/release2-connectome"
STEP_MM = 0.5
MIN_LENGTH_MM = 10
MAX_LENGTH_MM = 120
ENDPOINT_RADIUS_MM = 2.0
WHITE_MATTER = 3  # Draw-EM 9 tissue label
PATHS_PER_EDGE = 4


def load_session(directory):
    dwi_files = sorted((directory / "dwi").glob("*_desc-preproc_dwi.nii.gz"))
    if len(dwi_files) != 1:
        raise ValueError(f"Expected one preprocessed DWI in {directory / 'dwi'}")
    prefix = dwi_files[0].name.removesuffix("_desc-preproc_dwi.nii.gz")
    diffusion = directory / "dwi" / prefix
    anatomy = directory / "anat" / prefix
    dwi = nib.load(dwi_files[0])
    mask = nib.load(f"{diffusion}_desc-preproc_space-dwi_brainmask.nii.gz")
    t2 = nib.load(f"{anatomy}_desc-restore_T2w.nii.gz")
    regions = nib.load(f"{anatomy}_desc-drawem87_space-T2w_dseg.nii.gz")
    tissues = nib.load(f"{anatomy}_desc-drawem9_space-T2w_dseg.nii.gz")
    for image, reference in ((mask, dwi), (regions, t2), (tissues, t2)):
        if image.shape != reference.shape[:3] or not np.allclose(image.affine, reference.affine):
            raise ValueError(f"Image grid does not match its reference: {image.get_filename()}")
    bvals = np.loadtxt(f"{diffusion}_desc-preproc_dwi.bval", ndmin=1).ravel()
    bvecs = np.loadtxt(f"{diffusion}_desc-preproc_dwi.bvec", ndmin=2).T
    if len(dwi.shape) != 4 or dwi.shape[3] != len(bvals) or bvecs.shape != (len(bvals), 3):
        raise ValueError("The DWI and gradient files have inconsistent dimensions")
    if not np.isfinite(bvals).all() or not np.isfinite(bvecs).all():
        raise ValueError("The gradient files contain non-finite values")
    transform = np.loadtxt(f"{diffusion}_from-T2w_to-dwi_mode-image.mat")
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("Expected a finite 4×4 T2w-to-DWI FLIRT transform")
    return dwi, mask, t2, regions, tissues, bvals, bvecs, transform


def voxels_to_fsl(image):
    """FLIRT coordinates are voxel indices scaled by pixdims, with a possible x flip."""
    matrix = np.diag([*image.header.get_zooms()[:3], 1.0])
    if np.linalg.det(image.affine[:3, :3]) > 0:
        matrix[0, 3] = (image.shape[0] - 1) * matrix[0, 0]
        matrix[0, 0] *= -1
    return matrix


def fit_and_track(data, mask, white, affine, bvals, bvecs, density):
    b0 = bvals <= 50
    tensor_shells = bvals <= 1050
    tracking_shell = b0 | np.isclose(bvals, 2600, atol=100)
    if not np.any(b0) or not np.any(tracking_shell & ~b0) or not np.any(white):
        raise ValueError("Need b0, b=2600 volumes and a nonempty white matter mask")

    # FSL-format vectors follow the voxel axes after the possible FSL x flip.
    if np.linalg.det(affine[:3, :3]) > 0:
        bvecs = bvecs.copy()
        bvecs[:, 0] *= -1
    print("Fitting FA, MD, AD and RD", flush=True)
    gradients = gradient_table(bvals[tensor_shells], bvecs=bvecs[tensor_shells])
    tensor = TensorModel(gradients, fit_method="WLS").fit(data[..., tensor_shells], mask=mask)
    maps = {key: getattr(tensor, key).astype(np.float32) for key in ("fa", "md", "ad", "rd")}

    print("Estimating diffusion directions for deterministic tracking", flush=True)
    gradients = gradient_table(bvals[tracking_shell], bvecs=bvecs[tracking_shell])
    peaks = peaks_from_model(
        CsaOdfModel(gradients, sh_order_max=6), data[..., tracking_shell], default_sphere,
        relative_peak_threshold=0.5, min_separation_angle=25, mask=white,
    )
    peaks.ang_thr = 35
    seeds = seeds_from_mask(white, affine, density=density)
    tracks = LocalTracking(
        peaks, BinaryStoppingCriterion(white), seeds, affine, STEP_MM,
        max_cross=1, maxlen=round(MAX_LENGTH_MM / STEP_MM) + 1,
        return_all=True,
    )
    return maps, tracks, len(seeds)


def assign_endpoints(tracks, parcellation, affine, node_ids):
    candidates = np.argwhere(np.isin(parcellation, node_ids))
    if not len(candidates):
        raise ValueError("No Draw-EM endpoint regions survived registration")
    tree = cKDTree(apply_affine(affine, candidates))
    candidate_labels = parcellation[tuple(candidates.T)]
    node_index = {label: index for index, label in enumerate(node_ids)}

    length_filtered = ArraySequence()
    lengths = []
    n_total = 0
    for track in tracks:
        n_total += 1
        length = np.linalg.norm(np.diff(track, axis=0), axis=1).sum()
        if MIN_LENGTH_MM <= length <= MAX_LENGTH_MM:
            length_filtered.append(np.asarray(track, dtype=np.float32), cache_build=True)
            lengths.append(length)
    length_filtered.finalize_append()
    if not len(length_filtered):
        raise ValueError("Tracking produced no streamlines in the requested length range")

    endpoints = np.asarray([[track[0], track[-1]] for track in length_filtered])
    distances, neighbors = tree.query(endpoints, distance_upper_bound=ENDPOINT_RADIUS_MM)
    both_assigned = np.isfinite(distances).all(axis=1)
    counts = np.zeros((len(node_ids), len(node_ids)), dtype=np.int64)
    summed_lengths = np.zeros(counts.shape)
    representatives = defaultdict(list)
    accepted_tracks = ArraySequence()
    intraregional = 0
    for index in np.flatnonzero(both_assigned):
        start, end = sorted(node_index[label] for label in candidate_labels[neighbors[index]])
        if start == end:
            intraregional += 1
            continue
        track = length_filtered[index]
        counts[start, end] += 1
        summed_lengths[start, end] += lengths[index]
        accepted_tracks.append(track, cache_build=True)
        if len(representatives[start, end]) < PATHS_PER_EDGE:
            representatives[start, end].append(track.copy())
    accepted_tracks.finalize_append()
    if not len(accepted_tracks):
        raise ValueError("No length-filtered streamlines connect two distinct atlas regions")
    n_assigned = int(both_assigned.sum())
    qc = {
        "generated_streamlines": n_total,
        "length_filtered_streamlines": len(length_filtered),
        "assigned_both_endpoints": n_assigned,
        "streamlines_with_unassigned_endpoint": len(length_filtered) - n_assigned,
        "within_region_streamlines": intraregional,
        "between_region_streamlines": len(accepted_tracks),
        "both_endpoints_assigned_fraction": n_assigned / len(length_filtered),
        "nonzero_undirected_edges": int(np.count_nonzero(counts)),
        "nodes_with_edges": int(np.count_nonzero((counts + counts.T).sum(axis=1))),
    }
    mean_lengths = np.divide(summed_lengths, counts, out=np.zeros_like(summed_lengths), where=counts > 0)
    return counts + counts.T, mean_lengths + mean_lengths.T, accepted_tracks, representatives, qc


def write_graph(output, node_ids, names, centers, counts, mean_lengths):
    with (output / "nodes.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(("label_id", "label_name", "t2_ras_x_mm", "t2_ras_y_mm", "t2_ras_z_mm"))
        for label, center in zip(node_ids, centers, strict=True):
            writer.writerow((label, names[label], *np.round(center, 3)))
    with (output / "connectome.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("label_id", *node_ids))
        writer.writerows((label, *row) for label, row in zip(node_ids, counts, strict=True))
    with (output / "edges.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(("source_id", "target_id", "source_name", "target_name", "streamline_count", "mean_length_mm"))
        for start, end in zip(*np.nonzero(np.triu(counts, k=1)), strict=True):
            source, target = node_ids[[start, end]]
            writer.writerow((source, target, names[source], names[target], counts[start, end], round(mean_lengths[start, end], 3)))


def write_registration_qc(path, b0, t2, tissue, mask):
    center = np.rint(ndimage.center_of_mass(mask)).astype(int)
    brain = mask | np.isin(tissue, (2, 3, 5, 6, 7, 8, 9))
    bounds = ndimage.find_objects(brain.view(np.uint8))[0]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5), layout="constrained")
    for axis, plane in enumerate(("Sagittal", "Coronal", "Axial")):
        selection = list(bounds)
        selection[axis] = center[axis]
        selection = tuple(selection)
        wm = (tissue[selection] == WHITE_MATTER).T
        for row, (volume, title) in enumerate(((b0, "Mean b=0"), (t2, "Registered T2w"))):
            panel = axes[row, axis]
            panel.imshow(volume[selection].T, cmap="gray", origin="lower", vmax=np.percentile(volume[mask], 99))
            panel.contour(wm, levels=[0.5], colors=["#36e8bd"], linewidths=0.6)
            panel.set_title(f"{title} · {plane}", fontsize=10)
            panel.axis("off")
    fig.suptitle("Registration QC · Draw-EM white matter outlines", fontsize=14)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(session_dir, output, density):
    start_time = time.perf_counter()
    dwi, mask_img, t2, regions, tissues, bvals, bvecs, flirt = load_session(session_dir)
    target_to_source = np.linalg.inv(np.linalg.solve(voxels_to_fsl(dwi), flirt @ voxels_to_fsl(t2)))
    dwi_to_t2 = t2.affine @ target_to_source @ np.linalg.inv(dwi.affine)
    mask = np.asarray(mask_img.dataobj) > 0
    if not np.any(mask):
        raise ValueError("The DWI brain mask is empty")

    print("Applying the dHCP T2w-to-DWI registration", flush=True)
    regional_data = np.asarray(regions.dataobj, dtype=np.int16)
    tissue_data = np.asarray(tissues.dataobj, dtype=np.uint8)
    regional_dwi = ndimage.affine_transform(regional_data, target_to_source, output_shape=mask.shape, order=0)
    tissue_dwi = ndimage.affine_transform(tissue_data, target_to_source, output_shape=mask.shape, order=0)
    t2_dwi = ndimage.affine_transform(t2.get_fdata(dtype=np.float32), target_to_source, output_shape=mask.shape, order=1)
    white = mask & (tissue_dwi == WHITE_MATTER)
    atlas_brain = (regional_dwi != 0) & (regional_dwi != 84)  # includes intracranial CSF
    dice = 2 * np.count_nonzero(atlas_brain & mask) / (atlas_brain.sum() + mask.sum())

    output.mkdir(parents=True, exist_ok=True)
    data = dwi.get_fdata(dtype=np.float32, caching="unchanged")
    mean_b0 = data[..., bvals <= 50].mean(axis=-1)
    write_registration_qc(output / "registration-qc.png", mean_b0, t2_dwi, tissue_dwi, mask)
    with threadpool_limits(limits=1, user_api="blas"):
        maps, tracks, seed_count = fit_and_track(data, mask, white, dwi.affine, bvals, bvecs, density)
    del data

    with Path(__file__).with_name("drawem_nodes.tsv").open() as handle:
        names = {int(row["id"]): row["name"] for row in csv.DictReader(handle, delimiter="\t")}
    node_ids = np.array(sorted(names))
    centers = apply_affine(t2.affine, np.asarray(ndimage.center_of_mass(tissue_data > 0, regional_data, node_ids)))
    print(f"Tracking from {seed_count:,} white matter seeds and assigning endpoints", flush=True)
    counts, lengths, accepted, representatives, tracking_qc = assign_endpoints(
        tracks, np.where(mask, regional_dwi, 0), dwi.affine, node_ids,
    )
    write_graph(output, node_ids, names, centers, counts, lengths)
    for key, volume in maps.items():
        nib.save(nib.Nifti1Image(volume, dwi.affine), output / f"{key}.nii.gz")
    nib.save(nib.Nifti1Image(regional_dwi, dwi.affine), output / "drawem87_dwi.nii.gz")
    save_trk(StatefulTractogram(accepted, dwi, Space.RASMM), str(output / "between_regions.trk"))

    print("Rendering the graph and representative streamlines on this session's anatomy", flush=True)
    from connectome_viz import write_connectome_view

    display_paths = {edge: [apply_affine(dwi_to_t2, track) for track in paths] for edge, paths in representatives.items()}
    brain_surface = np.isin(tissue_data, (2, 3, 6, 7, 8, 9))
    write_connectome_view(output / "connectome-3d.html", brain_surface, t2.affine, node_ids, centers, counts, display_paths, names)

    qc = {
        "registration_dice_intracranial_labels_vs_dwi_mask": float(dice),
        "drawem87_endpoint_nodes": len(node_ids),
        "present_endpoint_labels_dwi": int(np.count_nonzero(np.isin(node_ids, np.unique(regional_dwi[mask])))),
        "tensor_b_values": sorted(set(bvals[bvals <= 1050].astype(int).tolist())),
        "tracking_b_values": [0, 2600],
        "tracking_model": "deterministic CSA ODF, SH order 6, white matter seeding and stopping",
        "tracking_step_mm": STEP_MM,
        "streamline_length_range_mm": [MIN_LENGTH_MM, MAX_LENGTH_MM],
        "endpoint_radius_mm": ENDPOINT_RADIUS_MM,
        "white_matter_seed_voxels": int(white.sum()),
        "seeds_per_voxel_axis": density,
        "seeds": seed_count,
        **tracking_qc,
        "elapsed_seconds": round(time.perf_counter() - start_time, 1),
    }
    (output / "qc.json").write_text(json.dumps(qc, indent=2) + "\n")
    print(json.dumps(qc, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-dir", type=Path, default=DEFAULT_SESSION)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed-density", type=int, default=1, help="Seeds along each axis of a white matter voxel")
    arguments = parser.parse_args()
    if arguments.seed_density < 1:
        parser.error("--seed-density must be at least one")
    run(arguments.session_dir, arguments.output_dir, arguments.seed_density)
