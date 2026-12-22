"""Render a single-session connectome on its native T2w anatomy."""

import numpy as np
import plotly.graph_objects as go
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes


BACKGROUND = "#f4f8fc"
INK = "#143049"
MUTED = "#49657c"
SURFACE = "#92adc8"
CONNECTION = "#aa481a"
STREAMLINE = "#126f7a"
MAX_EDGES = 35


def _surface(anatomy_mask, anatomy_affine):
    stride = 3
    volume = anatomy_mask[::stride, ::stride, ::stride].astype(np.float32)
    padded = np.pad(volume, 1)
    vertices, faces, _, _ = marching_cubes(gaussian_filter(padded, 0.65), level=0.5)
    voxels = (vertices - 1) * stride
    points = voxels @ anatomy_affine[:3, :3].T + anatomy_affine[:3, 3]
    return points, faces


def _strongest_edges(counts, centers):
    rows, columns = np.nonzero(np.triu(counts, k=1))
    available = np.isfinite(centers).all(axis=1)
    edges = [edge for edge in zip(rows, columns) if available[list(edge)].all()]
    edges.sort(key=lambda edge: (-counts[edge], *edge))
    return edges[:MAX_EDGES], len(rows)


def _preview(path, surface, faces, centers, counts, edges, tracks, total_edges):
    figure = Figure(figsize=(11, 5.2), facecolor=BACKGROUND)
    figure.text(
        0.045, 0.94, "Neonatal structural connectome",
        fontsize=20, fontweight="bold", color=INK,
    )
    figure.text(
        0.047, 0.885, f"dHCP Release 2  ·  Single session  ·  {len(edges)} of {total_edges:,} edges shown",
        fontsize=10, color=MUTED,
    )

    middle = (surface.min(axis=0) + surface.max(axis=0)) / 2
    radius = np.ptp(surface, axis=0).max() * 0.48
    anatomy = surface[faces]
    panels = (
        ("Regional connections", "Line width reflects streamline count"),
        ("Tractography", "Representative streamlines for the displayed edges"),
    )
    for index, (title, caption) in enumerate(panels, 1):
        ax = figure.add_subplot(1, 2, index, projection="3d", facecolor=BACKGROUND)
        ax.add_collection3d(
            Poly3DCollection(anatomy, facecolors=SURFACE, linewidths=0, alpha=0.16)
        )
        ax.set(
            xlim=(middle[0] - radius, middle[0] + radius),
            ylim=(middle[1] - radius, middle[1] + radius),
            zlim=(middle[2] - radius, middle[2] + radius),
        )
        ax.set_box_aspect((1, 1, 1))
        ax.set_proj_type("ortho")
        ax.view_init(elev=27, azim=-62)
        ax.set_axis_off()
        ax.text2D(0.5, 0.03, title, transform=ax.transAxes, ha="center",
                  fontsize=13, fontweight="bold", color=INK)
        ax.text2D(0.5, -0.035, caption, transform=ax.transAxes, ha="center",
                  fontsize=9, color=MUTED)

        if index == 1 and edges:
            maximum = np.log1p(counts[edges[0]])
            for edge in reversed(edges):
                width = 0.6 + 2.3 * np.log1p(counts[edge]) / maximum
                ax.plot(*centers[list(edge)].T, color=CONNECTION, linewidth=width, alpha=0.83)
            nodes = centers[np.unique(edges)]
            ax.scatter(*nodes.T, s=12, color=INK, depthshade=False)
        if index == 2:
            for track in tracks:
                ax.plot(*track.T, color=STREAMLINE, linewidth=1.25, alpha=0.83)

    figure.subplots_adjust(left=0.02, right=0.98, bottom=0.10, top=0.87, wspace=0.00)
    figure.savefig(path, dpi=165, facecolor=BACKGROUND)


def write_connectome_view(
    path, anatomy_mask, anatomy_affine, atlas_labels, centers, counts,
    representative_paths, label_names,
):
    """Save an offline HTML view and a static PNG using T2w world coordinates."""
    surface, faces = _surface(anatomy_mask, anatomy_affine)
    edges, total_edges = _strongest_edges(counts, centers)
    names = [label_names.get(label, f"Region {label}") for label in atlas_labels]
    tracks = [np.asarray(track) for edge in edges for track in representative_paths.get(edge, ())[:2]]

    fig = go.Figure()
    fig.add_trace(go.Mesh3d(
        x=surface[:, 0], y=surface[:, 1], z=surface[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color=SURFACE, opacity=0.20, name="Brain surface", showlegend=True,
        hoverinfo="skip", lighting=dict(ambient=0.75, diffuse=0.7),
    ))

    if edges:
        maximum = np.log1p(counts[edges[0]])
        for index, edge in enumerate(edges):
            source, target = edge
            x, y, z = centers[list(edge)].T
            width = 1.5 + 6 * np.log1p(counts[edge]) / maximum
            hover = f"{names[source]} ↔ {names[target]}<br>{counts[edge]:,} streamlines"
            fig.add_trace(go.Scatter3d(
                x=x, y=y, z=z, mode="lines", name="Regional connections", legendgroup="edges",
                showlegend=index == 0, line=dict(color=CONNECTION, width=width), opacity=0.85,
                hovertemplate=hover + "<extra></extra>",
            ))

        nodes = np.unique(edges)
        x, y, z = centers[nodes].T
        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z, mode="markers", name="Regions",
            marker=dict(size=4, color=INK, line=dict(color="white", width=1)),
            text=[f"{names[index]} · Draw-EM {atlas_labels[index]}" for index in nodes],
            hovertemplate="%{text}<extra></extra>",
        ))

    if tracks:
        separated_tracks = np.concatenate([
            np.vstack((track, [np.nan, np.nan, np.nan])) for track in tracks
        ])
        x, y, z = separated_tracks.T
        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z, mode="lines", name="Representative streamlines",
            visible="legendonly", line=dict(color=STREAMLINE, width=3), hoverinfo="skip",
        ))

    hidden_axis = dict(visible=False, showbackground=False)
    fig.update_layout(
        title=dict(
            text=(
                "Neonatal structural connectome<br>"
                f"<sup>dHCP Release 2 · Single session · {len(edges)} of {total_edges:,} "
                "edges shown · Line width reflects streamline count</sup>"
            ),
            automargin=True, x=0.02, xanchor="left",
        ),
        scene=dict(
            xaxis=hidden_axis, yaxis=hidden_axis, zaxis=hidden_axis,
            aspectmode="data", dragmode="orbit",
            camera=dict(eye=dict(x=1.25, y=-1.85, z=1.05), projection=dict(type="orthographic")),
            bgcolor=BACKGROUND,
        ),
        legend=dict(x=0.02, y=0.98, bgcolor="rgba(244,248,252,0.82)", groupclick="togglegroup"),
        font=dict(family="Arial, sans-serif", color=INK),
        margin=dict(l=12, r=12, b=36, t=86),
        height=730, paper_bgcolor=BACKGROUND, hoverlabel=dict(bgcolor="white", font_color=INK),
        annotations=[dict(
            x=0.02, y=-0.015, xref="paper", yref="paper", xanchor="left", yanchor="top",
            text="Drag to rotate. Select legend items to toggle layers.",
            showarrow=False, font=dict(size=12, color=MUTED),
        )],
    )
    fig.write_html(path, include_plotlyjs=True, config={"responsive": True, "displaylogo": False})
    _preview(path.with_suffix(".png"), surface, faces, centers, counts, edges, tracks, total_edges)
