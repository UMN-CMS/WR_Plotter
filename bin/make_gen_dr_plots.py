#!/usr/bin/env python3
"""Plot generator-level dR distributions and 2D (m_WR, m_N) mean/variance maps for signal.

Reads all signal mass points (WRAnalyzer_signal_WR<M>_N<m>.root) in an analysis
set and produces, per region and per gen_dR_* observable:

  1) 1D overlay plots of several reference (or --signal) mass points:
       <plots>/<Run>/<Year>/<Era>/<dir>/signal_outputs/gen_dr/<region>/<var>_<region>.pdf

  2) 2D interpolated maps of the distribution mean and variance across the
     (m_WR, m_N) mass plane, with discrete mass points overlaid:
       <plots>/<Run>/<Year>/<Era>/<dir>/signal_outputs/gen_dr/<region>/<var>_<region>_mean.pdf
       <plots>/<Run>/<Year>/<Era>/<dir>/signal_outputs/gen_dr/<region>/<var>_<region>_variance.pdf

Examples:
    python bin/make_gen_dr_plots.py --era RunIII2024Summer24 --dir 20261008_skims_v2
    python bin/make_gen_dr_plots.py --era RunIII2024Summer24 --dir 20261008_skims_v2 --normalize
    python bin/make_gen_dr_plots.py --era RunIII2024Summer24 --dir 20261008_skims_v2 -r resolved_sr,boosted_sr --local-plots
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from scipy.interpolate import griddata

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    _tqdm = None

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wrplotter.cli_utils import (
    add_era_args,
    add_output_args,
    parse_multi,
    select_regions,
    setup_logging,
)
from wrplotter.config import default_signals, list_eras, load_lumi
from wrplotter.histogram_cache import read_hist
from wrplotter.histogram_utils import for_drawing, sum_hists
from wrplotter.inputs import make_inputs, mass_point
from wrplotter.paths import SIGNAL_OUTPUTS, plots_base, save_figure
from wrplotter.plotting_helpers import (
    FONT_SIZE_LABEL,
    FONT_SIZE_LEGEND,
    FONT_SIZE_TITLE,
    SIGNAL_COLORS,
    SIGNAL_STYLES,
    cms_label,
    fit_header,
    log_ylim,
    signal_label,
)
from wrplotter.regions import regions_by_name

GEN_DR_VARS: tuple[tuple[str, str], ...] = (
    ("gen_dR_l1_l2", r"Generator $\Delta R(\ell_1, \ell_2)$"),
    ("gen_dR_l1_j1", r"Generator $\Delta R(\ell_1, j_1)$"),
    ("gen_dR_l1_j2", r"Generator $\Delta R(\ell_1, j_2)$"),
    ("gen_dR_l2_j1", r"Generator $\Delta R(\ell_2, j_1)$"),
    ("gen_dR_l2_j2", r"Generator $\Delta R(\ell_2, j_2)$"),
    ("gen_dR_j1_j2", r"Generator $\Delta R(j_1, j_2)$"),
)


def _progress(iterable, *, desc: str, unit: str = "it"):
    """Wrap *iterable* with tqdm if installed, otherwise print a lightweight inline progress bar."""
    if _tqdm is not None:
        return _tqdm(iterable, desc=desc, unit=unit, dynamic_ncols=True)

    items = list(iterable)
    total = len(items)

    def _gen():
        start = time.monotonic()
        width = 30
        for idx, item in enumerate(items, 1):
            frac = idx / total if total else 1.0
            filled = int(width * frac)
            bar = "#" * filled + "-" * (width - filled)
            elapsed = time.monotonic() - start
            rate = idx / elapsed if elapsed > 0 else 0.0
            eta = (total - idx) / rate if rate > 0 else 0.0
            sys.stderr.write(
                f"\r{desc}: [{bar}] {idx}/{total} {unit} "
                f"({frac * 100:5.1f}%, {rate:4.1f} {unit}/s, ETA {eta:4.0f}s)"
            )
            sys.stderr.flush()
            yield item
        if total:
            sys.stderr.write("\n")
            sys.stderr.flush()

    return _gen()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    add_era_args(parser, required=False)
    add_output_args(parser)
    parser.add_argument(
        "--regions", "-r",
        action="append",
        default=None,
        help="Region name(s) or shorthand aliases (default: all regions for the era).",
    )
    parser.add_argument(
        "--variables", "-v",
        action="append",
        default=None,
        help="gen_dR_* variable name(s) (default: all 6 combinations).",
    )
    parser.add_argument(
        "--signal", "-s",
        dest="signal",
        action="append",
        default=None,
        help="Signal sample(s) for the 1D overlay plots, e.g. signal_WR4000_N2100. "
             "Default: the era's reference points (data/lumi.yaml cutflow_signals_<topology>).",
    )
    parser.add_argument(
        "--rebin",
        type=int,
        default=2,
        help="Integer rebin factor for the 1D overlay histograms (default: 2 -> bin width 0.1).",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Normalize each signal curve in the 1D overlay plots to unit area (shape comparison).",
    )
    parser.add_argument(
        "--logy",
        action="store_true",
        help="Use a logarithmic y-axis for the 1D overlay plots.",
    )
    parser.add_argument(
        "--interp",
        choices=("linear", "cubic", "nearest"),
        default="linear",
        help="2D interpolation method across (m_WR, m_N) points (default: linear).",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=250,
        help="Resolution per axis for the 2D interpolated grid (default: 250).",
    )
    parser.add_argument(
        "--min-yield",
        type=float,
        default=0.0,
        help="Minimum positive event yield required to include a mass point in the 2D mean/variance map (default: > 0).",
    )
    parser.add_argument("--list-eras", action="store_true", help="List eras and exit.")
    parser.add_argument("--list-regions", action="store_true", help="List regions and exit.")
    args = parser.parse_args()

    if args.list_eras:
        print("Available eras:\n" + "\n".join(f"  - {e}" for e in list_eras()))
        sys.exit(0)
    if not args.era:
        parser.error("--era is required (unless using --list-eras)")
    if args.list_regions:
        print(f"Regions for era '{args.era}':")
        for name in sorted(regions_by_name(args.era)):
            print(f"  - {name}")
        sys.exit(0)

    args.regions = parse_multi(args.regions)
    args.variables = parse_multi(args.variables)
    args.signal = parse_multi(args.signal)
    return args


def _load_signal_hist(inputs, point: str, region_name: str, var_name: str):
    """Sum the Nominal 1D histogram for signal *point* (e.g. 'WR4000_N2100') across sub-eras."""
    sample = point if point.startswith("signal_") else f"signal_{point}"
    files = inputs.files_for(sample)
    if not files:
        return None
    parts = []
    for fpath in files:
        h = read_hist(fpath, f"{region_name}/{var_name}")
        if h is None:
            h = read_hist(fpath, f"{region_name}/{var_name}_{region_name}")
        if h is not None:
            parts.append(h)
    return sum_hists(parts)


def _weighted_mean_and_variance(h) -> tuple[float, float, float] | None:
    """Compute (sum_w, weighted_mean, weighted_variance) from bin centers and contents."""
    vals = np.asarray(h.values(), dtype=np.float64)
    edges = np.asarray(h.axes[0].edges, dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])

    pos = vals > 0
    if not np.any(pos):
        return None
    w = vals[pos]
    x = centers[pos]
    sum_w = float(np.sum(w))
    if sum_w <= 0:
        return None
    mean = float(np.sum(w * x) / sum_w)
    var = float(np.sum(w * (x - mean) ** 2) / sum_w)
    return sum_w, mean, var


def plot_1d_overlay(
    region,
    var_name: str,
    var_label: str,
    signal_hists: dict[str, object],
    *,
    lumi: float,
    com: float,
    rebin: int = 1,
    normalize: bool = False,
    logy: bool = False,
):
    """Draw overlaid 1D signal distributions for one (region, variable)."""
    hep.style.use("CMS")
    fig, ax = plt.subplots(figsize=(10, 8))

    drawn_arrays = []
    bw = None
    for idx, (sig_name, h_raw) in enumerate(signal_hists.items()):
        h = h_raw[:: rebin * 1j] if rebin > 1 else h_raw
        if bw is None:
            widths = np.diff(np.asarray(h.axes[0].edges))
            bw = float(widths[0])

        vals = np.asarray(h.values(), dtype=np.float64)
        if normalize:
            integral = float(np.sum(vals))
            if integral > 0:
                h = h / integral
                vals = vals / integral

        drawn_arrays.append(vals)
        hep.histplot(
            for_drawing(h),
            label=signal_label(sig_name),
            color=SIGNAL_COLORS[idx % len(SIGNAL_COLORS)],
            linestyle=SIGNAL_STYLES[idx % len(SIGNAL_STYLES)],
            histtype="step",
            linewidth=3,
            yerr=False,
            ax=ax,
            flow="hint",
        )

    first_h = next(iter(signal_hists.values()))
    edges = np.asarray((first_h[:: rebin * 1j] if rebin > 1 else first_h).axes[0].edges)
    ax.set_xlim(float(edges[0]), float(edges[-1]))
    ax.set_xlabel(var_label)

    if normalize:
        ax.set_ylabel(f"Normalized events / {bw:.2g}" if bw is not None else "Normalized events")
    else:
        ax.set_ylabel(f"Events / {bw:.2g}" if bw is not None else "Events")

    if logy:
        ax.set_yscale("log")
        ax.set_ylim(*log_ylim(drawn_arrays))
    else:
        ymax = max((float(np.max(a)) for a in drawn_arrays if a.size), default=1.0)
        ax.set_ylim(0.0, ymax * 1.35 if ymax > 0 else 1.0)

    alias = region.tlatex_alias.replace("\\n", "\n")
    cms_label(
        ax,
        lumi,
        com,
        data=False,
        text=alias,
        year=region.year,
        fontsize=FONT_SIZE_LABEL,
        text_fontsize=FONT_SIZE_TITLE,
    )
    ax.legend(loc="upper right", fontsize=FONT_SIZE_LEGEND)
    fit_header(ax)
    return fig


def plot_2d_mass_plane(
    region,
    var_label: str,
    m_wr: np.ndarray,
    m_n: np.ndarray,
    z_vals: np.ndarray,
    *,
    metric_label: str,
    lumi: float,
    com: float,
    interp_method: str = "linear",
    grid_size: int = 250,
):
    """Draw a 2D interpolated heatmap over (m_WR, m_N) with discrete points overlaid."""
    hep.style.use("CMS")
    fig, ax = plt.subplots(figsize=(10.5, 8.5))

    x_min, x_max = float(np.min(m_wr)), float(np.max(m_wr))
    y_min, y_max = float(np.min(m_n)), float(np.max(m_n))

    xi = np.linspace(x_min, x_max, grid_size)
    yi = np.linspace(y_min, y_max, grid_size)
    grid_x, grid_y = np.meshgrid(xi, yi)

    points = np.column_stack((m_wr, m_n))
    if len(points) >= 3 and len(np.unique(m_wr)) > 1 and len(np.unique(m_n)) > 1:
        grid_z = griddata(points, z_vals, (grid_x, grid_y), method=interp_method)
        # Mask unphysical region (m_N >= m_WR) in case triangulation bridges across the diagonal
        grid_z = np.where(grid_y >= grid_x, np.nan, grid_z)
    else:
        grid_z = np.full_like(grid_x, np.nan)

    vmin, vmax = float(np.nanmin(z_vals)), float(np.nanmax(z_vals))
    if np.isclose(vmin, vmax):
        vmin -= 0.05
        vmax += 0.05

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="white", alpha=0.0)

    mesh = ax.pcolormesh(
        grid_x,
        grid_y,
        grid_z,
        shading="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    ax.scatter(
        m_wr,
        m_n,
        c=z_vals,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        s=55,
        edgecolors="black",
        linewidths=0.9,
        zorder=4,
        label="Simulated mass points",
    )

    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label(f"{metric_label} of {var_label}", fontsize=FONT_SIZE_TITLE)

    # Diagonal reference line m_N = m_WR
    diag_lo = max(x_min, y_min)
    diag_hi = min(x_max, y_max)
    if diag_hi > diag_lo:
        ax.plot([diag_lo, diag_hi], [diag_lo, diag_hi], ls="--", lw=1.2, color="0.45", zorder=3)

    x_pad = 0.05 * max(x_max - x_min, 200.0)
    y_pad = 0.05 * max(y_max - y_min, 100.0)
    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)
    ax.set_xlabel(r"$m_{W_R}$ [GeV]")
    ax.set_ylabel(r"$m_N$ [GeV]")

    alias = region.tlatex_alias.replace("\\n", "\n")
    cms_label(
        ax,
        lumi,
        com,
        data=False,
        text=alias,
        year=region.year,
        fontsize=FONT_SIZE_LABEL,
        text_fontsize=FONT_SIZE_TITLE,
    )
    fit_header(ax)
    return fig


def main():
    args = parse_args()
    setup_logging(args.verbose)

    info = load_lumi(args.era)
    run, year, lumi, com = info["run"], info["year"], info["lumi"], info.get("com", 13.6)
    regions = select_regions(args.era, args.regions)

    var_map = dict(GEN_DR_VARS)
    if args.variables:
        unknown = [v for v in args.variables if v not in var_map]
        if unknown:
            logging.error("Unknown variable(s): %s. Valid: %s", ", ".join(unknown), ", ".join(var_map))
            sys.exit(2)
        selected_vars = [(v, var_map[v]) for v in args.variables]
    else:
        selected_vars = list(GEN_DR_VARS)

    try:
        inputs = make_inputs(args.era, args.dir, with_dy=False)[0]
    except (FileNotFoundError, ValueError) as exc:
        logging.error(str(exc))
        sys.exit(2)

    all_points = inputs.signal_points()
    if not all_points:
        logging.error("No WRAnalyzer_signal_*.root files found in %s", ", ".join(str(d) for d in inputs.dirs))
        sys.exit(2)

    logging.info("Found %d signal mass points for %s (%s)", len(all_points), args.era, args.dir or "base")
    out_root = plots_base(run, year, args.era, args.dir or None, eos=args.eos) / SIGNAL_OUTPUTS / "gen_dr"

    # Phase 1: Read every mass point once so _open_root / keys_in_file stay warm in cache
    overlay_targets = {
        region.name: set(
            args.signal or default_signals(info, boosted=region.is_boosted, for_cutflow=True)
        )
        for region in regions
    }
    overlay_store: dict[tuple[str, str], dict[str, object]] = {}
    stats_store: dict[tuple[str, str], list[tuple[int, int, float, float]]] = {}

    for pt in _progress(all_points, desc="Reading signal files", unit="file"):
        masses = mass_point(pt)
        if masses is None:
            continue
        for region in regions:
            is_overlay = pt in overlay_targets[region.name] or f"signal_{pt}" in overlay_targets[region.name]
            for var_name, _ in selected_vars:
                h = _load_signal_hist(inputs, pt, region.name, var_name)
                if h is None:
                    continue
                if is_overlay and np.sum(h.values()) > 0:
                    overlay_store.setdefault((region.name, var_name), {})[pt] = h
                stats = _weighted_mean_and_variance(h)
                if stats is not None:
                    sum_w, mean_val, var_val = stats
                    if sum_w > args.min_yield:
                        stats_store.setdefault((region.name, var_name), []).append(
                            (masses[0], masses[1], mean_val, var_val)
                        )

    # Phase 2: Render and save 1D overlay and 2D mean/variance plots
    tasks = [(region, var_name, var_label) for region in regions for var_name, var_label in selected_vars]
    n_saved = n_skipped = n_failed = 0
    for region, var_name, var_label in _progress(tasks, desc="Rendering plots", unit="var"):
        # 1) 1D overlay plot for reference / requested mass points
        raw_overlays = overlay_store.get((region.name, var_name), {})
        ordered_keys = [
            pt for pt in (args.signal or default_signals(info, boosted=region.is_boosted, for_cutflow=True))
            for k in (pt, pt.removeprefix("signal_"))
            if k in raw_overlays
        ]
        overlay_hists = {k: raw_overlays[k] for k in dict.fromkeys(ordered_keys)}

        if overlay_hists:
            fig_1d = plot_1d_overlay(
                region,
                var_name,
                var_label,
                overlay_hists,
                lumi=lumi,
                com=com,
                rebin=args.rebin,
                normalize=args.normalize,
                logy=args.logy,
            )
            out_1d = out_root / region.name / f"{var_name}_{region.name}.pdf"
            try:
                save_figure(fig_1d, out_1d)
                n_saved += 1
            except Exception as exc:
                logging.error("Failed to save %s: %s", out_1d, exc)
                n_failed += 1
            finally:
                plt.close(fig_1d)
        else:
            logging.warning("No non-empty overlay histograms for %s / %s", region.name, var_name)
            n_skipped += 1

        # 2) 2D (m_WR, m_N) mean and variance maps across all available mass points
        pts_stats = stats_store.get((region.name, var_name), [])
        if len(pts_stats) < 3:
            logging.warning(
                "Fewer than 3 populated mass points (%d) for %s / %s; skipping 2D maps.",
                len(pts_stats),
                region.name,
                var_name,
            )
            n_skipped += 2
            continue

        arr = np.asarray(pts_stats, dtype=np.float64)
        m_wr_arr, m_n_arr, mean_arr, var_arr = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        for suffix, metric_title, values in (
            ("mean", "Mean", mean_arr),
            ("variance", "Variance", var_arr),
        ):
            fig_2d = plot_2d_mass_plane(
                region,
                var_label,
                m_wr_arr,
                m_n_arr,
                values,
                metric_label=metric_title,
                lumi=lumi,
                com=com,
                interp_method=args.interp,
                grid_size=args.grid_size,
            )
            out_2d = out_root / region.name / f"{var_name}_{region.name}_{suffix}.pdf"
            try:
                save_figure(fig_2d, out_2d)
                n_saved += 1
            except Exception as exc:
                logging.error("Failed to save %s: %s", out_2d, exc)
                n_failed += 1
            finally:
                plt.close(fig_2d)

    logging.info("Done: %d saved, %d skipped, %d failed. Output: %s", n_saved, n_skipped, n_failed, out_root)
    if n_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()