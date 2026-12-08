#!/usr/bin/env python3
"""Extrapolate background predictions into the high-mass tail from a stable anchor fit and export LaTeX."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import ROOT

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "lib"))
import config as C  # noqa: E402
from sbfit import signal_pars  # noqa: E402


def eval_yield_and_err(tf1: ROOT.TF1, cov: np.ndarray, x_lo: float, x_hi: float, bin_width: float) -> tuple[float, float]:
    """Integrate events/bin TF1 over [x_lo, x_hi] and propagate parameter covariance via finite differences."""
    npar = tf1.GetNpar()
    nom = tf1.Integral(x_lo, x_hi) / bin_width

    grad = np.zeros(npar)
    for i in range(npar):
        p_orig = tf1.GetParameter(i)
        step = max(abs(p_orig) * 1e-5, 1e-6)
        tf1.SetParameter(i, p_orig + step)
        up = tf1.Integral(x_lo, x_hi) / bin_width
        tf1.SetParameter(i, p_orig - step)
        dn = tf1.Integral(x_lo, x_hi) / bin_width
        tf1.SetParameter(i, p_orig)
        grad[i] = (up - dn) / (2.0 * step)

    var = float(grad @ cov @ grad)
    return nom, np.sqrt(max(var, 0.0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--channel", default="ee")
    ap.add_argument("--csv-name", default="window_params_k5_lo1200.csv")
    ap.add_argument("--background", default="kde9", choices=["raw", "kde9"])
    ap.add_argument("--function", default="expo", choices=["expo", "powexp"])
    ap.add_argument("--anchor-mass", type=float, default=2600.0, help="Mass whose passing fit is extrapolated")
    ap.add_argument("--target-masses", nargs="+", type=float, default=[3000, 3600, 4000, 4800, 5600, 6400])
    args = ap.parse_args()

    csv_path = C.RESULTS / args.channel / "26_window_params" / args.csv_name
    df = pd.read_csv(csv_path)

    sub = df[
        (df["background"] == args.background)
        & (df["function"] == args.function)
        & (df["mass"] == args.anchor_mass)
    ]
    if sub.empty:
        raise RuntimeError(f"No row found for {args.background} / {args.function} at mass={args.anchor_mass}")

    row = sub.iloc[0]
    if row["outcome"] != "pass":
        print(f"WARNING: Anchor fit at {args.anchor_mass} GeV has outcome='{row['outcome']}'")

    npar = len(str(row["par_names"]).split())
    tf1 = ROOT.TF1("bkg_extrap", row["formula"], 500.0, 8000.0)
    cov = np.zeros((npar, npar))

    for i in range(npar):
        tf1.SetParameter(i, row[f"p{i}"])
        cov[i, i] = row[f"p{i}_err"] ** 2
        for j in range(i + 1, npar):
            c_ij = row.get(f"cov{i}{j}", 0.0)
            cov[i, j] = cov[j, i] = c_ij

    print(f"Channel: {args.channel} | Template: {args.background} | Func: {args.function}")
    print(f"Anchor: m_WR = {args.anchor_mass:.0f} GeV (window [{row['lo']:.0f}, {row['hi']:.0f}] GeV)\n")
    print(f"{'Target m_WR':>12} | {'Core [GeV]':>17} | {'Extrap N_core':>15} | {'Template N_core':>15}")
    print("-" * 68)

    tex_lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        rf"  \caption{{Extrapolated $\pm 2\sigma$ signal-core background yields in the {args.channel} channel using the \texttt{{{args.function}}} fit anchored at $m_{{W_R}} = {args.anchor_mass:.0f}$\,GeV ($[{row['lo']:.0f}, {row['hi']:.0f}]$\,GeV) on the \texttt{{{args.background}}} template.}}",
        rf"  \label{{tab:extrap_{args.channel}_{args.background}_{args.function}_m{args.anchor_mass:.0f}}}",
        r"  \begin{tabular}{cccc}",
        r"    \toprule",
        r"    Target $m_{W_R}$ [GeV] & $\pm 2\sigma$ Core [GeV] & Extrapolated $N_{\text{core}}$ & Template $N_{\text{core}}$ \\",
        r"    \midrule",
    ]

    for m in args.target_masses:
        mu, sigma = signal_pars(args.channel, m)
        c_lo = mu - C.SIG_CORE_K * sigma
        c_hi = mu + C.SIG_CORE_K * sigma
        pred, pred_err = eval_yield_and_err(tf1, cov, c_lo, c_hi, row["bin_width"])

        t_row = df[(df["background"] == args.background) & (df["function"] == args.function) & (df["mass"] == m)]
        tmpl_term = f"{t_row.iloc[0]['n_core']:.4f}" if not t_row.empty else "N/A"
        tmpl_tex = f"{t_row.iloc[0]['n_core']:.4f}" if not t_row.empty else "--"

        print(f"{m:12.0f} | [{c_lo:6.0f}, {c_hi:6.0f}] | {pred:7.4f} +- {pred_err:6.4f} | {tmpl_term:>15}")
        tex_lines.append(
            rf"    {m:.0f} & $[{c_lo:.0f},\, {c_hi:.0f}]$ & ${pred:.4f} \pm {pred_err:.4f}$ & {tmpl_tex} \\"
        )

    tex_lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]

    out_dir = C.RESULTS / args.channel / "28_extrapolate_tail"
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_path = out_dir / f"extrap_{args.background}_{args.function}_anchor{args.anchor_mass:.0f}.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n")
    print(f"\nWrote LaTeX table -> {tex_path}")


if __name__ == "__main__":
    main()