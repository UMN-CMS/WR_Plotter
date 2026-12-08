#!/usr/bin/env python3
"""Audit high-mass window fit stability and export tail background predictions as LaTeX tables."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--channels", nargs="+", default=C.CHANNELS)
    ap.add_argument("--csv-name", default="window_params_k5_lo1200.csv")
    ap.add_argument("--mass-min", type=float, default=2800.0, help="Focus on tail masses >= this GeV")
    args = ap.parse_args()

    for ch in args.channels:
        csv_path = C.RESULTS / ch / "26_window_params" / args.csv_name
        if not csv_path.exists():
            print(f"[{ch}] Missing {csv_path}")
            continue

        out_dir = C.RESULTS / ch / "27_tail_diagnostics"
        out_dir.mkdir(parents=True, exist_ok=True)

        df = pd.read_csv(csv_path)
        tail = df[df["mass"] >= args.mass_min].copy()

        print(f"\n==================== CHANNEL: {ch} (mass >= {args.mass_min:.0f} GeV) ====================")
        summary = (
            tail.groupby(["background", "function", "outcome"])
            .size()
            .unstack(fill_value=0)
        )
        print("\n--- Bkg-Only Fit Outcomes ---")
        print(summary)

        tex_outcomes = out_dir / f"outcomes_m{args.mass_min:.0f}.tex"
        summary_tex = summary.to_latex(
            caption=f"Background-only fit outcomes for $m_{{W_R}} \\ge {args.mass_min:.0f}$\\,GeV ({ch} channel).",
            label=f"tab:outcomes_{ch}",
        )
        tex_outcomes.write_text(summary_tex)

        tail["spurious_pull"] = tail["nsig_sb"] / tail["nsig_sb_err"]
        piv = tail.pivot_table(
            index="mass",
            columns=["background", "function"],
            values=["n_window", "n_core", "spurious_pull"],
            aggfunc="first",
        )
        piv.index = piv.index.astype(int)
        print("\n--- Tail Core Yields & Spurious Signal Pull (nsig_sb / err) ---")
        print(piv.round(3).to_string())

        tex_yields = out_dir / f"tail_yields_m{args.mass_min:.0f}.tex"
        yields_tex = piv.round(3).to_latex(
            float_format="%.3f",
            multicolumn_format="c",
            caption=f"Tail window yields, $\\pm 2\\sigma$ core yields, and spurious signal pulls for $m_{{W_R}} \\ge {args.mass_min:.0f}$\\,GeV ({ch} channel).",
            label=f"tab:tail_yields_{ch}",
        )
        tex_yields.write_text(yields_tex)
        print(f"\nWrote LaTeX tables:\n  {tex_outcomes}\n  {tex_yields}")


if __name__ == "__main__":
    main()