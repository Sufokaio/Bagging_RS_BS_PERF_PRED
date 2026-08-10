# Shared matplotlib styling: palettes, hue order, chrome for all figures.

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]

BASE_LEARNER_ORDER = ["HINNPerf", "KRR", "RT", "SVR"]
BASE_LEARNER_COLORS = dict(zip(BASE_LEARNER_ORDER, CATEGORICAL[:4]))

STRATEGY_ORDER = ["bagging", "rs", "rp"]
STRATEGY_COLORS = dict(zip(STRATEGY_ORDER, CATEGORICAL[:3]))
STRATEGY_LABELS = {"bagging": "Bagging", "rs": "Random Subspace", "rp": "Random Patches"}

COMBINER_ORDER = ["mean", "median"]
COMBINER_COLORS = dict(zip(COMBINER_ORDER, [CATEGORICAL[0], CATEGORICAL[1]]))

SEQUENTIAL_STEPS = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQUENTIAL_STEPS)

DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#184f95", "#6da7ec", "#f0efec", "#ec9a9a", "#e34948"]
)

INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
SURFACE = "#fcfcfb"

plt.rcParams.update({
    "font.family": "sans-serif",
    "text.color": INK_PRIMARY,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK_SECONDARY,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "grid.color": GRIDLINE,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


def ds_label(ds):
    return ds.upper() if ds not in ("bdbc", "hipacc", "hsmgp") else ds.upper()


def save_figure(fig, path, dpi=150):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout(pad=0.6)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def fmt_cell(center_val, spread_val, rank_val, val_fmt="{:.2f}", rank_fmt="{:.1f}", latex=True):
    base = f"{val_fmt.format(center_val)} ({val_fmt.format(spread_val)})"
    if latex:
        return base + f"$_{{{rank_fmt.format(rank_val)}}}$"
    return base + f" [{rank_fmt.format(rank_val)}]"


def save_table(df, path, index=False, float_format="%.3f", latex=True, caption=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=index, float_format=float_format)

    if latex:
        stem = os.path.splitext(os.path.basename(path))[0]
        tex_path = os.path.splitext(path)[0] + ".tex"
        tabular = df.to_latex(index=index, float_format=float_format, na_rep="--", escape=True)
        if caption:
            body = (
                "\\begin{table}[t]\n\\centering\n"
                f"\\caption{{{caption}}}\n\\label{{tab:{stem}}}\n"
                f"{tabular}\\end{{table}}\n"
            )
        else:
            body = f"% {stem}\n" + tabular
        with open(tex_path, "w", encoding="utf-8") as f:
            f.write(body)

    return path
