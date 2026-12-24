"""The Scientific Reports format of every figure and table."""

import os

import matplotlib
import matplotlib._mathtext
import matplotlib.pyplot as plt
import numpy as np

MM = 1 / 25.4  # inches per millimetre
WIDTH_1COL = 89 * MM
# the text block of the draft's template (sn-jnl, 372 pt), so figures print at their drawn size there
WIDTH_2COL = 131 * MM
MAX_HEIGHT = 247 * MM  # the tallest printed figure
FONT_SIZE = 7
LINE_WIDTH = 1.0  # the thinnest line, in points
PNG_DPI = 300
MIN_SCRIPT_SIZE = 5  # sub- and superscripts in maths, the smallest printed text (pt)
# figures.py sets False: the paper's captions say what each figure shows
TITLES = True
U_LABEL = r"$u = \log_{10}|H - H_\mathrm{m}|$"
V_LABEL = r"$v = \log_{10}|H - H_\mathrm{gr}|$"


def set_style():
    # constrained layout keeps the saved file at the drawn size
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "sans",
            "mathtext.it": "sans:italic",
            "mathtext.bf": "sans:bold",
            "font.size": FONT_SIZE,
            "axes.titlesize": FONT_SIZE,
            "axes.labelsize": FONT_SIZE,
            "xtick.labelsize": FONT_SIZE,
            "ytick.labelsize": FONT_SIZE,
            "legend.fontsize": FONT_SIZE,
            "legend.title_fontsize": FONT_SIZE,
            "figure.titlesize": FONT_SIZE,
            "legend.frameon": False,
            "axes.linewidth": LINE_WIDTH,
            "lines.linewidth": LINE_WIDTH,
            "patch.linewidth": LINE_WIDTH,
            "hatch.linewidth": LINE_WIDTH,
            "xtick.major.width": LINE_WIDTH,
            "ytick.major.width": LINE_WIDTH,
            "xtick.minor.width": LINE_WIDTH,
            "ytick.minor.width": LINE_WIDTH,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.titlepad": 3,
            "axes.labelpad": 2,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "figure.constrained_layout.use": True,
            "figure.constrained_layout.h_pad": 0.03,
            "figure.constrained_layout.w_pad": 0.03,
            "pdf.fonttype": 42,  # TrueType in the PDF, so the text stays editable
        }
    )
    # maths scripts shrink to 0.7 of the text, below MIN_SCRIPT_SIZE, and matplotlib has no public setting for it.
    # shortcut: a private constant of the pinned matplotlib, check it after an upgrade
    matplotlib._mathtext.SHRINK_FACTOR = MIN_SCRIPT_SIZE / FONT_SIZE


def suptitle(fig, text):
    if TITLES:
        fig.suptitle(text)


def figure(width, height, rows=1, columns=1, **kwargs):
    assert height <= MAX_HEIGHT + 1e-9, f"a figure is at most {MAX_HEIGHT / MM:.0f} mm tall"
    return plt.subplots(rows, columns, figsize=(width, height), squeeze=False, **kwargs)


def panel_label(ax, index):
    ax.text(
        -0.02,
        1.02,
        "abcdefghijklmnopqrstuvwxyz"[index],
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontweight="bold",
        fontsize=FONT_SIZE,
    )


def label_panels(axes):
    index = 0
    for ax in axes:
        if ax.get_visible():
            panel_label(ax, index)
            index += 1


def state_colours(k):
    return plt.cm.viridis(np.linspace(0, 1, k))


def save(fig, path):
    stem, _ = os.path.splitext(path)
    # no creation date, so a PDF changes only when its drawing does
    fig.savefig(stem + ".pdf", metadata={"CreationDate": None})
    fig.savefig(stem + ".png", dpi=PNG_DPI)
    plt.close(fig)


def table_tex(table, caption, label, path, left=1):
    columns = list(table.columns)
    alignment = "l" * left + "r" * (len(columns) - left)
    lines = [
        "\\begin{table}[ht]",
        f"\\caption{{{caption}}}\\label{{{label}}}",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}" + alignment + "}",
        "\\toprule",
        " & ".join(f"\\textbf{{{c}}}" for c in columns) + " \\\\",
        "\\midrule",
    ]
    for _, row in table.iterrows():
        cells = ["" if isinstance(value, float) and np.isnan(value) else str(value) for value in row]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\botrule", "\\end{tabular*}", "\\end{table}"]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


set_style()
