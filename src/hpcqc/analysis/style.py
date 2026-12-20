"""Shared figure style: colours (CVD-separable categorical order), axis styling and small helpers."""

COLORS = ["#2a6fdb", "#e8710a", "#1a9e77", "#c2398a", "#7a5af8", "#8c6d1f", "#0e8fa6", "#5c6470"]
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
C1, C2, C3 = "#2a6fdb", "#e8710a", "#1a9e77"  # blue, orange, green: CVD-separable trio


def style_axes(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def integer_x(ax):
    from matplotlib.ticker import MaxNLocator

    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def log_format(ax):
    """Plain numbers on a log y axis, with minor labels when the data span less than two decades."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    lo, hi = ax.get_ylim()
    f = FuncFormatter(lambda v, _: f"{v:.3g}")
    ax.yaxis.set_major_formatter(f)
    if lo > 0 and hi / lo < 100:
        ax.yaxis.set_minor_locator(LogLocator(subs=(2, 3, 5)))
        ax.yaxis.set_minor_formatter(f)
    else:
        ax.yaxis.set_minor_formatter(NullFormatter())


def empty_panel(ax, text):
    ax.text(0.5, 0.5, text, ha="center", va="center", color=MUTED, fontsize=9, transform=ax.transAxes, wrap=True)
    ax.set_xticks([])
    ax.set_yticks([])
