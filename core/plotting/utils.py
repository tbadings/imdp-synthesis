from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, FuncFormatter
from matplotlib.collections import LineCollection

from core.box import as_boxes

mpl.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'mathtext.fontset': 'cm', 'hatch.linewidth': 0.3})

# Color constants
GOAL_COLOR = 'forestgreen'
CRITICAL_COLOR = 'crimson'
UNACTIVE_COLOR = 'darkred'
START_COLOR = 'black'
END_COLOR = 'black'
X0_COLOR = 'royalblue'
GOAL_HATCH = '//////'
CRITICAL_HATCH = 'xxxxxx'

def col(c):
    # Resolve color name or LaTeX tint
    if isinstance(c, str) and '!' in c:
        name, pct = c.split('!')
        rgb = mcolors.to_rgb(name)
        p = float(pct) / 100
        return tuple(p * x + (1 - p) for x in rgb)
    return c

def plot_boxes(ax, args, model, plot_dimensions=[0, 1], labels=False, latex=False, size=12):
    # Target and unsafe regions
    d = plot_dimensions
    sets = [(model.goal, GOAL_COLOR, 'darkgreen', GOAL_HATCH, r'$\mathcal{X}_T$' if latex else 'X_T'),
            (model.critical, CRITICAL_COLOR, 'darkred', CRITICAL_HATCH, r'$\mathcal{X}_U$' if latex else 'X_U')]
    for boxes, fc, ec, hatch, lbl in sets:
        for s in boxes:
            w, h = s.width[d]
            ax.add_patch(Rectangle(s.lower[d], w, h, facecolor=col(fc), alpha=0.4, edgecolor=col(ec), lw=0, hatch=hatch))
            if labels:
                ax.annotate(lbl, s.center[d], color=col(ec), fontsize=size + 2, ha='center', va='center')
    for s in getattr(model, 'charging_station', []):
        if args.paper_figures:
            fs = 120
        else:
            fs = 40
        ax.add_patch(Rectangle(s.lower[d], *s.width[d], facecolor=col('gold'), alpha=0.4, lw=1, zorder=10))
        ax.text(*s.center[d], '⚡', fontsize=fs , ha='center', va='center', color=col('darkgoldenrod'), zorder=11)
        ax.annotate('charging\npad', s.center[d],
                    xytext=(0, -0.5 * fs), textcoords='offset points',
                    fontsize=0.3 * fs, ha='center', va='top',
                    color=col('darkgoldenrod'), zorder=11)

def plot_initial_states(ax, model, plot_dimensions):
    '''
    Draw each box of the initial states x0 that has a width in the plotted dimensions (a single initial state is not
    drawn).

    :return: The first patch (labeled, for a legend), or None
    '''
    d = list(plot_dimensions)
    patches = [ax.add_patch(Rectangle(box.lower[d], *box.width[d], facecolor=mcolors.to_rgba(col(X0_COLOR), 0.3),
                                      edgecolor=col(X0_COLOR), lw=1.5, zorder=3,
                                      label='Initial states' if i == 0 else None))
               for i, box in enumerate(b for b in as_boxes(model.x0) if np.any(b.width[d] > 0))]
    return patches[0] if patches else None

def plot_grid(ax, state_min, state_max, size=[1, 1]):
    # Background grid lines
    X = np.arange(state_min[0] // size[0], state_max[0] // size[0] + 1) * size[0]
    Y = np.arange(state_min[1] // size[1], state_max[1] // size[1] + 1) * size[1]
    ax.hlines(Y, state_min[0] - 1, state_max[0] + 1, color=col('lightgray'), lw=0.5, ls=':', alpha=0.8)
    ax.vlines(X, state_min[1] - 1, state_max[1] + 1, color=col('lightgray'), lw=0.5, ls=':', alpha=0.8)

def set_plot_ticks(ax, state_min=None, state_max=None, width=None):
    # Ticks and numeric format
    fmt = FuncFormatter(lambda v, p: f'{round(v, 1):g}')
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        axis.set_major_formatter(fmt)
    ax.tick_params(labelsize=18, direction='out', length=5, width=1, color=col('dimgray'))

def set_plot_lims(ax, state_min, state_max):
    # State space limits
    ax.set_xlim(state_min[0], state_max[0])
    ax.set_ylim(state_min[1], state_max[1])

def style_axes(ax):
    # Frame and subtle grid
    for s in ('top', 'bottom', 'left', 'right'):
        ax.spines[s].set_visible(True)
        ax.spines[s].set_color(col('gray'))
    ax.grid(True, ls=':', color=col('lightgray'), lw=0.5, alpha=0.8)

def save_fig(fig, path_without_ext, pad_inches=0.1):
    # Save PDF and PNG (pad_inches: whitespace around the tight bounding box; 0.1 is matplotlib's default)
    p = Path(path_without_ext)
    p.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{p}.{ext}', bbox_inches='tight', pad_inches=pad_inches, dpi=300)
    plt.close(fig)

def plot_missing_cells(ax, x, y, w=1, h=1, zorder=4):
    # Cross pattern for inactive states
    if len(x) == 0:
        return
    segs = np.empty((len(x) * 2, 2, 2))
    segs[0::2, 0, :] = np.column_stack([x, y])
    segs[0::2, 1, :] = np.column_stack([x + w, y + h])
    segs[1::2, 0, :] = np.column_stack([x, y + h])
    segs[1::2, 1, :] = np.column_stack([x + w, y])
    ax.add_collection(LineCollection(segs, colors=col(UNACTIVE_COLOR), lw=0.4, alpha=0.7, zorder=zorder))
