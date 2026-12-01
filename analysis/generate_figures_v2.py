"""Generate 5 publication-grade, matched-serif vector figures (PDF + 300 DPI PNG)
for the MHCD7001 Urban Health term paper / working manuscript.
Typography: Palatino Linotype (matched 1:1 with XeLaTeX body font), zero em-dashes,
colorblind-safe Nature Cities / Lancet Planetary Health inspired palette, zero overlap.
"""
from pathlib import Path
import json, math, collections
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Circle, Rectangle, FancyBboxPatch
from matplotlib.collections import PatchCollection, LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ORIG = Path(__file__).resolve().parent.parent / 'raw_reproduce'
V2 = Path(__file__).resolve().parent.parent
RES = V2 / 'results_v2'
EXT = V2 / 'data_ext'
FIG = V2 / 'figures'
FIG.mkdir(parents=True, exist_ok=True)

# Colorblind-safe refined academic palette
NAVY = '#1B365D'
SLATE = '#3A7CA5'
TERRA = '#C84B31'
AMBER = '#D9822B'
TEAL = '#2A8C82'
PLUM = '#6C4F7B'
INK = '#1E293B'
MUTED = '#64748B'
LIGHTBG = '#F5F7FA'
BORDER = '#CBD5E1'
GRID = '#E2E8F0'

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Palatino Linotype', 'Palatino', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 8.5,
    'axes.titlesize': 9.5,
    'axes.titleweight': 'bold',
    'axes.labelsize': 8.5,
    'xtick.labelsize': 7.8,
    'ytick.labelsize': 7.8,
    'legend.fontsize': 7.6,
    'text.color': INK,
    'axes.labelcolor': INK,
    'axes.edgecolor': '#94A3B8',
    'xtick.color': INK,
    'ytick.color': INK,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.65,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.facecolor': 'white',
    'figure.facecolor': 'white',
})

def save_fig(fig, name):
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight', pad_inches=0.06)
    fig.savefig(FIG / f'{name}.png', dpi=300, bbox_inches='tight', pad_inches=0.06)
    plt.close(fig)
    print(f'Saved {name}.pdf & .png', flush=True)

def load_district_rings():
    j = json.loads((ORIG / 'raw' / 'district_features.json').read_text('utf-8'))
    polys = []
    for f in j['features']:
        for ring in f['geometry']['rings']:
            arr = np.asarray(ring, dtype=float)
            if len(arr) >= 4:
                # decimate slightly for fast crisp vector PDF
                step = max(1, len(arr) // 350)
                sub = arr[::step]
                if len(sub) >= 4:
                    polys.append(MplPolygon(sub, closed=True))
    return polys

def load_lsug_polys_with_heat(ldf):
    j = json.loads((ORIG / 'raw' / 'lsug_features.json').read_text('utf-8'))
    tmap = dict(zip(ldf['id'], ldf['summer_tmin_c']))
    polys = []; vals = []
    for f in j['features']:
        lid = f['attributes']['lsbg']
        val = tmap.get(lid, np.nan)
        for ring in f['geometry']['rings']:
            arr = np.asarray(ring, dtype=float)
            if len(arr) >= 4:
                step = max(1, len(arr) // 160)
                sub = arr[::step]
                if len(sub) >= 4:
                    polys.append(MplPolygon(sub, closed=True))
                    vals.append(val)
    return polys, np.array(vals)

def add_scale_north(ax, length_m=5000, scale_pos=(0.05, 0.07), north_pos=(0.94, 0.87), fontsize=7.0):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    sx = x0 + (x1 - x0) * scale_pos[0]
    sy = y0 + (y1 - y0) * scale_pos[1]
    ax.plot([sx, sx + length_m], [sy, sy], color=INK, lw=1.3, solid_capstyle='butt', zorder=10)
    ax.plot([sx, sx], [sy - (y1-y0)*0.008, sy + (y1-y0)*0.008], color=INK, lw=0.9, zorder=10)
    ax.plot([sx + length_m, sx + length_m], [sy - (y1-y0)*0.008, sy + (y1-y0)*0.008], color=INK, lw=0.9, zorder=10)
    lbl = f'{length_m/1000:g} km' if length_m >= 1000 else f'{int(length_m)} m'
    ax.text(sx + length_m / 2, sy + (y1 - y0) * 0.022, lbl, ha='center', va='bottom', fontsize=fontsize, color=INK, zorder=10)
    if north_pos is not None:
        nx = x0 + (x1 - x0) * north_pos[0]
        ny = y0 + (y1 - y0) * north_pos[1]
        ax.annotate('N', xy=(nx, ny + (y1 - y0)*0.075), xytext=(nx, ny),
                    ha='center', va='top', fontsize=fontsize, fontweight='bold', color=INK,
                    arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.85, mutation_scale=8), zorder=10)

# =====================================================================
# FIGURE 1: Climate Escalation (1981-2025) + 5-Stage Accessibility Cascade
# =====================================================================
def make_fig1():
    hq = pd.read_csv(EXT / 'hko_hq_historical_1980_2026.csv')
    hq = hq[hq['year'].between(1981, 2025)].copy()
    casc = pd.read_csv(RES / 'accessibility_cascade.csv')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.15), gridspec_kw={'width_ratios': [1.0, 1.28], 'wspace': 0.52})

    # Panel (a): Decadal acceleration at HKO HQ
    yrs = hq['year'].to_numpy()
    hn = hq['hot_nights'].to_numpy()
    vhd = hq['very_hot_days'].to_numpy()
    hn_roll = pd.Series(hn).rolling(5, center=True, min_periods=3).mean()
    vhd_roll = pd.Series(vhd).rolling(5, center=True, min_periods=3).mean()

    ax1.bar(yrs - 0.18, hn, width=0.38, color=TERRA, alpha=0.28, lw=0, label='Hot Nights (yr)')
    ax1.bar(yrs + 0.18, vhd, width=0.38, color=AMBER, alpha=0.25, lw=0, label='Very Hot Days (yr)')
    ax1.plot(yrs, hn_roll, color=TERRA, lw=1.8, label='Hot Nights (5-yr)')
    ax1.plot(yrs, vhd_roll, color=AMBER, lw=1.6, ls='--', label='Very Hot Days (5-yr)')

    # Callout boxes placed cleanly with zero legend collision
    ax1.annotate('1981-1990 mean:\n15.0 HN / 8.3 VHD', xy=(1986, 15.5), xytext=(1982.0, 35.5),
                 fontsize=6.6, color=INK,
                 bbox=dict(boxstyle='round,pad=0.24', fc='white', ec=BORDER, lw=0.6),
                 arrowprops=dict(arrowstyle='->', color=MUTED, lw=0.7, connectionstyle='arc3,rad=0.14'))
    ax1.annotate('2021-2025 mean:\n54.6 HN (3.6x)\n53.0 VHD (6.4x)', xy=(2022.5, 54.5), xytext=(1999.0, 42.5),
                 fontsize=6.6, fontweight='bold', color=TERRA,
                 bbox=dict(boxstyle='round,pad=0.24', fc='#FFF7F5', ec=TERRA, lw=0.65),
                 arrowprops=dict(arrowstyle='->', color=TERRA, lw=0.8, connectionstyle='arc3,rad=-0.12'))

    ax1.set_xlim(1980, 2026.5)
    ax1.set_ylim(0, 79)
    ax1.set_xlabel('Year (Hong Kong Observatory Headquarters)')
    ax1.set_ylabel('Days or nights per year')
    ax1.set_title('(a) Escalating Urban Heat Hazard (1981-2025)', loc='left', pad=8)
    ax1.grid(axis='y', color=GRID, lw=0.5)
    ax1.set_axisbelow(True)
    ax1.legend(loc='upper left', frameon=True, facecolor='white', edgecolor=BORDER, framealpha=0.95, fontsize=6.2, ncol=2, handlelength=1.2, columnspacing=0.7, borderpad=0.3)

    # Panel (b): Five-stage accessibility cascade
    stages = [
        ('1. Straight-line 720 m\n(27 sites, 2D proximity)', 26.76, 388.4, '#94A3B8', None),
        ('2. Flat 3D network\n(14:00, 27 sites, 0.8 m/s)', 15.15, 219.9, SLATE, '-168.5k\n(street layout)'),
        ('3. Physiological 3D\n(14:00, slope+stair+lift)', 13.66, 198.3, AMBER, '-21.6k\n(topography)'),
        ('4. Overnight 23:00\n(19 sites, physiological 3D)', 10.02, 145.4, NAVY, '-52.9k\n(night closures)'),
        ('5. Step-free 23:00\n(19 sites, physiological 3D)', 7.37, 107.0, TERRA, '-38.4k\n(mobility barriers)'),
    ]
    ys = np.arange(len(stages))[::-1]
    pcts = [s[1] for s in stages]
    cols = [s[3] for s in stages]
    ax2.barh(ys, pcts, height=0.56, color=cols, edgecolor='white', lw=0.6, zorder=3)

    # Draw subtle step connector lines and drop annotations
    for i, (lbl, pct, kpop, col, drop) in enumerate(stages):
        y = ys[i]
        ax2.text(pct + 0.55, y, f'{pct:.1f}% ({kpop:.1f}k)', va='center', ha='left',
                 fontsize=7.6, fontweight='bold' if i >= 3 else 'normal', color=INK, zorder=5)
        if drop is not None:
            prev_pct = stages[i-1][1]
            # bracket / subtle dashed vertical reference from previous bar end
            ax2.plot([prev_pct, prev_pct], [y + 0.28, y + 0.72], color='#94A3B8', lw=0.6, ls=':', zorder=2)
            # place drop label cleanly to the right of bar value if room, else above gap
            if i == 1:
                ax2.text(26.5, y + 0.02, '-168.5k (layout)', va='center', ha='left', fontsize=6.6, color=MUTED, style='italic')
            elif i == 2:
                ax2.text(26.5, y + 0.02, '-21.6k (slope/stairs)', va='center', ha='left', fontsize=6.6, color='#9A5B13', style='italic')
            elif i == 3:
                ax2.text(26.5, y + 0.02, '-52.9k (night closures)', va='center', ha='left', fontsize=6.6, color=NAVY, style='italic')
            elif i == 4:
                ax2.text(26.5, y + 0.02, '-38.4k (step-free)', va='center', ha='left', fontsize=6.6, color=TERRA, style='italic')

    ax2.set_yticks(ys)
    ax2.set_yticklabels([s[0] for s in stages], fontsize=7.3)
    ax2.set_xlim(0, 38.5)
    ax2.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax2.set_xlabel('Older residents covered within 15 min (% of 1,451,444)')
    ax2.set_title('(b) Five-Stage Accessibility Cascade (15 min Threshold)', loc='left', pad=8)
    ax2.grid(axis='x', color=GRID, lw=0.5)
    ax2.set_axisbelow(True)

    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.17, top=0.88)
    save_fig(fig, 'fig1_cascade_climate')

# =====================================================================
# FIGURE 2: Nocturnal Heat Map + Kowloon Inset + 18-District Polarisation
# =====================================================================
def make_fig2(dist_polys, ldf, F, dist_df):
    lsug_polys, lsug_vals = load_lsug_polys_with_heat(ldf)
    fig = plt.figure(figsize=(7.7, 4.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.33)
    axm = fig.add_subplot(gs[0])
    axd = fig.add_subplot(gs[1])

    # Panel (a): Territory map of LOOCV summer Tmin + 27 shelters
    axm.add_collection(PatchCollection(dist_polys, facecolor='#EDF1F7', edgecolor='#CBD5E1', lw=0.35, zorder=0))
    cmap = LinearSegmentedColormap.from_list('heat_tmin', ['#EBF3FA', '#FDE6B8', '#F4A261', '#D95F3B', '#8E1B1B'])
    norm = Normalize(vmin=25.6, vmax=27.35)
    valid_m = ~np.isnan(lsug_vals)
    pc = PatchCollection([p for p, ok in zip(lsug_polys, valid_m) if ok], cmap=cmap, norm=norm, edgecolor='none', zorder=1)
    pc.set_array(lsug_vals[valid_m])
    axm.add_collection(pc)

    night_f = [f for f in F if f['category'] == 'overnight']
    day_f = [f for f in F if f['category'] == 'day_only']
    axm.scatter([f['x'] for f in night_f], [f['y'] for f in night_f], s=20, c=NAVY, marker='o', ec='white', lw=0.5, zorder=4, label='19 overnight shelters')
    axm.scatter([f['x'] for f in day_f], [f['y'] for f in day_f], s=24, c=AMBER, marker='s', ec='white', lw=0.5, zorder=5, label='8 daytime-only sites')

    # Draw inset box around Kowloon + North HK Island
    ix0, ix1, iy0, iy1 = 830000, 845000, 813500, 825000
    axm.add_patch(Rectangle((ix0, iy0), ix1-ix0, iy1-iy0, fill=False, ec=INK, lw=0.8, ls='--', zorder=6))
    axm.text(ix0 - 600, iy0 + 400, 'Inset', fontsize=6.2, color=INK, fontweight='bold', ha='right', va='bottom')

    axm.set_xlim(801500, 861500); axm.set_ylim(798500, 847500)
    axm.set_aspect('equal'); axm.set_xticks([]); axm.set_yticks([])
    for sp in axm.spines.values(): sp.set_visible(False)
    add_scale_north(axm, 5000, scale_pos=(0.04, 0.16), north_pos=(0.93, 0.89), fontsize=6.4)
    axm.legend(loc='upper left', frameon=True, facecolor='white', edgecolor=BORDER, framealpha=0.95, fontsize=6.7, borderpad=0.35, handletextpad=0.3)
    axm.set_title('(a) Nocturnal Heat Hazard & 27 Shelters', loc='left', pad=10)

    # Colorbar neatly in lower-left ocean space
    cax = axm.inset_axes([0.04, 0.055, 0.46, 0.032])
    cb = fig.colorbar(pc, cax=cax, orientation='horizontal', extend='both')
    cb.set_ticks([25.6, 26.2, 26.8, 27.3])
    cb.ax.tick_params(labelsize=6.1, length=2, pad=1.5)
    cb.set_label(r'Summer mean $T_{\min}$ ($^\circ$C, LOOCV $R^2=0.89$)', fontsize=6.3, labelpad=2)

    # Framed inset zoom neatly in lower-right ocean space (non-overlapping with Kowloon!)
    axin = axm.inset_axes([0.59, 0.01, 0.40, 0.285])
    axin.set_facecolor('white')
    axin.add_collection(PatchCollection(dist_polys, facecolor='#EDF1F7', edgecolor='#CBD5E1', lw=0.3, zorder=0))
    pc_in = PatchCollection([p for p, ok in zip(lsug_polys, valid_m) if ok], cmap=cmap, norm=norm, edgecolor='none', zorder=1)
    pc_in.set_array(lsug_vals[valid_m])
    axin.add_collection(pc_in)
    axin.scatter([f['x'] for f in night_f], [f['y'] for f in night_f], s=17, c=NAVY, marker='o', ec='white', lw=0.45, zorder=4)
    axin.scatter([f['x'] for f in day_f], [f['y'] for f in day_f], s=21, c=AMBER, marker='s', ec='white', lw=0.45, zorder=5)
    axin.set_xlim(ix0, ix1); axin.set_ylim(iy0, iy1)
    axin.set_aspect('equal'); axin.set_xticks([]); axin.set_yticks([])
    for sp in axin.spines.values():
        sp.set_visible(True); sp.set_edgecolor(INK); sp.set_linewidth(0.75)
    axin.text(0.04, 0.95, 'Kowloon & N. HK', transform=axin.transAxes, fontsize=5.5, fontweight='bold',
              va='top', bbox=dict(fc='white', ec='none', alpha=0.88, pad=1.0))

    # Panel (b): 18-District Dumbbell Chart (Day 14:00 Phys vs Night 23:00 Phys + Uncovered count)
    dd = dist_df.sort_values(['night23_phys_pct', 'day14_phys_pct'], ascending=[True, True]).reset_index(drop=True)
    y = np.arange(len(dd))
    for i, r in dd.iterrows():
        gap = r['day14_phys_pct'] - r['night23_phys_pct']
        seg_col = AMBER if gap > 1.0 else '#CBD5E1'
        axd.plot([r['night23_phys_pct'], r['day14_phys_pct']], [i, i], color=seg_col, lw=1.7 if gap > 1.0 else 0.8, zorder=2)
    axd.scatter(dd['day14_phys_pct'], y, s=24, c=SLATE, marker='s', ec='white', lw=0.4, zorder=4, label='14:00 physiological')
    night_cols = [TERRA if v < 6.0 else NAVY for v in dd['night23_phys_pct']]
    axd.scatter(dd['night23_phys_pct'], y, s=28, c=night_cols, marker='o', ec='white', lw=0.45, zorder=5, label='23:00 physiological')
    axd.axvline(10.02, color=MUTED, lw=0.75, ls='--', zorder=1)
    axd.text(10.9, 6.2, 'HK night\n10.0%', fontsize=6.3, color=MUTED, va='center')

    for i, r in dd.iterrows():
        unc_k = r['uncovered_phys23'] / 1000.0
        txt_col = TERRA if unc_k >= 100 else MUTED
        fw = 'bold' if unc_k >= 100 or r['district'] == 'Islands' else 'normal'
        extra = ' (0%)' if r['district'] == 'Islands' else ''
        axd.text(42.2, i, f'{unc_k:.0f}k{extra}', va='center', ha='left', fontsize=6.6, color=txt_col, fontweight=fw)
    axd.text(42.2, len(dd) - 0.1, 'Uncov.', va='bottom', ha='left', fontsize=6.6, fontweight='bold', color=INK)

    short_d = [d.replace('Central and Western', 'Central & West.') for d in dd['district']]
    axd.set_yticks(y)
    axd.set_yticklabels(short_d, fontsize=6.9)
    axd.set_xlim(-1.5, 52.5)
    axd.set_xticks([0, 10, 20, 30, 40])
    axd.set_ylim(-0.7, len(dd) + 0.55)
    axd.set_xlabel('Older residents covered within 15 min (%)')
    axd.set_title('(b) 18-District Day-Night Access & Burden', loc='left', pad=10)
    axd.grid(axis='x', color=GRID, lw=0.45)
    axd.set_axisbelow(True)
    # Custom legend with red dot noted
    handles = [
        Line2D([0],[0], marker='s', color='w', markerfacecolor=SLATE, markersize=5.2, label='14:00 (27 sites)'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=NAVY, markersize=5.5, label='23:00 (>=6%)'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=TERRA, markersize=5.5, label='23:00 (<6% desert)'),
    ]
    axd.legend(handles=handles, loc='lower right', bbox_to_anchor=(0.79, 0.02), frameon=True, facecolor='white', edgecolor=BORDER, fontsize=6.2, handletextpad=0.25, borderpad=0.28)

    save_fig(fig, 'fig2_territory_districts')

# =====================================================================
# FIGURE 3: Public-Rental Housing Paradox + Multivariable Forest Plot
# =====================================================================
def make_fig3():
    strat = pd.read_csv(RES / 'income_housing_stratification.csv')
    reg = pd.read_csv(RES / 'ecological_regression_results.csv')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.45), gridspec_kw={'width_ratios': [1.0, 1.10], 'wspace': 0.64})

    # Panel (a): Income Quartile x Housing Regime (Physiological 23:00 & 14:00)
    qs = ['Q1 (Lowest)', 'Q2', 'Q3', 'Q4 (Highest)']
    q_labels = ['Q1\n(Lowest)', 'Q2', 'Q3', 'Q4\n(Highest)']
    x = np.arange(len(qs))
    w = 0.35

    def get_val(q, regime, col):
        sub = strat[(strat['income_quartile'] == q) & (strat['housing_regime'] == regime)]
        return float(sub[col].iloc[0]) if len(sub) else np.nan

    priv_n = [get_val(q, 'Private/Mixed (<50%)', 'night23_phys_pct') for q in qs]
    prh_n = [get_val(q, 'PRH-dominant (>=50%)', 'night23_phys_pct') for q in qs]
    priv_d = [get_val(q, 'Private/Mixed (<50%)', 'day14_phys_pct') for q in qs]
    prh_d = [get_val(q, 'PRH-dominant (>=50%)', 'day14_phys_pct') for q in qs]

    ax1.bar(x - w/2, priv_d, width=w, color=SLATE, alpha=0.25, edgecolor=SLATE, lw=0.7, label='Private/Mixed: 14:00')
    ax1.bar(x - w/2, priv_n, width=w, color=NAVY, alpha=0.92, label='Private/Mixed: 23:00')

    prh_x = [xi + w/2 for xi, v in zip(x, prh_n) if not np.isnan(v)]
    prh_dv = [v for v in prh_d if not np.isnan(v)]
    prh_nv = [v for v in prh_n if not np.isnan(v)]
    ax1.bar(prh_x, prh_dv, width=w, color=TERRA, alpha=0.22, edgecolor=TERRA, lw=0.7, label='PRH-dominant: 14:00')
    ax1.bar(prh_x, prh_nv, width=w, color=TERRA, alpha=0.92, label='PRH-dominant: 23:00')

    ax1.text(0 - w/2, priv_d[0] + 0.7, f'{priv_d[0]:.1f}%', ha='center', va='bottom', fontsize=6.4, color=SLATE, fontweight='bold')
    ax1.text(0 - w/2, priv_n[0] / 2, f'{priv_n[0]:.1f}%', ha='center', va='center', fontsize=6.3, color='white', fontweight='bold')
    ax1.text(0 + w/2, prh_d[0] + 0.7, f'{prh_d[0]:.1f}%', ha='center', va='bottom', fontsize=6.4, color=TERRA, fontweight='bold')
    ax1.text(0 + w/2, prh_n[0] / 2, f'{prh_n[0]:.1f}%', ha='center', va='center', fontsize=6.3, color='white', fontweight='bold')

    ax1.text(1 - w/2, priv_n[1] / 2, f'{priv_n[1]:.1f}%', ha='center', va='center', fontsize=6.2, color='white', fontweight='bold')
    ax1.text(1 + w/2, prh_n[1] / 2, f'{prh_n[1]:.1f}%', ha='center', va='center', fontsize=6.2, color='white', fontweight='bold')
    ax1.text(2 - w/2, priv_d[2] + 0.6, f'{priv_n[2]:.1f}%', ha='center', va='bottom', fontsize=6.2, color=NAVY)
    ax1.text(3 - w/2, priv_d[3] + 0.6, f'{priv_n[3]:.1f}%', ha='center', va='bottom', fontsize=6.2, color=NAVY)
    ax1.text(3 + w/2, 0.8, 'n/a', ha='center', va='bottom', fontsize=6.0, color=MUTED, style='italic')

    ax1.annotate('3.0x day / 2.2x night\ngap inside Q1\n(346.8k PRH elders)',
                 xy=(0 + w/2, 13.5), xytext=(0.95, 22.0),
                 fontsize=6.4, fontweight='bold', color=TERRA,
                 bbox=dict(boxstyle='round,pad=0.25', fc='#FFF7F5', ec=TERRA, lw=0.65),
                 arrowprops=dict(arrowstyle='->', color=TERRA, lw=0.8, connectionstyle='arc3,rad=0.18'))

    ax1.set_xticks(x)
    ax1.set_xticklabels(q_labels, fontsize=7.2)
    ax1.set_xlim(-0.55, 3.55)
    ax1.set_ylim(0, 41)
    ax1.set_ylabel('Older population covered (%, phys. 3D)')
    ax1.set_xlabel('LSUG median household income quartile')
    ax1.set_title('(a) Public-Rental Housing Paradox', loc='left', pad=10)
    ax1.grid(axis='y', color=GRID, lw=0.5)
    ax1.set_axisbelow(True)
    ax1.legend(loc='upper right', frameon=True, facecolor='white', edgecolor=BORDER, framealpha=0.95, fontsize=6.0, borderpad=0.28, handlelength=1.1, labelspacing=0.25)

    # Panel (b): Forest plot of Unadjusted vs Adjusted Logistic Regression
    var_order = [
        ('log_dens', 'Older pop. density (log)'),
        ('solo_share', 'Single-person HH share'),
        ('summer_tmin_c', 'Summer nocturnal Tmin'),
        ('has_r0', 'Non-exclusive rooms (>0)'),
        ('older_share', 'Older population share'),
        ('elev_z', 'Terrain elevation (Z)'),
        ('log_inc', 'Median income (log)'),
        ('pub_share', 'Public rental HH share'),
    ]
    un = reg[reg['model'] == 'Unadjusted_Phys23'].set_index('variable')
    ad = reg[reg['model'] == 'Adjusted_Phys23'].set_index('variable')

    ys = np.arange(len(var_order))[::-1]
    ax2.axvline(1.0, color=INK, lw=0.8, ls='--', zorder=1)

    for idx, (vkey, vlbl) in enumerate(var_order):
        y = ys[idx]
        ru = un.loc[vkey]
        ax2.errorbar(ru['OR'], y + 0.16, xerr=[[ru['OR'] - ru['CI_low']], [ru['CI_high'] - ru['OR']]],
                     fmt='o', ms=4.0, mfc='white', mec='#64748B', ecolor='#94A3B8', elinewidth=0.9, capsize=2.0, zorder=3)
        ra = ad.loc[vkey]
        sig = ra['p_value'] < 0.05
        col = NAVY if (sig and ra['OR'] > 1) else (TERRA if (sig and ra['OR'] < 1) else SLATE)
        ax2.errorbar(ra['OR'], y - 0.16, xerr=[[ra['OR'] - ra['CI_low']], [ra['CI_high'] - ra['OR']]],
                     fmt='s', ms=4.4, mfc=col, mec=col, ecolor=col, elinewidth=1.25, capsize=2.2, zorder=4)
        pstar = '***' if ra['p_value'] < 0.001 else ('**' if ra['p_value'] < 0.01 else ('*' if ra['p_value'] < 0.05 else ''))
        ax2.text(4.35, y - 0.06, f"{ra['OR']:.2f}{pstar}", va='center', ha='left', fontsize=6.8,
                 fontweight='bold' if sig else 'normal', color=col if sig else MUTED)

    ax2.text(4.35, len(var_order) - 0.35, 'aOR', va='bottom', ha='left', fontsize=6.8, fontweight='bold', color=INK)
    ax2.set_xscale('log')
    ax2.set_xlim(0.13, 6.9)
    ax2.set_ylim(-0.7, len(var_order) + 0.15)
    ax2.set_xticks([0.2, 0.5, 1.0, 2.0, 4.0])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xticklabels(['0.2', '0.5', '1.0', '2.0', '4.0'])
    ax2.set_yticks(ys)
    ax2.set_yticklabels([x[1] for x in var_order], fontsize=6.9)
    ax2.set_xlabel('Odds ratio per 1 SD (log scale, 95% clustered CI)')
    ax2.set_title('(b) Ecological Predictors (n = 1,744 LSUGs)', loc='left', pad=10)
    ax2.grid(axis='x', color=GRID, lw=0.45)
    ax2.set_axisbelow(True)

    handles = [
        Line2D([0],[0], marker='o', color='#94A3B8', markerfacecolor='white', markeredgecolor='#64748B', markersize=4.3, lw=0.9, label='Unadjusted'),
        Line2D([0],[0], marker='s', color=NAVY, markerfacecolor=NAVY, markersize=4.5, lw=1.2, label='Adjusted (p < 0.05)'),
        Line2D([0],[0], marker='s', color=SLATE, markerfacecolor=SLATE, markersize=4.5, lw=1.2, label='Adjusted (n.s.)'),
    ]
    ax2.legend(handles=handles, loc='upper left', frameon=True, facecolor='white', edgecolor=BORDER, framealpha=0.95, fontsize=6.1, borderpad=0.28, labelspacing=0.25)

    save_fig(fig, 'fig3_equity_forest')

# =====================================================================
# FIGURE 4: Efficiency-Equity Pareto Frontier + Consensus Deployment Map
# =====================================================================
def make_fig4(dist_polys, F):
    all_p = pd.read_csv(RES / 'pareto_all_pairs.csv')
    par = pd.read_csv(RES / 'pareto_frontier_activation.csv')
    marg = pd.read_csv(RES / 'marginal_expansion_curve.csv')

    fig = plt.figure(figsize=(7.5, 3.65))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.05], wspace=0.20)
    axp = fig.add_subplot(gs[0])
    axm = fig.add_subplot(gs[1])

    act = all_p[all_p['strategy'] == 'activation']
    ext = all_p[all_p['strategy'] == 'extension']

    # Panel (a): Pareto scatter
    axp.scatter(act['added_older_phys']/1000, act['added_q1prh_phys']/1000, s=7, c='#CBD5E1', alpha=0.55, lw=0, zorder=1, label='3,081 activation pairs')
    axp.scatter(ext['added_older_phys']/1000, ext['added_q1prh_phys']/1000, s=16, c=SLATE, alpha=0.80, marker='s', ec='white', lw=0.3, zorder=3, label='28 daytime extensions')

    # Pareto frontier line & points
    px = par['added_older_phys'].to_numpy() / 1000.0
    py = par['added_q1prh_phys'].to_numpy() / 1000.0
    axp.plot(px, py, color=TERRA, lw=1.5, ls='-', zorder=4, label='Activation Pareto frontier')
    axp.scatter(px, py, s=44, c=TERRA, marker='D', ec='white', lw=0.7, zorder=5)

    # Highlight Knee-Point (Chuk Yuen + Lai Kok, also #1 Step-Free!)
    knee = par[par['id_a'] == 'H010'].iloc[0]
    axp.scatter([knee['added_older_phys']/1000], [knee['added_q1prh_phys']/1000], s=70, c=TEAL, marker='*', ec=INK, lw=0.5, zorder=6)

    # Highlight Best Extension (WTS + Tung Tau)
    best_ext = ext.sort_values('added_older_phys', ascending=False).iloc[0]
    axp.scatter([best_ext['added_older_phys']/1000], [best_ext['added_q1prh_phys']/1000], s=42, c=NAVY, marker='s', ec='white', lw=0.7, zorder=5)

    # Clean non-overlapping callouts
    axp.annotate('Aldrich Bay + Lai Kok\n(Max efficiency: +35.6k)',
                 xy=(35.61, 13.07), xytext=(22.0, 6.4),
                 fontsize=6.4, color=TERRA, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.22', fc='white', ec=TERRA, lw=0.55),
                 arrowprops=dict(arrowstyle='->', color=TERRA, lw=0.75, connectionstyle='arc3,rad=0.12'))

    axp.annotate('Chuk Yuen + Lai Kok\n(Knee & #1 Step-Free:\n+35.1k / +20.3k Q1-PRH)',
                 xy=(35.09, 20.26), xytext=(14.5, 14.3),
                 fontsize=6.3, color=TEAL, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.22', fc='#F2FBF9', ec=TEAL, lw=0.65),
                 arrowprops=dict(arrowstyle='->', color=TEAL, lw=0.8, connectionstyle='arc3,rad=-0.10'))

    axp.annotate('Cheung Ching + Lai Kok\n(Max Q1-PRH: +23.6k)',
                 xy=(31.05, 23.62), xytext=(6.2, 25.0),
                 fontsize=6.0, color='#6D28D9', fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.20', fc='#FAF5FF', ec='#7C3AED', lw=0.6),
                 arrowprops=dict(arrowstyle='->', color='#7C3AED', lw=0.75, connectionstyle='arc3,rad=-0.06'))

    axp.annotate('On Ting/Yau Oi + Lai Kok\n(#1 Heat-Q1: +32.5k / +23.5k)',
                 xy=(32.60, 23.85), xytext=(22.8, 27.6),
                 fontsize=6.0, color=INK, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.20', fc='white', ec=BORDER, lw=0.6),
                 arrowprops=dict(arrowstyle='->', color=INK, lw=0.75, connectionstyle='arc3,rad=-0.12'))

    axp.annotate('Best extension\n(WTS + Tung Tau: +19.8k)',
                 xy=(19.81, 1.94), xytext=(3.6, 3.9),
                 fontsize=6.3, color=NAVY,
                 bbox=dict(boxstyle='round,pad=0.22', fc='white', ec=NAVY, lw=0.55),
                 arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.7, connectionstyle='arc3,rad=0.15'))

    axp.set_xlim(2, 39.8)
    axp.set_ylim(-0.8, 31.6)
    axp.set_xlabel('Newly covered older residents, 23:00 phys. (thousands)')
    axp.set_ylabel('Newly covered Q1 PRH older residents (thousands)')
    axp.set_title('(a) Efficiency vs. Housing-Equity Pareto Frontier', loc='left', pad=8)
    axp.grid(True, color=GRID, lw=0.45)
    axp.set_axisbelow(True)
    axp.legend(loc='upper left', bbox_to_anchor=(0.01, 0.72), frameon=True, facecolor='white', edgecolor=BORDER, framealpha=0.95, fontsize=6.0, borderpad=0.26, labelspacing=0.22)

    # Panel (b): Spatial deployment of consensus anchor + 4 second-site policy levers + Marginal Returns Inset
    axm.add_collection(PatchCollection(dist_polys, facecolor='#F1F5F9', edgecolor='#CBD5E1', lw=0.4, zorder=0))
    fmap = {f['id']: f for f in F}
    night_f = [f for f in F if f['category'] == 'overnight']
    axm.scatter([f['x'] for f in night_f], [f['y'] for f in night_f], s=14, c='#94A3B8', marker='o', ec='white', lw=0.35, zorder=2, label='19 existing overnight')

    lk = fmap['H072']
    axm.scatter([lk['x']], [lk['y']], s=88, c=TERRA, marker='*', ec=INK, lw=0.55, zorder=6, label='Consensus #1: Lai Kok')

    partners = [
        ('H034', 'Aldrich Bay\n(Efficiency)', AMBER, (1400, -4500)),
        ('H010', 'Chuk Yuen\n(Knee / Step-free)', TEAL, (3200, 5200)),
        ('H100', 'On Ting/Yau Oi\n(Heat-Q1 / Tuen Mun)', PLUM, (2600, -5200)),
        ('H049', 'Cheung Ching\n(Max Q1-PRH)', '#7C3AED', (-8400, -4200)),
    ]
    for pid, plbl, col, (dx, dy) in partners:
        fp = fmap[pid]
        axm.scatter([fp['x']], [fp['y']], s=42, c=col, marker='D', ec='white', lw=0.65, zorder=5)
        axm.annotate(plbl, xy=(fp['x'], fp['y']), xytext=(fp['x'] + dx, fp['y'] + dy),
                     fontsize=6.1, fontweight='bold', color=INK, ha='center',
                     bbox=dict(boxstyle='round,pad=0.18', fc='white', ec=col, lw=0.6, alpha=0.95),
                     arrowprops=dict(arrowstyle='-', color=col, lw=0.8), zorder=7)
    axm.annotate('Lai Kok\n(Consensus #1)', xy=(lk['x'], lk['y']), xytext=(lk['x'] - 5400, lk['y'] + 4500),
                 fontsize=6.4, fontweight='bold', color=TERRA, ha='center',
                 bbox=dict(boxstyle='round,pad=0.2', fc='#FFF7F5', ec=TERRA, lw=0.7),
                 arrowprops=dict(arrowstyle='->', color=TERRA, lw=0.85), zorder=8)

    axm.set_xlim(811500, 847500); axm.set_ylim(811500, 842500)
    axm.set_aspect('equal'); axm.set_xticks([]); axm.set_yticks([])
    for sp in axm.spines.values(): sp.set_visible(False)
    add_scale_north(axm, 5000, scale_pos=(0.04, 0.05), north_pos=(0.94, 0.87), fontsize=6.4)
    axm.set_title('(b) Consensus Anchor & Policy-Lever Partners', loc='left', pad=8)

    # Embedded mini-inset shifted cleanly into upper-left corner
    axin = axm.inset_axes([0.05, 0.67, 0.41, 0.30])
    axin.set_facecolor('white')
    m_act = marg[(marg['strategy'] == 'activation') & (marg['k_added'] <= 8)]
    m_ext = marg[(marg['strategy'] == 'extension') & (marg['k_added'] <= 8)]
    axin.plot([0] + m_act['k_added'].tolist(), [10.02] + m_act['cum_pct_phys'].tolist(), color=TERRA, lw=1.4, marker='o', ms=2.6, label='Activate')
    axin.plot([0] + m_ext['k_added'].tolist(), [10.02] + m_ext['cum_pct_phys'].tolist(), color=SLATE, lw=1.2, ls='--', marker='s', ms=2.4, label='Extend')
    axin.set_xlim(0, 8.3); axin.set_ylim(9.5, 19.0)
    axin.set_xticks([0, 2, 4, 6, 8]); axin.set_yticks([10, 14, 18])
    axin.tick_params(labelsize=5.8, length=2, pad=1.5)
    axin.set_xlabel('Sites added (k)', fontsize=6.0, labelpad=1)
    axin.set_ylabel('23:00 cov. (%)', fontsize=6.0, labelpad=1)
    axin.legend(loc='upper left', frameon=False, fontsize=5.6, handlelength=1.2, borderpad=0.1)
    axin.grid(axis='y', color=GRID, lw=0.4)
    for sp in axin.spines.values():
        sp.set_edgecolor('#94A3B8'); sp.set_linewidth(0.55)

    save_fig(fig, 'fig4_pareto_deployment')

# =====================================================================
# FIGURE 5: Micro-Scale 3D Mechanisms (Lam Tin East, Tung Chung, Lai Kok)
# =====================================================================
def make_fig5(dist_polys, E, F, o_df, S):
    coords = E['coords']
    u, v = E['u'], E['v']
    ft = E['feature_type']
    en = E['enabled']
    loc = E['location']
    valid_e = (en == 1) & (loc != 3) & (u < len(coords)) & (v < len(coords))
    ux, uy = coords[u[valid_e], 0], coords[u[valid_e], 1]
    vx, vy = coords[v[valid_e], 0], coords[v[valid_e], 1]
    ft_v = ft[valid_e]
    is_st_v = np.isin(ft_v, [12, 20])

    # Load distance matrices for exact origin status
    D14 = np.load(ORIG / 'results' / 'distance_14_ordinary.npz')['origin']
    V = np.load(ORIG / 'results' / 'euclidean_distances.npz')['distance']
    tp = np.load(RES / 'time_phys_matrices.npz')
    T14_phys = tp['T14_phys']
    T23_phys = tp['T23_phys']

    fmap = {f['id']: (i, f) for i, f in enumerate(F)}
    night_ix = [i for i, f in enumerate(F) if f['category'] == 'overnight']
    base23_phys = np.min(T23_phys[night_ix], axis=0) <= 900.0
    OX = o_df['x'].to_numpy(); OY = o_df['y'].to_numpy(); OW = o_df['older'].to_numpy()

    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.95), gridspec_kw={'wspace': 0.08})

    panels = [
        ('H067', 'gap', '(a) Lam Tin East (H067)\nHillside Stair & Slope Barrier', 1100),
        ('H023', 'detour', '(b) Tung Chung (H023)\nNew-Town Detour Trap (0%)', 1100),
        ('H072', 'anchor', '(c) Lai Kok (H072)\nConsensus #1 Equity Anchor', 1050),
    ]

    for ax, (cid, mode, title, half_w) in zip(axes, panels):
        fi, fac = fmap[cid]
        fx, fy = fac['x'], fac['y']
        x0, x1, y0, y1 = fx - half_w, fx + half_w, fy - half_w, fy + half_w

        ax.add_collection(PatchCollection(dist_polys, facecolor='#F6F8FB', edgecolor='#CBD5E1', lw=0.4, zorder=0))

        # Clip network edges to local window
        in_win = (np.maximum(ux, vx) >= x0) & (np.minimum(ux, vx) <= x1) & (np.maximum(uy, vy) >= y0) & (np.minimum(uy, vy) <= y1)
        idx_w = np.flatnonzero(in_win)
        ord_segs = np.stack([np.column_stack([ux[idx_w[~is_st_v[idx_w]]], uy[idx_w[~is_st_v[idx_w]]]]),
                             np.column_stack([vx[idx_w[~is_st_v[idx_w]]], vy[idx_w[~is_st_v[idx_w]]]])], axis=1)
        st_segs = np.stack([np.column_stack([ux[idx_w[is_st_v[idx_w]]], uy[idx_w[is_st_v[idx_w]]]]),
                            np.column_stack([vx[idx_w[is_st_v[idx_w]]], vy[idx_w[is_st_v[idx_w]]]])], axis=1)

        ax.add_collection(LineCollection(ord_segs, colors='#D5DCE6', linewidths=0.45, zorder=1))
        if len(st_segs):
            ax.add_collection(LineCollection(st_segs, colors=AMBER, linewidths=0.85, alpha=0.85, zorder=2))

        vis_o = (OX >= x0) & (OX <= x1) & (OY >= y0) & (OY <= y1)
        sz = np.clip(np.sqrt(OW) * 1.15, 7, 52)

        if mode in ('gap', 'detour'):
            ax.add_patch(Circle((fx, fy), 720, fc='none', ec=TERRA, lw=1.0, ls='--', zorder=3))
            m_ok = (T14_phys[fi] <= 900.0) & vis_o
            m_excl = (V[fi] <= 720.0) & (T14_phys[fi] > 900.0) & vis_o
            m_out = (~m_ok) & (~m_excl) & vis_o
            ax.scatter(OX[m_out], OY[m_out], s=8, c='#CBD5E1', ec='white', lw=0.2, zorder=2)
            ax.scatter(OX[m_ok], OY[m_ok], s=sz[m_ok], c=SLATE, ec='white', lw=0.4, zorder=4)
            ax.scatter(OX[m_excl], OY[m_excl], s=sz[m_excl], c=TERRA, ec='white', lw=0.45, zorder=5)
            n_excl = OW[(V[fi] <= 720.0) & (T14_phys[fi] > 900.0)].sum()
            n_ok = OW[T14_phys[fi] <= 900.0].sum()
            if mode == 'gap':
                badge = f'Excluded in 720m circle:\n{n_excl:,.0f} elders (stairs/slope)'
            else:
                badge = f'7,363 in 720m circle\n0 covered (6.1x detour)'
        else:
            m_new = (T23_phys[fi] <= 900.0) & (~base23_phys) & vis_o
            m_base = base23_phys & vis_o
            m_out = (~m_new) & (~m_base) & vis_o
            ax.scatter(OX[m_out], OY[m_out], s=8, c='#CBD5E1', ec='white', lw=0.2, zorder=2)
            ax.scatter(OX[m_base], OY[m_base], s=sz[m_base], c=SLATE, ec='white', lw=0.4, zorder=4)
            ax.scatter(OX[m_new], OY[m_new], s=sz[m_new], c=TEAL, ec='white', lw=0.45, zorder=5)
            n_new = OW[(T23_phys[fi] <= 900.0) & (~base23_phys)].sum()
            badge = f'+{n_new:,.0f} newly covered\n(+13,074 Q1 PRH elders)'

        ax.scatter([fx], [fy], s=68, c=NAVY, marker='s', ec='white', lw=0.9, zorder=7)
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_edgecolor(BORDER); sp.set_linewidth(0.6)
        add_scale_north(ax, 500, scale_pos=(0.05, 0.05), north_pos=(0.92, 0.84) if mode == 'anchor' else None, fontsize=6.0)
        ax.text(0.03, 0.96, badge, transform=ax.transAxes, va='top', ha='left', fontsize=6.3, fontweight='bold', color=INK,
                bbox=dict(boxstyle='round,pad=0.22', fc='white', ec=BORDER, lw=0.55, alpha=0.94), zorder=8)
        ax.set_title(title, loc='left', fontsize=8.1, pad=6)

    # Shared compact bottom legend across all 3 panels
    handles = [
        Line2D([0],[0], marker='s', color='w', markerfacecolor=NAVY, markersize=5.8, label='Target venue'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=SLATE, markersize=5.2, label='Covered (15 min phys.)'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=TERRA, markersize=5.2, label='In 720 m circle, >15 min'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=TEAL, markersize=5.2, label='Newly covered by Lai Kok'),
        Line2D([0],[0], color=AMBER, lw=1.3, label='Staircase links'),
        Line2D([0],[0], color=TERRA, lw=1.0, ls='--', label='720 m circle'),
    ]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, -0.05), ncol=6,
               frameon=False, fontsize=6.7, handletextpad=0.35, columnspacing=1.0)
    save_fig(fig, 'fig5_micro_mechanisms')

def main():
    print("Loading data for figure generation...", flush=True)
    dist_polys = load_district_rings()
    ldf = pd.read_csv(RES / 'lsug_analytical_table.csv')
    dist_df = pd.read_csv(RES / 'district_summary_v2.csv')
    o_df = pd.read_csv(RES / 'origins_enriched_v2.csv')
    F = json.loads((ORIG / 'data' / 'facility_registry.json').read_text('utf-8'))
    S = json.loads((ORIG / 'data' / 'network_snaps.json').read_text('utf-8'))
    E = np.load(ORIG / 'data' / 'network_edges.npz')

    make_fig1()
    make_fig2(dist_polys, ldf, F, dist_df)
    make_fig3()
    make_fig4(dist_polys, F)
    make_fig5(dist_polys, E, F, o_df, S)
    print("ALL 5 FIGURES GENERATED!", flush=True)

if __name__ == '__main__':
    main()
