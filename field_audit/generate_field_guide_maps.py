"""Generate zero-friction, street-level field execution maps & 3D elevation profiles
for the 4-stop Hong Kong Temporary Heat-Shelter Field Verification Audit.
Overlays exact LandsD 3D pedestrian shortest paths (14:00 & 23:00 physiological),
staircases, lifts/escalators, and 23:00-closed passages directly onto official
HK Lands Department (mapapi.geodata.gov.hk) zoom-17 basemap + Chinese/English labels.
"""
from pathlib import Path
import json, math, io, urllib.request, collections
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Polygon as MplPolygon, FancyBboxPatch
from matplotlib.lines import Line2D
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ORIG = Path(r'C:\Users\user\Documents\Codex\2026-10-27\new-chat\outputs\HK_heat_shelters\reproduce')
V2 = Path(r'C:\Users\user\Documents\Codex\2026-10-27\new-chat\outputs\HK_heat_shelters_v2')
FA = V2 / 'field_audit'
MAPS = FA / 'maps'
CACHE = FA / 'tile_cache'
for d in (FA, MAPS, CACHE):
    d.mkdir(parents=True, exist_ok=True)

# Clean bilingual typography (Microsoft YaHei renders CJK + crisp Latin cleanly on Windows)
plt.rcParams.update({
    'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'font.size': 8.2,
    'axes.titlesize': 9.2,
    'axes.titleweight': 'bold',
    'axes.labelsize': 8.0,
    'xtick.labelsize': 7.4,
    'ytick.labelsize': 7.4,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.facecolor': 'white',
    'figure.facecolor': 'white',
})

NAVY = '#1B365D'
SLATE = '#2B6CB0'
TERRA = '#C84B31'
AMBER = '#D97706'
TEAL = '#0F766E'
PURPLE = '#7C3AED'
INK = '#1E293B'
MUTED = '#64748B'
BORDER = '#CBD5E1'

# Exact WGS84 <-> HK1980 Grid conversion (verified against HK LandsD official parameters)
def hk1980_from_wgs84(lat_deg, lon_deg):
    phi = math.radians(lat_deg + 5.5 / 3600.0)
    lam = math.radians(lon_deg - 8.8 / 3600.0)
    a = 6378388.0; f = 1.0 / 297.0; e2 = 2*f - f*f
    phi0 = math.radians(22.0 + 18.0/60.0 + 43.68/3600.0)
    lam0 = math.radians(114.0 + 10.0/60.0 + 42.80/3600.0)
    N0 = 819069.80; E0 = 836694.05
    A0 = 1 - e2/4 - 3*e2**2/64 - 5*e2**3/256
    A2 = 3/8 * (e2 + e2**2/4 + 15*e2**3/128)
    A4 = 15/256 * (e2**2 + 3*e2**3/4)
    def merid(p): return a * (A0*p - A2*math.sin(2*p) + A4*math.sin(4*p))
    M = merid(phi); M0 = merid(phi0)
    sp = math.sin(phi); cp = math.cos(phi); tp = math.tan(phi)
    nu = a / math.sqrt(1 - e2*sp*sp)
    rho = a*(1-e2) / ((1 - e2*sp*sp)**1.5)
    psi = nu / rho; dl = lam - lam0
    N = N0 + ((M - M0) + nu*sp*cp*dl**2/2.0 + nu*sp*cp**3*(4*psi**2 + psi - tp**2)*dl**4/24.0)
    E = E0 + (nu*cp*dl + nu*cp**3*(psi - tp**2)*dl**3/6.0)
    return E, N

def wgs84_from_hk1980(E, N):
    """Iterative exact inverse of hk1980_from_wgs84 (sub-millimetre accuracy)."""
    lat = 22.3 + (N - 819069.8) / 111000.0
    lon = 114.17 + (E - 836694.05) / 103000.0
    for _ in range(8):
        e0, n0 = hk1980_from_wgs84(lat, lon)
        de, dn = E - e0, N - n0
        if abs(de) < 1e-4 and abs(dn) < 1e-4:
            break
        lat += dn / 110730.0
        lon += de / 103050.0
    return lat, lon

# Web Mercator (Slippy Tile) helpers
def deg2num_f(lat, lon, z):
    lat_r = math.radians(lat)
    n = 2.0 ** z
    xt = (lon + 180.0) / 360.0 * n
    yt = (1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n
    return xt, yt

def num2deg(xt, yt, z):
    n = 2.0 ** z
    lon = xt / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * yt / n))))
    return lat, lon

def fetch_tile(layer, z, x, y):
    fp = CACHE / f"{layer}_{z}_{x}_{y}.png"
    if fp.exists() and fp.stat().st_size > 200:
        return Image.open(fp).convert('RGBA')
    if layer == 'base':
        url = f"https://mapapi.geodata.gov.hk/gs/api/v1.0.0/xyz/basemap/wgs84/{z}/{x}/{y}.png"
    else:
        url = f"https://mapapi.geodata.gov.hk/gs/api/v1.0.0/xyz/label/hk/tc/wgs84/{z}/{x}/{y}.png"
    req = urllib.request.Request(url, headers={'User-Agent': 'HKU-MHCD7001-FieldGuide/1.0'})
    with urllib.request.urlopen(req, timeout=10) as r:
        data = r.read()
    fp.write_bytes(data)
    return Image.open(io.BytesIO(data)).convert('RGBA')

def stitch_hk_basemap(lat_min, lat_max, lon_min, lon_max, z=17):
    x0f, y1f = deg2num_f(lat_min, lon_min, z)
    x1f, y0f = deg2num_f(lat_max, lon_max, z)
    xi0, xi1 = int(math.floor(x0f)), int(math.floor(x1f))
    yi0, yi1 = int(math.floor(y0f)), int(math.floor(y1f))
    w = (xi1 - xi0 + 1) * 256
    h = (yi1 - yi0 + 1) * 256
    canvas = Image.new('RGBA', (w, h), (245, 247, 250, 255))
    for xi in range(xi0, xi1 + 1):
        for yi in range(yi0, yi1 + 1):
            base = fetch_tile('base', z, xi, yi)
            lbl = fetch_tile('label', z, xi, yi)
            comp = Image.alpha_composite(base, lbl)
            canvas.paste(comp, ((xi - xi0) * 256, (yi - yi0) * 256))
    # Compute exact lon/lat bounds of stitched tile image
    lat_top, lon_left = num2deg(xi0, yi0, z)
    lat_bot, lon_right = num2deg(xi1 + 1, yi1 + 1, z)
    return np.asarray(canvas.convert('RGB')), (lon_left, lon_right, lat_bot, lat_top)

# Access time status (identical to run_enhanced_analysis.py)
def access_status(hour, weekday='TUE', unknown_open=True):
    types = {x['attributes']['AccessTimeID']: x['attributes']['AccessTimeType']
             for x in json.loads((ORIG / 'raw' / 'network_table_1005_complete.json').read_text('utf-8'))['features']}
    rows = collections.defaultdict(list)
    for x in json.loads((ORIG / 'raw' / 'network_table_1006_complete.json').read_text('utf-8'))['features']:
        rows[x['attributes']['AccessTimeID']].append(x['attributes'])
    daynames = ['MON', 'TUE', 'WED', 'THU', 'FRI', 'SAT', 'SUN']
    idx = daynames.index(weekday); prev = daynames[(idx - 1) % 7]
    def daymatch(code, day):
        return code == 'ED' or code == day or (code == 'WD' and day in daynames[:5]) or (code == 'WE' and day in daynames[5:])
    def minute(n): return (n // 100) * 60 + n % 100
    out = {}
    for aid in set(types) | set(rows):
        if aid not in types or aid not in rows:
            out[aid] = unknown_open; continue
        in_iv = False
        for r in rows[aid]:
            a, b = minute(r['FromTime']), minute(r['ToTime']); t = hour * 60
            hit = (daymatch(r['DayCode'], weekday) and a <= t < b) if a < b else ((daymatch(r['DayCode'], weekday) and t >= a) or (daymatch(r['DayCode'], prev) and t < b))
            in_iv |= hit
        out[aid] = in_iv if types[aid] == 'OPEN' else not in_iv
    return out

def minimum_csr(u, v, w, n):
    code = u.astype(np.int64) * n + v
    order = np.argsort(code, kind='stable')
    s = code[order]
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    values = np.minimum.reduceat(w[order], starts)
    codes = s[starts]
    return csr_matrix((values, (codes // n, codes % n)), shape=(n, n))

def build_graphs(E):
    u, v, w3 = E['u'], E['v'], E['w']
    coords = E['coords']
    ft = E['feature_type']; loc = E['location']
    dxy = np.hypot(coords[v, 0] - coords[u, 0], coords[v, 1] - coords[u, 1])
    dz = coords[v, 2] - coords[u, 2]
    slope = np.where(dxy > 0.2, np.clip(dz / np.maximum(dxy, 0.2), -0.8, 0.8), 0.0)
    is_stair = np.isin(ft, [12, 20])
    is_lift = np.isin(ft, [10, 18])
    is_esc = np.isin(ft, [8, 16])

    tobler_rel = np.exp(-3.5 * np.abs(slope + 0.05)) / np.exp(-3.5 * 0.05)
    v_eff = np.clip(0.8 * tobler_rel, 0.15, 0.8 * 1.19)
    t_phys = w3 / v_eff
    t_phys = np.where(is_stair & (dz > 0), w3 / 0.30, np.where(is_stair, w3 / 0.40, t_phys))
    t_phys = np.where(is_lift, 30.0 + w3 / 0.8, t_phys)
    t_phys = np.where(is_esc, w3 / 0.5, t_phys)
    t_flat = w3 / 0.8

    def mk_mask(hour, bf=False):
        a = access_status(hour)
        ids = np.unique(E['access'])
        allowed = {i: (True if i == 0 else a.get(int(i), True)) for i in ids}
        tmask = np.array([allowed[int(i)] for i in E['access']])
        m = (E['enabled'] == 1) & (loc != 3) & tmask
        if bf:
            m &= (E['barrier'] == 2) & ~np.isin(ft, [8, 12, 13, 16, 20, 21])
        return m

    m14 = mk_mask(14, False)
    m23 = mk_mask(23, False)
    m23_bf = mk_mask(23, True)
    n = len(coords)

    # Directed edge lookup for attributes along reconstructed paths
    # Store best (min t_phys) edge index for each (u, v)
    def edge_lookup(mask, weight):
        idx = np.flatnonzero(mask)
        best = {}
        for k in idx:
            key = (int(u[k]), int(v[k]))
            wk = float(weight[k])
            if key not in best or wk < best[key][0]:
                best[key] = (wk, int(k))
        return best

    G14_phys = minimum_csr(u[m14], v[m14], t_phys[m14], n)
    G23_phys = minimum_csr(u[m23], v[m23], t_phys[m23], n)
    G23_bf = minimum_csr(u[m23_bf], v[m23_bf], t_phys[m23_bf], n)

    return {
        'G14_phys': G14_phys, 'G23_phys': G23_phys, 'G23_bf': G23_bf,
        'm14': m14, 'm23': m23, 'm23_bf': m23_bf,
        't_phys': t_phys, 't_flat': t_flat,
        'is_stair': is_stair, 'is_lift': is_lift, 'is_esc': is_esc,
        'lk14': edge_lookup(m14, t_phys), 'lk23': edge_lookup(m23, t_phys),
    }

def trace_route(G, lk, src, dst, E, Gpack):
    dist, pred = dijkstra(G, directed=True, indices=src, return_predecessors=True)
    if not np.isfinite(dist[dst]):
        return None
    nodes = [dst]
    cur = dst
    while cur != src and cur >= 0:
        cur = int(pred[cur])
        nodes.append(cur)
        if len(nodes) > 5000:
            return None
    nodes.reverse()
    coords = E['coords']
    cum_d = [0.0]; zs = [float(coords[nodes[0], 2])]
    lats = []; lons = []
    la0, lo0 = wgs84_from_hk1980(coords[nodes[0], 0], coords[nodes[0], 1])
    lats.append(la0); lons.append(lo0)
    segs_info = []
    tot_w = 0.0; tot_flat_s = 0.0; tot_phys_s = 0.0; asc = 0.0; desc = 0.0
    n_stair = 0; stair_len = 0.0; n_lift = 0; n_esc = 0; indoor_len = 0.0; night_closed_len = 0.0
    for a, b in zip(nodes[:-1], nodes[1:]):
        ek = lk[(a, b)][1]
        wlen = float(E['w'][ek])
        dz = float(coords[b, 2] - coords[a, 2])
        tot_w += wlen
        tot_flat_s += float(Gpack['t_flat'][ek])
        tot_phys_s += float(Gpack['t_phys'][ek])
        if dz > 0: asc += dz
        else: desc += (-dz)
        st = bool(Gpack['is_stair'][ek])
        lf = bool(Gpack['is_lift'][ek])
        es = bool(Gpack['is_esc'][ek])
        ind = int(E['location'][ek]) in (2, 4)
        ncl = not bool(Gpack['m23'][ek])
        if st: n_stair += 1; stair_len += wlen
        if lf: n_lift += 1
        if es: n_esc += 1
        if ind: indoor_len += wlen
        if ncl: night_closed_len += wlen
        la1, lo1 = wgs84_from_hk1980(coords[b, 0], coords[b, 1])
        segs_info.append({
            'lon0': lons[-1], 'lat0': lats[-1], 'lon1': lo1, 'lat1': la1,
            'd0': cum_d[-1], 'd1': tot_w, 'z0': zs[-1], 'z1': float(coords[b, 2]),
            'stair': st, 'lift': lf, 'esc': es, 'indoor': ind, 'night_closed': ncl
        })
        cum_d.append(tot_w); zs.append(float(coords[b, 2]))
        lats.append(la1); lons.append(lo1)
    return {
        'nodes': nodes, 'lats': lats, 'lons': lons, 'cum_d': cum_d, 'zs': zs,
        'segs': segs_info,
        'dist_m': round(tot_w, 1),
        'flat_s_08': round(tot_flat_s, 1),
        'phys_s_08': round(tot_phys_s, 1),
        'young_s_12': round(tot_phys_s * (0.8 / 1.2), 1),
        'ascent_m': round(asc, 1),
        'descent_m': round(desc, 1),
        'z_start': round(zs[0], 1),
        'z_end': round(zs[-1], 1),
        'n_stair_edges': n_stair,
        'stair_len_m': round(stair_len, 1),
        'n_lift_edges': n_lift,
        'n_esc_edges': n_esc,
        'indoor_pct': round(100.0 * indoor_len / max(tot_w, 1.0), 1),
        'night_closed_m': round(night_closed_len, 1),
    }

def snap_point_to_network(lat, lon, E, mask):
    x, y = hk1980_from_wgs84(lat, lon)
    active_nodes = np.unique(np.r_[E['u'][mask], E['v'][mask]])
    coords = E['coords'][active_nodes]
    d2 = (coords[:, 0] - x)**2 + (coords[:, 1] - y)**2
    best = int(active_nodes[int(np.argmin(d2))])
    return best, math.sqrt(float(np.min(d2)))

def make_stop_map(stop_cfg, r14, r23, r23_bf, E, Gpack, out_name):
    # Compute bounding box around start, end, and route with nice margin
    all_lats = list(r14['lats']) + ([stop_cfg['start_lat'], stop_cfg['end_lat']])
    all_lons = list(r14['lons']) + ([stop_cfg['start_lon'], stop_cfg['end_lon']])
    if r23:
        all_lats += list(r23['lats']); all_lons += list(r23['lons'])
    lat_c = 0.5 * (min(all_lats) + max(all_lats))
    lon_c = 0.5 * (min(all_lons) + max(all_lons))
    dlat = max(max(all_lats) - min(all_lats), 0.0026) * 0.72
    dlon = max(max(all_lons) - min(all_lons), 0.0040) * 0.72
    # Keep comfortable ~1.6:1 landscape aspect ratio (lon degrees ~0.925 * lat degrees at 22.3N)
    if dlon / dlat < 1.55:
        dlon = dlat * 1.55
    else:
        dlat = dlon / 1.65
    lat_min, lat_max = lat_c - dlat, lat_c + dlat
    lon_min, lon_max = lon_c - dlon, lon_c + dlon

    img, (bl, br, bb, bt) = stitch_hk_basemap(lat_min, lat_max, lon_min, lon_max, z=17)

    fig = plt.figure(figsize=(7.6, 4.95))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.35, 1.15], hspace=0.28)
    ax = fig.add_subplot(gs[0])
    axp = fig.add_subplot(gs[1])

    # Render official HK LandsD basemap + Chinese/English building & street labels
    ax.imshow(img, extent=[bl, br, bb, bt], aspect='auto', alpha=0.92, zorder=0)

    # Overlay local staircase & 23:00-closed links faintly for context
    x0, y0 = hk1980_from_wgs84(lat_min, lon_min)
    x1, y1 = hk1980_from_wgs84(lat_max, lon_max)
    coords = E['coords']
    u, v = E['u'], E['v']
    m_win = Gpack['m14'] & (np.maximum(coords[u,0], coords[v,0]) >= x0) & (np.minimum(coords[u,0], coords[v,0]) <= x1) & \
            (np.maximum(coords[u,1], coords[v,1]) >= y0) & (np.minimum(coords[u,1], coords[v,1]) <= y1)
    idx_st = np.flatnonzero(m_win & Gpack['is_stair'])
    if len(idx_st):
        st_segs = []
        for k in idx_st:
            la0, lo0 = wgs84_from_hk1980(coords[u[k], 0], coords[u[k], 1])
            la1, lo1 = wgs84_from_hk1980(coords[v[k], 0], coords[v[k], 1])
            st_segs.append([(lo0, la0), (lo1, la1)])
        ax.add_collection(LineCollection(st_segs, colors=AMBER, linewidths=1.0, alpha=0.55, zorder=2))

    # Plot 23:00 physiological route if different from 14:00
    diff_night = (r23 is not None) and (abs(r23['dist_m'] - r14['dist_m']) > 12.0)
    if diff_night:
        ax.plot(r23['lons'], r23['lats'], color=PURPLE, lw=3.8, alpha=0.82, ls='--', zorder=3, label='23:00 夜间绕行路径')

    # Plot primary 14:00 physiological route with crisp white halo
    ax.plot(r14['lons'], r14['lats'], color='white', lw=5.6, alpha=0.92, solid_capstyle='round', zorder=4)
    ax.plot(r14['lons'], r14['lats'], color=NAVY, lw=3.2, solid_capstyle='round', zorder=5, label='3D 模型实测步行路线')

    # Highlight stair, lift/escalator, and 23:00-closed segments ON the route
    for seg in r14['segs']:
        if seg['stair']:
            ax.plot([seg['lon0'], seg['lon1']], [seg['lat0'], seg['lat1']], color=AMBER, lw=3.8, zorder=6)
        elif seg['lift'] or seg['esc']:
            ax.plot([seg['lon0'], seg['lon1']], [seg['lat0'], seg['lat1']], color=TEAL, lw=3.8, zorder=6)
        if seg['night_closed']:
            ax.plot([seg['lon0'], seg['lon1']], [seg['lat0'], seg['lat1']], color=PURPLE, lw=2.2, ls=':', zorder=7)

    # Start A & End B markers with crisp labels
    ax.scatter([stop_cfg['start_lon']], [stop_cfg['start_lat']], s=135, c=TEAL, marker='o', ec='white', lw=1.6, zorder=9)
    ax.text(stop_cfg['start_lon'], stop_cfg['start_lat'], 'A', color='white', fontsize=7.5, fontweight='bold', ha='center', va='center', zorder=10)
    ax.scatter([stop_cfg['end_lon']], [stop_cfg['end_lat']], s=155, c=TERRA, marker='s', ec='white', lw=1.6, zorder=9)
    ax.text(stop_cfg['end_lon'], stop_cfg['end_lat'], 'B', color='white', fontsize=7.5, fontweight='bold', ha='center', va='center', zorder=10)

    # Place non-overlapping A / B callout badges in clear corners
    sdx, sdy = stop_cfg['a_offset']
    edx, edy = stop_cfg['b_offset']
    ax.annotate(f"起点 A: {stop_cfg['start_short']}",
                xy=(stop_cfg['start_lon'], stop_cfg['start_lat']),
                xytext=(stop_cfg['start_lon'] + sdx, stop_cfg['start_lat'] + sdy),
                fontsize=7.3, fontweight='bold', color=TEAL,
                bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=TEAL, lw=0.95, alpha=0.95),
                arrowprops=dict(arrowstyle='->', color=TEAL, lw=1.0), zorder=11)
    ax.annotate(f"终点 B: {stop_cfg['end_short']}",
                xy=(stop_cfg['end_lon'], stop_cfg['end_lat']),
                xytext=(stop_cfg['end_lon'] + edx, stop_cfg['end_lat'] + edy),
                fontsize=7.3, fontweight='bold', color=TERRA,
                bbox=dict(boxstyle='round,pad=0.25', fc='#FFF7F5', ec=TERRA, lw=0.95, alpha=0.95),
                arrowprops=dict(arrowstyle='->', color=TERRA, lw=1.0), zorder=11)

    ax.set_xlim(lon_min, lon_max); ax.set_ylim(lat_min, lat_max)
    # Correct lon/lat aspect ratio at Hong Kong latitude (22.3 deg N)
    ax.set_aspect(1.0 / math.cos(math.radians(lat_c)))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor('#94A3B8'); sp.set_linewidth(0.8)

    # Scale bar (100 m or 200 m) in lower-left
    bar_m = 100.0 if (lon_max - lon_min) * 103000 < 700 else 200.0
    dlon_bar = bar_m / (111320.0 * math.cos(math.radians(lat_c)))
    bx0 = lon_min + 0.04 * (lon_max - lon_min)
    by0 = lat_min + 0.06 * (lat_max - lat_min)
    ax.add_patch(FancyBboxPatch((bx0 - 0.01*(lon_max-lon_min), by0 - 0.025*(lat_max-lat_min)),
                                dlon_bar + 0.02*(lon_max-lon_min), 0.095*(lat_max-lat_min),
                                boxstyle='round,pad=0.0001', fc='white', ec=BORDER, lw=0.6, alpha=0.92, zorder=8))
    ax.plot([bx0, bx0 + dlon_bar], [by0, by0], color=INK, lw=2.0, zorder=9)
    ax.text(bx0 + dlon_bar/2, by0 + 0.018*(lat_max-lat_min), f"{int(bar_m)} m", ha='center', va='bottom', fontsize=6.8, fontweight='bold', color=INK, zorder=9)

    # Legend in upper-right
    handles = [
        Line2D([0],[0], color=NAVY, lw=2.8, label='模型步行路线 (14:00)'),
        Line2D([0],[0], color=AMBER, lw=2.8, label='楼梯段 / 周边阶梯'),
        Line2D([0],[0], color=TEAL, lw=2.8, label='升降机 / 自动扶梯'),
    ]
    if diff_night or r14['night_closed_m'] > 0:
        handles.append(Line2D([0],[0], color=PURPLE, lw=2.2, ls='--', label='23:00 夜间关闭/绕行'))
    ax.legend(handles=handles, loc=stop_cfg.get('legend_loc', 'upper right'), frameon=True,
              facecolor='white', edgecolor=BORDER, framealpha=0.95, fontsize=6.6, borderpad=0.35, handlelength=1.4)
    ax.set_title(stop_cfg['map_title'], loc='left', pad=6, color=NAVY)

    # Bottom Panel: 3D Elevation & Vertical Impedance Profile
    ds = np.array(r14['cum_d']); zs = np.array(r14['zs'])
    z_lo = min(zs.min(), zs.max() - 5) - 2.5
    z_hi = zs.max() + max(5.0, 0.25 * (zs.max() - zs.min() + 4))
    axp.fill_between(ds, z_lo, zs, color='#E2E8F0', alpha=0.55, zorder=1)
    axp.plot(ds, zs, color=NAVY, lw=1.8, zorder=3)
    for seg in r14['segs']:
        if seg['stair']:
            axp.plot([seg['d0'], seg['d1']], [seg['z0'], seg['z1']], color=AMBER, lw=3.2, zorder=4)
        elif seg['lift'] or seg['esc']:
            axp.plot([seg['d0'], seg['d1']], [seg['z0'], seg['z1']], color=TEAL, lw=3.2, zorder=4)
    axp.scatter([ds[0], ds[-1]], [zs[0], zs[-1]], s=38, c=[TEAL, TERRA], ec='white', lw=0.8, zorder=5)

    # Summary strip right inside profile top-left / top-right
    bf_str = f"{r23_bf['phys_s_08']/60:.1f}分 ({int(round(r23_bf['dist_m']))}m)" if r23_bf else "无障碍断路"
    info_txt = (f"路程 {r14['dist_m']:.0f} m  |  总爬升 +{r14['ascent_m']:.1f} m ({r14['z_start']:.0f}m -> {r14['z_end']:.0f}m)  |  "
                f"平地预测 {r14['flat_s_08']/60:.1f} 分 -> 生理3D预测 {r14['phys_s_08']/60:.1f} 分 (长者0.8m/s)  |  23:00无障碍: {bf_str}")
    axp.set_title(info_txt, loc='left', fontsize=7.2, fontweight='bold', color=INK, pad=4)
    axp.set_xlabel('沿模型路径累计步行距离 (m)', fontsize=7.5)
    axp.set_ylabel('海拔高度 (m)', fontsize=7.5)
    axp.set_xlim(0, max(ds[-1] * 1.03, 50))
    axp.set_ylim(z_lo, z_hi)
    axp.grid(True, color='#E2E8F0', lw=0.5)
    axp.spines['top'].set_visible(False); axp.spines['right'].set_visible(False)

    fig.savefig(MAPS / f'{out_name}.pdf', bbox_inches='tight', pad_inches=0.05)
    fig.savefig(MAPS / f'{out_name}.png', dpi=260, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {out_name}: dist={r14['dist_m']}m, asc=+{r14['ascent_m']}m, phys14={r14['phys_s_08']}s, phys23={(r23['phys_s_08'] if r23 else None)}s, bf23={(r23_bf['phys_s_08'] if r23_bf else None)}s", flush=True)

def make_overview_map(stops_meta):
    j = json.loads((ORIG / 'raw' / 'district_features.json').read_text('utf-8'))
    polys = []
    for f in j['features']:
        for ring in f['geometry']['rings']:
            arr = np.asarray(ring, dtype=float)
            if len(arr) >= 4:
                step = max(1, len(arr) // 300)
                sub = arr[::step]
                if len(sub) >= 4:
                    polys.append(MplPolygon(sub, closed=True))

    fig, ax = plt.subplots(figsize=(7.5, 3.05))
    ax.add_collection(PatchCollection(polys, facecolor='#EFF3F8', edgecolor='#CBD5E1', lw=0.45, zorder=0))

    xs = [s['end_x'] for s in stops_meta]
    ys = [s['end_y'] for s in stops_meta]
    # Sequence arrows 1 -> 2 -> 3 -> 4
    for i in range(len(stops_meta) - 1):
        ax.annotate('', xy=(xs[i+1], ys[i+1]), xytext=(xs[i], ys[i]),
                    arrowprops=dict(arrowstyle='->', color=SLATE if i < 2 else MUTED,
                                    lw=1.7 if i < 2 else 1.2, ls='-' if i < 2 else '--',
                                    connectionstyle='arc3,rad=-0.16', shrinkA=9, shrinkB=9), zorder=3)

    offsets = [
        (-6800, 1500),   # 1 Lai Kok (cleanly left)
        (2600, 4300),    # 2 WTS / Chuk Yuen (cleanly upper-right)
        (4200, -3400),   # 3 Lam Tin East (cleanly below-right of dot 3)
        (-6200, -2900),  # 4 Sai Ying Pun (cleanly below-left of dot 4)
    ]
    cols = [TERRA, TEAL, NAVY, PURPLE]
    for i, s in enumerate(stops_meta):
        ax.scatter([s['end_x']], [s['end_y']], s=150, c=cols[i], ec='white', lw=1.4, zorder=5)
        ax.text(s['end_x'], s['end_y'], str(i+1), color='white', fontsize=7.6, fontweight='bold', ha='center', va='center', zorder=6)
        dx, dy = offsets[i]
        ax.annotate(f"第{i+1}站: {s['ov_label']}",
                    xy=(s['end_x'], s['end_y']), xytext=(s['end_x'] + dx, s['end_y'] + dy),
                    fontsize=7.2, fontweight='bold', color=cols[i], ha='center',
                    bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=cols[i], lw=0.85, alpha=0.96),
                    arrowprops=dict(arrowstyle='-', color=cols[i], lw=0.8), zorder=7)

    ax.set_xlim(822000, 852500); ax.set_ylim(810500, 830200)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_edgecolor(BORDER); sp.set_linewidth(0.7)
    ax.set_title('半日港铁顺路考察总览：第1站 丽阁 (深水埗) -> 第2站 黄大仙/竹园 -> 第3站 蓝田东 -> 第4站 西营盘 (回HKU顺路)', loc='left', fontsize=8.1, color=NAVY, pad=6)

    # Scale bar 2 km placed cleanly in lower-right ocean space
    ax.plot([848200, 850200], [812200, 812200], color=INK, lw=1.8, zorder=6)
    ax.text(849200, 812600, '2 km', ha='center', va='bottom', fontsize=6.8, fontweight='bold', color=INK, zorder=6)

    fig.savefig(MAPS / 'map0_overview_mtr.pdf', bbox_inches='tight', pad_inches=0.05)
    fig.savefig(MAPS / 'map0_overview_mtr.png', dpi=260, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    print("Saved map0_overview_mtr", flush=True)

def main():
    print("Loading 3D pedestrian network & facility registry...", flush=True)
    F = json.loads((ORIG / 'data' / 'facility_registry.json').read_text('utf-8'))
    S = json.loads((ORIG / 'data' / 'network_snaps.json').read_text('utf-8'))
    E = np.load(ORIG / 'data' / 'network_edges.npz')
    fmap = {f['id']: f for f in F}
    sm_ord = {(x['type'], x['id']): x for x in S if not x['barrierfree']}
    sm_bf = {(x['type'], x['id']): x for x in S if x['barrierfree']}

    Gpack = build_graphs(E)

    stops = [
        {
            'stop_no': 1,
            'code': 'S1',
            'fac_id': 'H072',
            'name_zh': '丽阁社区会堂',
            'name_en': 'Lai Kok Community Hall',
            'district': '深水埗 (Sham Shui Po)',
            'ov_label': '丽阁社区会堂 (H072)\n长沙湾站C2 -> 唯一共识#1锚点',
            'mtr_exit': '长沙湾站 C2 出口（元州邨侧）进，A1 出口离',
            'start_short': '元州邨/长沙湾站C2口',
            'end_short': '丽阁社区会堂 (H072, G/F)',
            'start_lat': 22.336470, 'start_lon': 114.156157,
            'end_lat': fmap['H072']['latitude'], 'end_lon': fmap['H072']['longitude'],
            'a_offset': (0.00075, 0.00050), 'b_offset': (-0.00215, -0.00042),
            'legend_loc': 'upper left',
            'map_title': '第1站: 元州邨 (长沙湾站C2) -> 丽阁社区会堂 (H072) | 共识#1平地公屋锚点',
            'out_name': 'map1_H072_laikok',
            'paper_role': '全港3,081组帕累托最优解的唯一不变锚点 (+20,597名长者，含13,074名Q1公屋长者)',
        },
        {
            'stop_no': 2,
            'code': 'S2',
            'fac_id': 'H010',
            'extra_fac_id': 'H013',
            'name_zh': '黄大仙社区中心(H013) -> 竹园邨社区中心(H010)',
            'name_en': 'Wong Tai Sin CC -> Chuk Yuen Estate CC',
            'district': '黄大仙 (Wong Tai Sin)',
            'ov_label': '黄大仙(H013) -> 竹园(H010)\n日夜悬崖 + Pareto拐点最优',
            'mtr_exit': '黄大仙站 D2 / E 出口（正德街）',
            'start_short': '黄大仙社区中心 (H013, 仅日间)',
            'end_short': '竹园邨社区中心 (H010, Pareto拐点)',
            'start_lat': fmap['H013']['latitude'], 'start_lon': fmap['H013']['longitude'],
            'end_lat': fmap['H010']['latitude'], 'end_lon': fmap['H010']['longitude'],
            'a_offset': (0.00075, -0.00055), 'b_offset': (0.00085, 0.00038),
            'legend_loc': 'upper left',
            'map_title': '第2站: 黄大仙社区中心 (H013) -> 竹园邨社区中心 (H010) | 日夜悬崖与Pareto拐点',
            'out_name': 'map2_H013_H010_wts_chukyuen',
            'paper_role': 'H013实证22:00关闭导致的日夜悬崖 (30.6%->7.3%)；H010为与丽阁配对的拐点及#1无障碍最优搭档 (+35,089总/+36,643无障碍)',
        },
        {
            'stop_no': 3,
            'code': 'S3',
            'fac_id': 'H067',
            'name_zh': '蓝田(东区)社区会堂',
            'name_en': 'Lam Tin (East) Community Hall',
            'district': '观塘 (Kwun Tong)',
            'ov_label': '蓝田东社区会堂 (H067)\nFigure 3a 山地楼梯壁垒',
            'mtr_exit': '蓝田站 A 出口（经汇景广场/启田商场）',
            'start_short': '启田商场入口 (安田街50号)',
            'end_short': '蓝田东社区会堂 (H067, 2/F)',
            'start_lat': 22.308283, 'start_lon': 114.235245,
            'end_lat': fmap['H067']['latitude'], 'end_lon': fmap['H067']['longitude'],
            'a_offset': (-0.00085, 0.00185), 'b_offset': (-0.0012, 0.00165),
            'legend_loc': 'lower right',
            'map_title': '第3站: 启田商场 -> 蓝田(东区)社区会堂 (H067) | 山地爬坡、楼梯与夜间通道关闭实证',
            'out_name': 'map3_H067_lamtin',
            'paper_role': 'Figure 3a核心案例：720m圈内27,390名长者仅5,969人生理可达（山地楼梯淘汰21,421人），观塘全港未覆盖长者最多(137,856人)',
        },
        {
            'stop_no': 4,
            'code': 'S4',
            'fac_id': 'H099',
            'name_zh': '西营盘社区综合大楼社区会堂',
            'name_en': 'Sai Ying Pun Community Complex CH',
            'district': '中西区 (Central & Western)',
            'ov_label': '西营盘社区会堂 (H099)\n回HKU顺路: 坡度腰斩实证',
            'mtr_exit': '西营盘站 B2 出口（正街/第二街），距HKU仅1站',
            'start_short': '正街街市 (正街44号/B2口旁)',
            'end_short': '西营盘社区会堂 (H099, 3/F)',
            'start_lat': 22.286371, 'start_lon': 114.142057,
            'end_lat': fmap['H099']['latitude'], 'end_lon': fmap['H099']['longitude'],
            'a_offset': (-0.00145, 0.00060), 'b_offset': (0.00010, -0.00095),
            'legend_loc': 'upper right',
            'map_title': '第4站(回HKU顺路): 正街街市 -> 西营盘社区综合大楼 (H099) | 中西区坡度覆盖率腰斩实证',
            'out_name': 'map4_H099_saiyingpun',
            'paper_role': '中西区因半山陡坡导致生理覆盖率近乎腰斩 (24.4%平地 -> 12.7%生理3D)，实证正街扶梯/楼梯与高街爬升阻力',
        },
    ]

    summary = []
    csv_rows = []
    for s in stops:
        src14, d_snap = snap_point_to_network(s['start_lat'], s['start_lon'], E, Gpack['m14'])
        dst_ord = sm_ord['facility', s['fac_id']]['node']
        r14 = trace_route(Gpack['G14_phys'], Gpack['lk14'], src14, dst_ord, E, Gpack)

        src23, _ = snap_point_to_network(s['start_lat'], s['start_lon'], E, Gpack['m23'])
        r23 = trace_route(Gpack['G23_phys'], Gpack['lk23'], src23, dst_ord, E, Gpack)

        src23_bf, _ = snap_point_to_network(s['start_lat'], s['start_lon'], E, Gpack['m23_bf'])
        dst_bf = sm_bf['facility', s['fac_id']]['node']
        r23_bf = trace_route(Gpack['G23_bf'], Gpack['lk23'], src23_bf, dst_bf, E, Gpack)

        make_stop_map(s, r14, r23, r23_bf, E, Gpack, s['out_name'])

        ex, ey = hk1980_from_wgs84(s['end_lat'], s['end_lon'])
        s['end_x'], s['end_y'] = ex, ey
        gmap_start = f"https://www.google.com/maps/search/?api=1&query={s['start_lat']:.6f},{s['start_lon']:.6f}"
        gmap_end = f"https://www.google.com/maps/search/?api=1&query={s['end_lat']:.6f},{s['end_lon']:.6f}"
        gmap_dir = f"https://www.google.com/maps/dir/?api=1&origin={s['start_lat']:.6f},{s['start_lon']:.6f}&destination={s['end_lat']:.6f},{s['end_lon']:.6f}&travelmode=walking"

        rec = {
            'stop_no': s['stop_no'], 'code': s['code'], 'fac_id': s['fac_id'],
            'name_zh': s['name_zh'], 'name_en': s['name_en'], 'district': s['district'],
            'mtr_exit': s['mtr_exit'], 'start_short': s['start_short'], 'end_short': s['end_short'],
            'start_lat': s['start_lat'], 'start_lon': s['start_lon'],
            'end_lat': round(s['end_lat'], 6), 'end_lon': round(s['end_lon'], 6),
            'gmap_start': gmap_start, 'gmap_end': gmap_end, 'gmap_dir': gmap_dir,
            'r14': {k: v for k, v in r14.items() if k not in ('nodes', 'lats', 'lons', 'cum_d', 'zs', 'segs')},
            'r23': ({k: v for k, v in r23.items() if k not in ('nodes', 'lats', 'lons', 'cum_d', 'zs', 'segs')} if r23 else None),
            'r23_bf': ({k: v for k, v in r23_bf.items() if k not in ('nodes', 'lats', 'lons', 'cum_d', 'zs', 'segs')} if r23_bf else None),
            'paper_role': s['paper_role'],
        }
        summary.append(rec)
        csv_rows.append({
            'stop_code': s['code'], 'fac_id': s['fac_id'], 'venue_name': s['name_zh'],
            'date_time': '2026-11-29 ',
            'model_dist_m': r14['dist_m'], 'model_ascent_m': r14['ascent_m'],
            'model_flat_sec_08ms': r14['flat_s_08'], 'model_phys14_sec_08ms': r14['phys_s_08'],
            'model_phys23_sec_08ms': r23['phys_s_08'] if r23 else '',
            'observed_walk_sec': '', 'observed_pace_note': '',
            'entrance_floor_verified': '', 'step_free_verified_YN': '', 'lift_working_YN': '',
            'stair_count_approx': '', 'mall_or_passage_closing_time': '',
            'heat_shelter_signage_YN': '', 'shade_cover_pct': '', 'benches_along_route_YN': '',
            'photo_ids_taken': f"{s['code']}-01..{s['code']}-05", 'field_notes': ''
        })

    make_overview_map(stops)
    (FA / 'field_routes_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), 'utf-8')
    pd.DataFrame(csv_rows).to_csv(FA / 'field_audit_log_template.csv', index=False, encoding='utf-8-sig')
    print("ALL FIELD ROUTE MAPS & TEMPLATES GENERATED!", flush=True)

if __name__ == '__main__':
    main()
