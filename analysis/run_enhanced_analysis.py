"""Enhanced Urban Health Spatial Analytics & Epidemiological Modelling Pipeline (v2)
for MHCD7001 Individual Term Paper / Publishable Working Paper:
  - Module A: LOOCV-validated elevation-adjusted HKO nocturnal/daytime heat hazard (38 stations, 2021-2025 + 1980-2026 HQ trend)
  - Module B: True 3D physiological accessibility cascade (2D -> Flat 3D -> Tobler Slope+Stair+Lift -> 23:00 -> Step-Free) + Route micro-environment audit
  - Module C: Multivariable ecological regression (statsmodels Logistic + District-clustered SEs + Log-Distance OLS + District FE + Moran's I + Housing x Income stratification + Double-Jeopardy audit)
  - Module D: Four-objective exact enumeration & Pareto frontier (Efficiency, Heat-Risk, Q1-PRH Equity, Step-Free Mobility) + physiological sensitivity matrix

Reads frozen official datasets from HK_heat_shelters/reproduce/ (read-only) and HKO heat data from HK_heat_shelters_v2/data_ext/.
"""
from pathlib import Path
import json, collections, itertools, math, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import cdist
from scipy import stats
import statsmodels.api as sm_api

ORIG = Path(__file__).resolve().parent.parent / 'raw_reproduce'
ORIG_RAW = ORIG / 'raw'
ORIG_DATA = ORIG / 'data'
ORIG_RES = ORIG / 'results'

V2 = Path(__file__).resolve().parent.parent
EXT = V2 / 'data_ext'
RES = V2 / 'results_v2'
RES.mkdir(parents=True, exist_ok=True)

def fval(x):
    if x is None or x == '-':
        return 0.0 if x == '-' else np.nan
    try:
        return float(x)
    except (ValueError, TypeError):
        return np.nan

def fval_strict(x):
    if x is None or x == '-':
        return np.nan
    try:
        return float(x)
    except (ValueError, TypeError):
        return np.nan

def minimum_csr(u, v, w, n):
    code = u.astype(np.int64) * n + v
    order = np.argsort(code, kind='stable')
    s = code[order]
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    values = np.minimum.reduceat(w[order], starts)
    codes = s[starts]
    return csr_matrix((values, (codes // n, codes % n)), shape=(n, n))

def access_status(hour, weekday='TUE', unknown_open=True):
    types = {x['attributes']['AccessTimeID']: x['attributes']['AccessTimeType']
             for x in json.loads((ORIG_RAW / 'network_table_1005_complete.json').read_text('utf-8'))['features']}
    rows = collections.defaultdict(list)
    for x in json.loads((ORIG_RAW / 'network_table_1006_complete.json').read_text('utf-8'))['features']:
        rows[x['attributes']['AccessTimeID']].append(x['attributes'])
    daynames = ['MON', 'TUE', 'WED', 'THU', 'FRI', 'SAT', 'SUN']
    idx = daynames.index(weekday)
    prev = daynames[(idx - 1) % 7]
    def daymatch(code, day):
        return code == 'ED' or code == day or (code == 'WD' and day in daynames[:5]) or (code == 'WE' and day in daynames[5:])
    def minute(n):
        return (n // 100) * 60 + n % 100
    out = {}
    for aid in set(types) | set(rows):
        if aid not in types or aid not in rows:
            out[aid] = unknown_open
            continue
        in_iv = False
        for r in rows[aid]:
            a, b = minute(r['FromTime']), minute(r['ToTime'])
            t = hour * 60
            if a < b:
                hit = daymatch(r['DayCode'], weekday) and a <= t < b
            else:
                hit = (daymatch(r['DayCode'], weekday) and t >= a) or (daymatch(r['DayCode'], prev) and t < b)
            in_iv |= hit
        out[aid] = in_iv if types[aid] == 'OPEN' else not in_iv
    return out

def exact_hk1980_from_wgs84(lat_deg, lon_deg):
    """Official Hong Kong Lands Department HK1980 Grid (EPSG:2326) Transverse Mercator projection
    from WGS84 geodetic coordinates (via official Molodensky shift dPhi=-5.5", dLam=+8.8").
    """
    # Step 1: WGS84 -> HK80 geodetic datum shift (HK Lands Dept official standard)
    phi = math.radians(lat_deg + 5.5 / 3600.0)
    lam = math.radians(lon_deg - 8.8 / 3600.0)
    # Step 2: International 1924 ellipsoid (HK80)
    a = 6378388.0
    f = 1.0 / 297.0
    e2 = 2 * f - f * f
    phi0 = math.radians(22.0 + 18.0 / 60.0 + 43.68 / 3600.0)
    lam0 = math.radians(114.0 + 10.0 / 60.0 + 42.80 / 3600.0)
    N0 = 819069.80
    E0 = 836694.05
    m0 = 1.0
    A0 = 1 - e2/4 - 3*e2**2/64 - 5*e2**3/256
    A2 = 3/8 * (e2 + e2**2/4 + 15*e2**3/128)
    A4 = 15/256 * (e2**2 + 3*e2**3/4)
    def merid(p):
        return a * (A0*p - A2*math.sin(2*p) + A4*math.sin(4*p))
    M = merid(phi); M0 = merid(phi0)
    sinp = math.sin(phi); cosp = math.cos(phi); tanp = math.tan(phi)
    nu = a / math.sqrt(1 - e2 * sinp * sinp)
    rho = a * (1 - e2) / ((1 - e2 * sinp * sinp) ** 1.5)
    psi = nu / rho
    dl = lam - lam0
    N = N0 + m0 * ((M - M0) + nu * sinp * cosp * dl**2 / 2.0 + nu * sinp * cosp**3 * (4*psi**2 + psi - tanp**2) * dl**4 / 24.0)
    E = E0 + m0 * (nu * cosp * dl + nu * cosp**3 * (psi - tanp**2) * dl**3 / 6.0)
    return E, N

# =====================================================================
# MODULE A: HKO NOCTURNAL & DAYTIME HEAT HAZARD INTERPOLATION (LOOCV)
# =====================================================================
def build_heat_hazard(O, L, S):
    print("\n[MODULE A] Building LOOCV-validated HKO Urban Heat Hazard...", flush=True)
    sdf = pd.read_csv(EXT / 'hko_station_heat_summary.csv')
    # Recompute exact HK1980 E,N for every station
    xy = [exact_hk1980_from_wgs84(r.lat, r.lon) for r in sdf.itertuples()]
    sdf['x'] = [p[0] for p in xy]
    sdf['y'] = [p[1] for p in xy]
    # Keep stations with >= 3 complete years in 2021-2025 (38 of 39; TPO retired/replaced by YCT)
    valid = sdf[sdf['valid_years_2021_2025'] >= 3].copy().reset_index(drop=True)
    print(f"  Using {len(valid)} HKO AWS stations with >=3 complete years (2021-2025)", flush=True)

    # Elevation-adjusted Regression-IDW (Universal spatial interpolation):
    # y_hat(s) = beta0 + beta1 * elev(s) + IDW_p(residuals)
    st_xy = valid[['x', 'y']].to_numpy()
    st_z = valid['elev_m'].to_numpy()

    def fit_eval_reg_idw(target_col, power=2.0, clamp_zero=False):
        y = valid[target_col].to_numpy()
        # LOOCV
        preds_loo = np.zeros(len(valid))
        for i in range(len(valid)):
            tr = np.arange(len(valid)) != i
            slope, intercept = np.polyfit(st_z[tr], y[tr], 1)
            res_tr = y[tr] - (intercept + slope * st_z[tr])
            d = np.hypot(st_xy[tr, 0] - st_xy[i, 0], st_xy[tr, 1] - st_xy[i, 1])
            w = 1.0 / np.maximum(d, 200.0) ** power
            res_hat = np.sum(w * res_tr) / np.sum(w)
            pred = intercept + slope * st_z[i] + res_hat
            if clamp_zero:
                pred = max(0.0, pred)
            preds_loo[i] = pred
        err = preds_loo - y
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))
        r2 = float(1.0 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2))
        # Also evaluate low-elevation populated stations (elev < 150m, where 99% of HK lives)
        low_m = st_z < 150
        rmse_low = float(np.sqrt(np.mean(err[low_m] ** 2)))
        mae_low = float(np.mean(np.abs(err[low_m])))
        # Full fit
        slope_all, intercept_all = np.polyfit(st_z, y, 1)
        res_all = y - (intercept_all + slope_all * st_z)
        def predict(px, py, pz):
            D = cdist(np.column_stack([px, py]), st_xy)
            W = 1.0 / np.maximum(D, 200.0) ** power
            r_hat = (W @ res_all) / W.sum(axis=1)
            out = intercept_all + slope_all * pz + r_hat
            return np.maximum(0.0, out) if clamp_zero else out
        stats_dict = {
            'target': target_col, 'n_stations': len(valid), 'power': power,
            'lapse_per_100m': round(float(slope_all * 100.0), 3),
            'intercept': round(float(intercept_all), 3),
            'loocv_r2': round(r2, 3), 'loocv_rmse': round(rmse, 3), 'loocv_mae': round(mae, 3),
            'loocv_rmse_low_elev': round(rmse_low, 3), 'loocv_mae_low_elev': round(mae_low, 3),
        }
        return predict, stats_dict

    pred_tmin, qa_tmin = fit_eval_reg_idw('summer_tmin_mean', power=2.0, clamp_zero=False)
    pred_hn, qa_hn = fit_eval_reg_idw('hot_nights_per_yr', power=2.0, clamp_zero=True)
    pred_chn, qa_chn = fit_eval_reg_idw('consec_hot_nights_per_yr', power=2.0, clamp_zero=True)
    pred_vhd, qa_vhd = fit_eval_reg_idw('very_hot_days_per_yr', power=2.0, clamp_zero=True)
    for qa in [qa_tmin, qa_hn, qa_chn, qa_vhd]:
        print("  LOOCV:", qa, flush=True)

    sm_snap = {(x['type'], x['id']): x for x in S if not x['barrierfree']}
    ox = np.array([o['x'] for o in O]); oy = np.array([o['y'] for o in O])
    oz = np.array([max(0.0, sm_snap['origin', o['id']]['projected_z']) for o in O])
    lx = np.array([l['x'] for l in L]); ly = np.array([l['y'] for l in L])
    lz = np.array([max(0.0, sm_snap['lsug', l['id']]['projected_z']) for l in L])

    o_heat = pd.DataFrame({
        'id': [o['id'] for o in O],
        'elev_z': oz,
        'summer_tmin_c': pred_tmin(ox, oy, oz),
        'hot_nights_yr': pred_hn(ox, oy, oz),
        'consec_hn_yr': pred_chn(ox, oy, oz),
        'vhd_yr': pred_vhd(ox, oy, oz),
    })
    l_heat = pd.DataFrame({
        'id': [l['id'] for l in L],
        'elev_z': lz,
        'summer_tmin_c': pred_tmin(lx, ly, lz),
        'hot_nights_yr': pred_hn(lx, ly, lz),
        'consec_hn_yr': pred_chn(lx, ly, lz),
        'vhd_yr': pred_vhd(lx, ly, lz),
    })
    valid.to_csv(RES / 'hko_stations_hk1980.csv', index=False, encoding='utf-8-sig')
    return o_heat, l_heat, {'tmin': qa_tmin, 'hot_nights': qa_hn, 'consec_hn': qa_chn, 'vhd': qa_vhd}

# =====================================================================
# MODULE B: TRUE 3D PHYSIOLOGICAL ACCESSIBILITY & ROUTE MICRO-AUDIT
# =====================================================================
def build_physiological_3d(E, F, O, L, S):
    print("\n[MODULE B] Solving True 3D Physiological Accessibility (Tobler + Stairs + Lifts)...", flush=True)
    u, v, w3 = E['u'], E['v'], E['w']
    coords = E['coords']
    ft = E['feature_type']
    loc = E['location']
    dxy = np.hypot(coords[v, 0] - coords[u, 0], coords[v, 1] - coords[u, 1])
    dz = coords[v, 2] - coords[u, 2]
    slope = np.where(dxy > 0.2, np.clip(dz / np.maximum(dxy, 0.2), -0.8, 0.8), 0.0)
    is_stair = np.isin(ft, [12, 20])
    is_lift = np.isin(ft, [10, 18])
    is_esc = np.isin(ft, [8, 16])

    def edge_time(v_flat=0.8, stair_up=0.30, stair_dn=0.40, lift_wait=30.0):
        # Tobler's hiking function calibrated so flat (slope=0) equals v_flat
        tobler_rel = np.exp(-3.5 * np.abs(slope + 0.05)) / np.exp(-3.5 * 0.05)
        v_eff = np.clip(v_flat * tobler_rel, 0.15, v_flat * 1.19)
        t = w3 / v_eff
        t = np.where(is_stair & (dz > 0), w3 / stair_up, np.where(is_stair, w3 / stair_dn, t))
        t = np.where(is_lift, lift_wait + w3 / 0.8, t)
        t = np.where(is_esc, w3 / 0.5, t)
        return t

    sm_ord = {(x['type'], x['id']): x for x in S if not x['barrierfree']}
    sm_bf = {(x['type'], x['id']): x for x in S if x['barrierfree']}
    onodes_ord = [sm_ord['origin', x['id']]['node'] for x in O]
    lnodes_ord = [sm_ord['lsug', x['id']]['node'] for x in L]
    onodes_bf = [sm_bf['origin', x['id']]['node'] for x in O]
    lnodes_bf = [sm_bf['lsug', x['id']]['node'] for x in L]

    def solve_time_matrix(hour, barrierfree, t_edge, fac_indices=None, limit_s=2400.0):
        a = access_status(hour)
        ids = np.unique(E['access'])
        allowed = {i: (True if i == 0 else a.get(int(i), True)) for i in ids}
        tmask = np.array([allowed[int(i)] for i in E['access']])
        mask = (E['enabled'] == 1) & (E['location'] != 3) & tmask
        if barrierfree:
            mask &= (E['barrier'] == 2) & ~np.isin(ft, [8, 12, 13, 16, 20, 21])
        G = minimum_csr(u[mask], v[mask], t_edge[mask], len(coords)).T.tocsr()
        sm = sm_bf if barrierfree else sm_ord
        onodes = onodes_bf if barrierfree else onodes_ord
        lnodes = lnodes_bf if barrierfree else lnodes_ord
        f_ix = range(len(F)) if fac_indices is None else fac_indices
        T_o = np.full((len(F), len(O)), np.inf)
        T_l = np.full((len(F), len(L)), np.inf)
        for fi in f_ix:
            d = dijkstra(G, directed=True, indices=sm['facility', F[fi]['id']]['node'], limit=limit_s)
            T_o[fi] = d[onodes]
            T_l[fi] = d[lnodes]
        return T_o, T_l

    # Primary physiological 3D travel time matrices for ALL 115 facilities (needed for Pareto re-evaluation!)
    t_prim = edge_time(v_flat=0.8, stair_up=0.30, stair_dn=0.40, lift_wait=30.0)
    t0 = time.time()
    T14_phys, L14_phys = solve_time_matrix(14, False, t_prim, limit_s=2200.0)
    T23_phys, L23_phys = solve_time_matrix(23, False, t_prim, limit_s=2200.0)
    T23_bf_phys, L23_bf_phys = solve_time_matrix(23, True, t_prim, limit_s=2200.0)
    print(f"  Solved primary physiological matrices for all {len(F)} facilities in {time.time()-t0:.1f}s", flush=True)

    # Parameter sensitivity on physiological model (active/night only -> very fast!)
    active = [i for i, f in enumerate(F) if f['category'] != 'candidate']
    night = [i for i, f in enumerate(F) if f['category'] == 'overnight']
    W = np.array([o['older'] for o in O])
    phys_sens = []
    for label, vf, su, sd, lw in [
        ('Mild (0.8 m/s, stair 0.45/0.55, lift 15s)', 0.8, 0.45, 0.55, 15.0),
        ('Primary (0.8 m/s, stair 0.30/0.40, lift 30s)', 0.8, 0.30, 0.40, 30.0),
        ('Strict (0.8 m/s, stair 0.22/0.30, lift 60s)', 0.8, 0.22, 0.30, 60.0),
        ('Slower older gait (0.6 m/s, primary vertical)', 0.6, 0.30, 0.40, 30.0),
        ('Faster older gait (1.0 m/s, primary vertical)', 1.0, 0.30, 0.40, 30.0),
    ]:
        te = edge_time(vf, su, sd, lw)
        t14, _ = solve_time_matrix(14, False, te, fac_indices=active, limit_s=1500.0)
        t23, _ = solve_time_matrix(23, False, te, fac_indices=night, limit_s=1500.0)
        c14 = np.min(t14[active], axis=0) <= 900.0
        c23 = np.min(t23[night], axis=0) <= 900.0
        phys_sens.append({
            'profile': label,
            'day14_older': round(float(W @ c14), 1), 'day14_pct': round(float(100 * (W @ c14) / W.sum()), 2),
            'night23_older': round(float(W @ c23), 1), 'night23_pct': round(float(100 * (W @ c23) / W.sum()), 2),
        })
    pd.DataFrame(phys_sens).to_csv(RES / 'physiological_sensitivity.csv', index=False)
    print("  Physiological sensitivity:\n", pd.DataFrame(phys_sens).to_string(index=False), flush=True)

    # Route micro-environment audit for covered origins at 14:00 (27 sites) and 23:00 (19 sites)
    # Build edge attribute lookup for minimum-cost edges at 14:00 & 23:00
    route_audit = {}
    for hour, ix_set, tag in [(14, active, 'day14'), (23, night, 'night23')]:
        a = access_status(hour)
        ids = np.unique(E['access'])
        allowed = {i: (True if i == 0 else a.get(int(i), True)) for i in ids}
        tmask = np.array([allowed[int(i)] for i in E['access']])
        mask = (E['enabled'] == 1) & (E['location'] != 3) & tmask
        um, vm, tm = u[mask], v[mask], t_prim[mask]
        wm, dzm, ftm, locm = w3[mask], dz[mask], ft[mask], loc[mask]
        # Keep index of min-cost edge per (u, v)
        n = len(coords)
        code = um.astype(np.int64) * n + vm
        order = np.argsort(code, kind='stable')
        s = code[order]
        starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
        # pick exact argmin edge per group
        best_idx = []
        ends = np.r_[starts[1:], len(order)]
        for st_i, en_i in zip(starts, ends):
            grp = order[st_i:en_i]
            best_idx.append(grp[np.argmin(tm[grp])])
        best_idx = np.array(best_idx)
        bu, bv = um[best_idx], vm[best_idx]
        bt, bw, bdz, bft, bloc = tm[best_idx], wm[best_idx], dzm[best_idx], ftm[best_idx], locm[best_idx]
        # Edge attr dict for fast path tracing
        attr_map = {(int(x), int(y)): (float(w_), float(dz_), int(ft_), int(lc_))
                    for x, y, w_, dz_, ft_, lc_ in zip(bu, bv, bw, bdz, bft, bloc)}
        # Multi-source reverse Dijkstra from all open facilities at once!
        G_rev = csr_matrix((bt, (bv, bu)), shape=(n, n))
        fac_nodes = [sm_ord['facility', F[fi]['id']]['node'] for fi in ix_set]
        dist_all, pred_all, _ = dijkstra(G_rev, directed=True, indices=fac_nodes, limit=1800.0, min_only=True, return_predecessors=True)
        # Trace every origin with dist <= 900s (15 min physiological)
        rows = []
        for oi, o in enumerate(O):
            node = onodes_ord[oi]
            t_sec = float(dist_all[node])
            if t_sec > 900.0 or not np.isfinite(t_sec):
                continue
            cur = node
            tot_len = 0.0; ascent = 0.0; descent = 0.0; stair_len = 0.0; indoor_len = 0.0; subway_len = 0.0; bridge_len = 0.0
            n_stairs = 0; n_lifts = 0; n_esc = 0
            steps = 0
            while pred_all[cur] >= 0 and steps < 5000:
                nxt = int(pred_all[cur])
                w_, dz_, ft_, lc_ = attr_map[(cur, nxt)]
                tot_len += w_
                if dz_ > 0: ascent += dz_
                else: descent += abs(dz_)
                if ft_ in (12, 20): stair_len += w_; n_stairs += 1
                if ft_ in (10, 18): n_lifts += 1
                if ft_ in (8, 16): n_esc += 1
                if lc_ == 2: indoor_len += w_
                if ft_ == 4: subway_len += w_
                if ft_ == 2: bridge_len += w_
                cur = nxt
                steps += 1
            rows.append({
                'origin_id': o['id'], 'older': o['older'], 'time_s': t_sec, 'dist_3d_m': tot_len,
                'ascent_m': ascent, 'descent_m': descent, 'vertical_change_m': ascent + descent,
                'has_stairs': n_stairs > 0, 'stair_len_m': stair_len, 'has_lift': n_lifts > 0, 'has_esc': n_esc > 0,
                'indoor_or_subway_pct': 100.0 * (indoor_len + subway_len) / max(tot_len, 1.0),
                'outdoor_pct': 100.0 * max(0.0, tot_len - indoor_len - subway_len) / max(tot_len, 1.0),
                'bridge_pct': 100.0 * bridge_len / max(tot_len, 1.0),
            })
        rdf = pd.DataFrame(rows)
        rdf.to_csv(RES / f'route_micro_audit_{tag}.csv', index=False)
        w_tot = rdf['older'].sum()
        route_audit[tag] = {
            'covered_origins': int(len(rdf)),
            'covered_older': round(float(w_tot), 1),
            'pct_older_using_stairs': round(float(100.0 * rdf.loc[rdf['has_stairs'], 'older'].sum() / w_tot), 1),
            'pct_older_using_lift': round(float(100.0 * rdf.loc[rdf['has_lift'], 'older'].sum() / w_tot), 1),
            'pct_older_ascent_ge_10m': round(float(100.0 * rdf.loc[rdf['ascent_m'] >= 10.0, 'older'].sum() / w_tot), 1),
            'weighted_mean_ascent_m': round(float((rdf['ascent_m'] * rdf['older']).sum() / w_tot), 2),
            'weighted_median_ascent_m': round(float(rdf['ascent_m'].median()), 2),
            'p90_ascent_m': round(float(rdf['ascent_m'].quantile(0.90)), 2),
            'weighted_mean_outdoor_pct': round(float((rdf['outdoor_pct'] * rdf['older']).sum() / w_tot), 1),
            'weighted_mean_indoor_subway_pct': round(float((rdf['indoor_or_subway_pct'] * rdf['older']).sum() / w_tot), 1),
        }
        print(f"  Route Micro-Audit ({tag}):", route_audit[tag], flush=True)

    np.savez_compressed(RES / 'time_phys_matrices.npz',
                        T14_phys=T14_phys, L14_phys=L14_phys,
                        T23_phys=T23_phys, L23_phys=L23_phys,
                        T23_bf_phys=T23_bf_phys, L23_bf_phys=L23_bf_phys)
    return T14_phys, L14_phys, T23_phys, L23_phys, T23_bf_phys, L23_bf_phys, route_audit, phys_sens

# =====================================================================
# MODULE C: MULTIVARIABLE ECOLOGICAL EPIDEMIOLOGY & EQUITY AUDIT
# =====================================================================
def run_ecological_models(O, L, F, R_orig, o_heat, l_heat, D14, D23, B14, B23, T14_phys, T23_phys, T23_bf_phys, L23_flat, L23_phys, L23_bf_flat):
    print("\n[MODULE C] Running Multivariable Ecological Epidemiology & Equity Models...", flush=True)
    active = [i for i, f in enumerate(F) if f['category'] != 'candidate']
    night = [i for i, f in enumerate(F) if f['category'] == 'overnight']

    # Map LSUG -> dominant district from R_orig
    lsug_dist = R_orig.groupby('parent_id')['district_model'].agg(lambda s: s.mode().iloc[0]).to_dict()
    l_heat_map = l_heat.set_index('id').to_dict('index')

    # Build LSUG analytical dataframe (n=1,746, directly observed published age & housing stats!)
    l_rows = []
    min_l23_flat = np.min(L23_flat[night], axis=0)
    min_l23_phys = np.min(L23_phys[night], axis=0)
    min_l23_bf = np.min(L23_bf_flat[night], axis=0)

    for i, l in enumerate(L):
        lid = l['id']
        dh = fval_strict(l.get('dh'))
        pub = fval(l.get('dh_pub'))
        pri = fval(l.get('dh_pri'))
        solo = fval(l.get('dhz_1'))
        r0 = fval(l.get('dh_r0'))
        edu_lo = fval(l.get('edu_pri_be'))
        tpop = fval_strict(l.get('t_pop'))
        inc = l.get('median_household_income')
        hm = l_heat_map[lid]
        l_rows.append({
            'id': lid, 'district': lsug_dist.get(lid, 'Unknown'),
            'x': l['x'], 'y': l['y'],
            'older': float(l['older']), 'population': float(l['population']),
            'area_km2': float(l['area_m2'] / 1e6),
            'older_density': float(l['older'] / max(l['area_m2'] / 1e6, 1e-4)),
            'log_dens': math.log1p(l['older'] / max(l['area_m2'] / 1e6, 1e-4)),
            'income': inc if (inc is not None and inc > 0) else np.nan,
            'log_inc': math.log(inc) if (inc is not None and inc > 0) else np.nan,
            'pub_share': (pub / dh) if (dh and dh > 0 and not np.isnan(pub)) else np.nan,
            'pri_share': (pri / dh) if (dh and dh > 0 and not np.isnan(pri)) else np.nan,
            'solo_share': (solo / dh) if (dh and dh > 0 and not np.isnan(solo)) else np.nan,
            'has_r0': 1.0 if (not np.isnan(r0) and r0 > 0) else 0.0,
            'low_edu_share': (edu_lo / tpop) if (tpop and tpop > 0 and not np.isnan(edu_lo)) else np.nan,
            'older_share': (l['older'] / tpop) if (tpop and tpop > 0) else np.nan,
            'elev_z': float(hm['elev_z']),
            'summer_tmin_c': float(hm['summer_tmin_c']),
            'hot_nights_yr': float(hm['hot_nights_yr']),
            'vhd_yr': float(hm['vhd_yr']),
            'cov23_flat': int(min_l23_flat[i] <= 720.0),
            'cov23_phys': int(min_l23_phys[i] <= 900.0),
            'cov23_bf': int(min_l23_bf[i] <= 720.0),
            'dist23_capped': float(min(min_l23_flat[i], 2600.0)) if np.isfinite(min_l23_flat[i]) else 2600.0,
        })
    ldf = pd.DataFrame(l_rows)
    ldf.to_csv(RES / 'lsug_analytical_table.csv', index=False, encoding='utf-8-sig')

    # Clean complete-case subset for regression (using LOOCV R2=0.893 summer_tmin_c as primary nocturnal heat hazard)
    cov_cols = ['log_inc', 'pub_share', 'solo_share', 'has_r0', 'older_share', 'log_dens', 'elev_z', 'summer_tmin_c']
    reg_df = ldf.dropna(subset=cov_cols).copy().reset_index(drop=True)
    # Standardize continuous predictors (keep has_r0 binary 0/1, pub_share per +50% or 1-SD -> report 1-SD for comparability)
    X_std = pd.DataFrame(index=reg_df.index)
    sds = {}
    for c in cov_cols:
        if c == 'has_r0':
            X_std[c] = reg_df[c].astype(float)
            sds[c] = 1.0
        else:
            sd = float(reg_df[c].std())
            X_std[c] = (reg_df[c] - reg_df[c].mean()) / sd
            sds[c] = sd

    def fit_logit_cluster(y_col, cols, label):
        y = reg_df[y_col].astype(float)
        X = sm_api.add_constant(X_std[cols])
        rob = sm_api.Logit(y, X).fit(disp=False, cov_type='cluster', cov_kwds={'groups': reg_df['district']})
        out = []
        for idx_c, name in enumerate(['const'] + cols):
            b = float(rob.params.iloc[idx_c]); se = float(rob.bse.iloc[idx_c]); p = float(rob.pvalues.iloc[idx_c])
            out.append({
                'model': label, 'variable': name, 'sd_unit': round(sds.get(name, 1.0), 4),
                'beta': round(b, 4), 'se_cluster': round(se, 4),
                'OR': round(math.exp(b), 3),
                'CI_low': round(math.exp(b - 1.96 * se), 3),
                'CI_high': round(math.exp(b + 1.96 * se), 3),
                'p_value': p,
                'pseudo_r2': round(float(rob.prsquared), 4),
                'n': int(len(reg_df)),
            })
        return out, rob, rob

    reg_rows = []
    # Unadjusted single-variable models for cov23_phys (for direct comparison in Forest Plot!)
    for c in cov_cols:
        r_un, _, _ = fit_logit_cluster('cov23_phys', [c], 'Unadjusted_Phys23')
        reg_rows.extend([x for x in r_un if x['variable'] != 'const'])

    # Multivariable models (Clustered by 18 Districts)
    for ycol, lbl in [('cov23_flat', 'Adjusted_Flat23'), ('cov23_phys', 'Adjusted_Phys23'), ('cov23_bf', 'Adjusted_BF23')]:
        r_adj, mod_obj, rob_obj = fit_logit_cluster(ycol, cov_cols, lbl)
        reg_rows.extend(r_adj)
        if ycol == 'cov23_phys':
            phys_mod_res = mod_obj
            phys_rob_res = rob_obj

    # Robustness: Continuous log-distance OLS + District Fixed Effects (on log(dist23_capped))
    X_fe = sm_api.add_constant(pd.concat([X_std[cov_cols], pd.get_dummies(reg_df['district'], drop_first=True, dtype=float)], axis=1))
    ols_fe = sm_api.OLS(np.log(reg_df['dist23_capped']), X_fe).fit(cov_type='HC3')
    fe_rows = []
    for c in cov_cols:
        b = float(ols_fe.params[c]); se = float(ols_fe.bse[c]); p = float(ols_fe.pvalues[c])
        fe_rows.append({'model': 'OLS_LogDist_DistrictFE', 'variable': c, 'beta': round(b, 4), 'se_hc3': round(se, 4),
                        'pct_dist_change': round(100 * (math.exp(b) - 1), 2), 'p_value': p, 'r2': round(float(ols_fe.rsquared), 4)})

    # Moran's I on deviance residuals of Adjusted_Phys23 (k=8 nearest neighbors spatial weights)
    resid = reg_df['cov23_phys'].values - phys_mod_res.predict(sm_api.add_constant(X_std[cov_cols])).values
    coords_l = reg_df[['x', 'y']].to_numpy()
    D_l = cdist(coords_l, coords_l)
    np.fill_diagonal(D_l, np.inf)
    nn_idx = np.argsort(D_l, axis=1)[:, :8]
    W_sp = np.zeros((len(reg_df), len(reg_df)))
    for i in range(len(reg_df)):
        W_sp[i, nn_idx[i]] = 1.0 / 8.0
    z_r = resid - resid.mean()
    moran_i = float((len(z_r) / W_sp.sum()) * (z_r @ (W_sp @ z_r)) / (z_r @ z_r))
    # Permutation test (199 permutations) for Moran's I
    rng = np.random.default_rng(42)
    perm_i = []
    for _ in range(199):
        zp = rng.permutation(z_r)
        perm_i.append((len(zp) / W_sp.sum()) * (zp @ (W_sp @ zp)) / (zp @ zp))
    moran_p = float((np.sum(np.abs(perm_i) >= abs(moran_i)) + 1) / 200.0)
    print(f"  Moran's I on Adjusted_Phys23 residuals (k=8 NN): I={moran_i:.4f}, perm_p={moran_p:.4f}", flush=True)

    reg_table = pd.DataFrame(reg_rows)
    reg_table.to_csv(RES / 'ecological_regression_results.csv', index=False)
    pd.DataFrame(fe_rows).to_csv(RES / 'ols_district_fe_robustness.csv', index=False)
    print("\n  === MULTIVARIABLE LOGISTIC REGRESSION (Physiological 23:00, District-Clustered SE) ===")
    print(reg_table[reg_table['model'] == 'Adjusted_Phys23'][['variable', 'OR', 'CI_low', 'CI_high', 'p_value']].to_string(index=False), flush=True)
    print("\n  === UNADJUSTED LOGISTIC REGRESSION (Physiological 23:00) ===")
    print(reg_table[reg_table['model'] == 'Unadjusted_Phys23'][['variable', 'OR', 'CI_low', 'CI_high', 'p_value']].to_string(index=False), flush=True)
    print("\n  === OLS LOG-DISTANCE WITH 18-DISTRICT FIXED EFFECTS ===")
    print(pd.DataFrame(fe_rows)[['variable', 'pct_dist_change', 'p_value']].to_string(index=False), flush=True)

    # Origin-level (SSUG, n=2,342) Housing x Income Stratification + Double-Jeopardy Audit
    lmap = {x['id']: x for x in L}
    o_df = R_orig.copy()
    o_df['elev_z'] = o_heat['elev_z'].values
    o_df['summer_tmin_c'] = o_heat['summer_tmin_c'].values
    o_df['hot_nights_yr'] = o_heat['hot_nights_yr'].values
    o_df['consec_hn_yr'] = o_heat['consec_hn_yr'].values
    o_df['vhd_yr'] = o_heat['vhd_yr'].values
    o_df['T14_phys_min'] = np.min(T14_phys[active], axis=0) / 60.0
    o_df['T23_phys_min'] = np.min(T23_phys[night], axis=0) / 60.0
    o_df['T23_bf_phys_min'] = np.min(T23_bf_phys[night], axis=0) / 60.0
    o_df['C_day14_phys'] = o_df['T14_phys_min'] <= 15.0
    o_df['C_night23_phys'] = o_df['T23_phys_min'] <= 15.0
    o_df['D_bf23_phys'] = o_df['T23_bf_phys_min'] <= 15.0

    pub_shares = []; solo_shares = []; has_r0_arr = []; older_shares = []
    for pid in o_df['parent_id']:
        l = lmap[pid]
        dh = fval_strict(l.get('dh'))
        pub = fval(l.get('dh_pub'))
        solo = fval(l.get('dhz_1'))
        r0 = fval(l.get('dh_r0'))
        tpop = fval_strict(l.get('t_pop'))
        pub_shares.append((pub / dh) if (dh and dh > 0 and not np.isnan(pub)) else np.nan)
        solo_shares.append((solo / dh) if (dh and dh > 0 and not np.isnan(solo)) else np.nan)
        has_r0_arr.append(bool(not np.isnan(r0) and r0 > 0))
        older_shares.append(l['older'] / tpop if (tpop and tpop > 0) else np.nan)
    o_df['pub_share'] = pub_shares
    o_df['solo_share'] = solo_shares
    o_df['has_r0'] = has_r0_arr
    o_df['older_share'] = older_shares

    # Income quartiles (exact LSUG cutpoints from original study: 21717.5, 30085.0, 44482.5)
    q_cuts = np.nanquantile([l['median_household_income'] if l['median_household_income'] is not None else np.nan for l in L], [0.25, 0.5, 0.75])
    o_df['inc_q'] = pd.cut(o_df['income'], bins=[-np.inf, q_cuts[0], q_cuts[1], q_cuts[2], np.inf], labels=['Q1 (Lowest)', 'Q2', 'Q3', 'Q4 (Highest)'])
    o_df['is_prh_dom'] = o_df['pub_share'] >= 0.50

    strat_rows = []
    for q in ['Q1 (Lowest)', 'Q2', 'Q3', 'Q4 (Highest)']:
        for prh_flag, hlbl in [(True, 'PRH-dominant (>=50%)'), (False, 'Private/Mixed (<50%)')]:
            sub = o_df[(o_df['inc_q'] == q) & (o_df['is_prh_dom'] == prh_flag)]
            w = float(sub['older'].sum())
            if w <= 0:
                continue
            strat_rows.append({
                'income_quartile': q, 'housing_regime': hlbl, 'n_origins': len(sub),
                'older_pop': round(w, 1),
                'day14_flat_pct': round(100.0 * (sub['older'] * sub['C_day14']).sum() / w, 2),
                'day14_phys_pct': round(100.0 * (sub['older'] * sub['C_day14_phys']).sum() / w, 2),
                'night23_flat_pct': round(100.0 * (sub['older'] * sub['C_night23']).sum() / w, 2),
                'night23_phys_pct': round(100.0 * (sub['older'] * sub['C_night23_phys']).sum() / w, 2),
                'bf23_flat_pct': round(100.0 * (sub['older'] * sub['D_route_barrierfree_night23']).sum() / w, 2),
                'mean_hot_nights': round(float((sub['hot_nights_yr'] * sub['older']).sum() / w), 1),
            })
    strat_df = pd.DataFrame(strat_rows)
    strat_df.to_csv(RES / 'income_housing_stratification.csv', index=False)
    print("\n  === INCOME QUARTILE x HOUSING REGIME STRATIFICATION ===")
    print(strat_df.to_string(index=False), flush=True)

    # Double-Jeopardy Audit: High Nocturnal Heat (Top Quartile of LOOCV-validated summer_tmin_c) x Low Income (Q1)
    tmin_q75 = float(np.quantile(o_df['summer_tmin_c'], 0.75))
    tmin_med = float(np.median(o_df['summer_tmin_c']))
    o_df['high_heat'] = o_df['summer_tmin_c'] >= tmin_q75
    dj_q1 = o_df[(o_df['inc_q'] == 'Q1 (Lowest)') & (o_df['high_heat'])]
    dj_q1_prh = dj_q1[dj_q1['is_prh_dom']]
    dj_summary = {
        'summer_tmin_p75_cut_c': round(tmin_q75, 2), 'summer_tmin_median_c': round(tmin_med, 2),
        'high_heat_all_older': round(float(o_df.loc[o_df['high_heat'], 'older'].sum()), 1),
        'high_heat_night23_phys_pct': round(float(100 * (o_df.loc[o_df['high_heat'], 'older'] * o_df.loc[o_df['high_heat'], 'C_night23_phys']).sum() / o_df.loc[o_df['high_heat'], 'older'].sum()), 2),
        'dj_q1_high_heat_older': round(float(dj_q1['older'].sum()), 1),
        'dj_q1_high_heat_uncovered_phys23': round(float((dj_q1['older'] * (~dj_q1['C_night23_phys'])).sum()), 1),
        'dj_q1_high_heat_cov_phys23_pct': round(float(100 * (dj_q1['older'] * dj_q1['C_night23_phys']).sum() / max(dj_q1['older'].sum(), 1)), 2),
        'dj_q1_prh_high_heat_older': round(float(dj_q1_prh['older'].sum()), 1),
        'dj_q1_prh_high_heat_uncovered_phys23': round(float((dj_q1_prh['older'] * (~dj_q1_prh['C_night23_phys'])).sum()), 1),
        'dj_q1_prh_high_heat_cov_phys23_pct': round(float(100 * (dj_q1_prh['older'] * dj_q1_prh['C_night23_phys']).sum() / max(dj_q1_prh['older'].sum(), 1)), 2),
        'r0_older_total': round(float(o_df.loc[o_df['has_r0'], 'older'].sum()), 1),
        'r0_night23_phys_pct': round(float(100 * (o_df.loc[o_df['has_r0'], 'older'] * o_df.loc[o_df['has_r0'], 'C_night23_phys']).sum() / o_df.loc[o_df['has_r0'], 'older'].sum()), 2),
        'r0_bf23_flat_pct': round(float(100 * (o_df.loc[o_df['has_r0'], 'older'] * o_df.loc[o_df['has_r0'], 'D_route_barrierfree_night23']).sum() / o_df.loc[o_df['has_r0'], 'older'].sum()), 2),
    }
    print("\n  === DOUBLE-JEOPARDY AUDIT ===", json.dumps(dj_summary, indent=2), flush=True)

    # Enhanced 18-District Summary (including Physiological 3D + Step-Free + Mean Hot Nights!)
    d_rows = []
    for dist, g in o_df.groupby('district_model'):
        w = float(g['older'].sum())
        d_rows.append({
            'district': dist, 'older_pop': round(w, 1),
            'straight27_pct': round(100 * (g['older'] * g['A_straight_all27']).sum() / w, 2),
            'day14_flat_pct': round(100 * (g['older'] * g['C_day14']).sum() / w, 2),
            'day14_phys_pct': round(100 * (g['older'] * g['C_day14_phys']).sum() / w, 2),
            'night23_flat_pct': round(100 * (g['older'] * g['C_night23']).sum() / w, 2),
            'night23_phys_pct': round(100 * (g['older'] * g['C_night23_phys']).sum() / w, 2),
            'bf23_flat_pct': round(100 * (g['older'] * g['D_route_barrierfree_night23']).sum() / w, 2),
            'uncovered_phys23': round(float((g['older'] * (~g['C_night23_phys'])).sum()), 1),
            'mean_hot_nights': round(float((g['hot_nights_yr'] * g['older']).sum() / w), 1),
            'prh_older_share_pct': round(float(100 * g.loc[g['is_prh_dom'], 'older'].sum() / w), 1),
        })
    dist_df = pd.DataFrame(d_rows).sort_values('night23_phys_pct', ascending=True)
    dist_df.to_csv(RES / 'district_summary_v2.csv', index=False)
    print("\n  === 18-DISTRICT SUMMARY (Sorted by Nighttime Physiological Coverage) ===")
    print(dist_df[['district', 'older_pop', 'day14_phys_pct', 'night23_phys_pct', 'bf23_flat_pct', 'uncovered_phys23', 'mean_hot_nights']].to_string(index=False), flush=True)

    o_df.to_csv(RES / 'origins_enriched_v2.csv', index=False, encoding='utf-8-sig')
    return o_df, dist_df, strat_df, {'moran_i': moran_i, 'moran_p': moran_p, 'double_jeopardy': dj_summary, 'q_cuts': q_cuts.tolist()}

# =====================================================================
# MODULE D: FOUR-OBJECTIVE OPTIMIZATION & PARETO FRONTIER
# =====================================================================
def run_pareto_optimization(o_df, F, D23, B23, T23_phys):
    print("\n[MODULE D] Running Four-Objective Exact Enumeration & Pareto Frontier...", flush=True)
    night = [i for i, f in enumerate(F) if f['category'] == 'overnight']
    dayonly = [i for i, f in enumerate(F) if f['category'] == 'day_only']
    pool = [i for i, f in enumerate(F) if f['eligible_candidate']]

    W = o_df['older'].to_numpy()
    is_q1 = (o_df['inc_q'] == 'Q1 (Lowest)').to_numpy()
    is_prh = o_df['is_prh_dom'].fillna(False).to_numpy()
    W_q1 = W * is_q1
    W_q1prh = W * (is_q1 & is_prh)

    # Composite Heat-Health Risk Weight using LOOCV-validated summer_tmin_c (excess above 25.0 C baseline)
    tmin_ex = np.maximum(0.1, o_df['summer_tmin_c'].to_numpy() - 25.0)
    tmin_01 = (tmin_ex - tmin_ex.min()) / max(tmin_ex.max() - tmin_ex.min(), 1e-6)
    vuln_mult = 1.0 + 0.5 * is_q1.astype(float) + 0.5 * is_prh.astype(float) + 0.5 * o_df['has_r0'].astype(float).to_numpy()
    risk_raw = W * (0.5 + tmin_01) * vuln_mult
    # Nocturnal heat-excess weighted older population (older * max(0, summer_tmin_c - 25.0))
    W_hnp = W * tmin_ex
    W_q1_hnp = W_q1 * tmin_ex

    # Evaluate ALL 28 extension pairs + 3,081 activation pairs under BOTH Flat 720m AND Physiological 900s + Barrier-Free 720m!
    base_flat = np.min(D23[night], axis=0) <= 720.0
    base_phys = np.min(T23_phys[night], axis=0) <= 900.0
    base_bf = np.min(B23[night], axis=0) <= 720.0

    # Precompute binary coverage matrices for fast vectorized enumeration
    cov_flat = D23 <= 720.0
    cov_phys = T23_phys <= 900.0
    cov_bf = B23 <= 720.0

    all_pairs = []
    for strat, cand_pool in [('extension', dayonly), ('activation', pool)]:
        for a, b in itertools.combinations(cand_pool, 2):
            add_flat = (cov_flat[a] | cov_flat[b]) & (~base_flat)
            add_phys = (cov_phys[a] | cov_phys[b]) & (~base_phys)
            add_bf = (cov_bf[a] | cov_bf[b]) & (~base_bf)
            all_pairs.append({
                'strategy': strat, 'idx_a': a, 'idx_b': b,
                'id_a': F[a]['id'], 'id_b': F[b]['id'],
                'name_a': F[a]['name'], 'name_b': F[b]['name'],
                'dist_a': F[a]['district'], 'dist_b': F[b]['district'],
                'added_older_flat': float(W @ add_flat),
                'added_older_phys': float(W @ add_phys),
                'added_q1_phys': float(W_q1 @ add_phys),
                'added_q1prh_phys': float(W_q1prh @ add_phys),
                'added_q1_flat': float(W_q1 @ add_flat),
                'added_q1prh_flat': float(W_q1prh @ add_flat),
                'added_bf_flat': float(W @ add_bf),
                'added_person_hn_phys': float(W_hnp @ add_phys),
                'added_q1_person_hn_phys': float(W_q1_hnp @ add_phys),
                'added_risk_score_phys': float(risk_raw @ add_phys),
            })
    pdf = pd.DataFrame(all_pairs)
    pdf.to_csv(RES / 'pareto_all_pairs.csv', index=False, encoding='utf-8-sig')

    # Identify winners for each objective under BOTH physiological (primary v2) and flat (benchmark comparison)
    winners = {}
    for strat in ['extension', 'activation']:
        sub = pdf[pdf['strategy'] == strat]
        winners[strat] = {}
        for obj_key, col in [
            ('max_total_phys', 'added_older_phys'),
            ('max_total_flat', 'added_older_flat'),
            ('max_q1prh_phys', 'added_q1prh_phys'),
            ('max_q1_person_hn_phys', 'added_q1_person_hn_phys'),
            ('max_risk_score_phys', 'added_risk_score_phys'),
            ('max_bf_flat', 'added_bf_flat'),
        ]:
            best = sub.sort_values([col, 'added_older_phys'], ascending=False).iloc[0]
            winners[strat][obj_key] = best.to_dict()

    print("\n  === FOUR-OBJECTIVE OPTIMAL PAIRS (PHYSIOLOGICAL 3D NIGHTTIME 23:00) ===")
    for strat in ['extension', 'activation']:
        print(f"  -- {strat.upper()} --")
        for k, row in winners[strat].items():
            print(f"    {k:22s}: {row['id_a']} {row['name_a']} ({row['dist_a']}) + {row['id_b']} {row['name_b']} ({row['dist_b']}) | "
                  f"PhysTot=+{row['added_older_phys']:,.0f}, FlatTot=+{row['added_older_flat']:,.0f}, "
                  f"Q1-PRH=+{row['added_q1prh_phys']:,.0f}, Q1-PHN=+{row['added_q1_person_hn_phys']/1e3:,.1f}k, BF=+{row['added_bf_flat']:,.0f}")

    # Compute exact 2D Pareto frontier for Activation: (added_older_phys vs added_q1prh_phys)
    act = pdf[pdf['strategy'] == 'activation'].sort_values(['added_older_phys', 'added_q1prh_phys'], ascending=[False, False]).reset_index(drop=True)
    pareto_rows = []
    max_y = -1.0
    for _, r in act.iterrows():
        if r['added_q1prh_phys'] > max_y:
            pareto_rows.append(r.to_dict())
            max_y = r['added_q1prh_phys']
    pareto_df = pd.DataFrame(pareto_rows)
    pareto_df.to_csv(RES / 'pareto_frontier_activation.csv', index=False)
    print(f"\n  Exact Pareto Frontier (Efficiency vs Q1-PRH Equity, Activation): {len(pareto_df)} non-dominated pairs")
    print(pareto_df[['id_a', 'name_a', 'id_b', 'name_b', 'added_older_phys', 'added_q1prh_phys', 'added_bf_flat']].to_string(index=False), flush=True)

    # Also compute greedy marginal returns curve (adding 1 to 10 sites from activation pool vs 1 to 8 extensions)
    marginal = []
    for strat, cand_pool, kmax in [('extension', dayonly, 8), ('activation', pool, 10)]:
        cur_cov = base_phys.copy()
        chosen = []
        rem = list(cand_pool)
        for step in range(1, kmax + 1):
            best_c = max(rem, key=lambda c: (float(W @ (cov_phys[c] & (~cur_cov))), -c))
            gain = float(W @ (cov_phys[best_c] & (~cur_cov)))
            cur_cov |= cov_phys[best_c]
            chosen.append(best_c)
            rem.remove(best_c)
            marginal.append({
                'strategy': strat, 'k_added': step, 'added_id': F[best_c]['id'], 'added_name': F[best_c]['name'],
                'district': F[best_c]['district'], 'marginal_older_phys': round(gain, 1),
                'cum_older_phys': round(float(W @ cur_cov), 1),
                'cum_pct_phys': round(float(100 * (W @ cur_cov) / W.sum()), 2),
            })
    pd.DataFrame(marginal).to_csv(RES / 'marginal_expansion_curve.csv', index=False)
    print("\n  === MARGINAL RETURNS CURVE (Activation Top 6, Physiological 23:00) ===")
    print(pd.DataFrame(marginal)[pd.DataFrame(marginal)['strategy'] == 'activation'].head(6).to_string(index=False), flush=True)
    return winners, pareto_df, marginal

def main():
    t0 = time.time()
    E = np.load(ORIG_DATA / 'network_edges.npz')
    F = json.loads((ORIG_DATA / 'facility_registry.json').read_text('utf-8'))
    O = json.loads((ORIG_DATA / 'origins.json').read_text('utf-8'))
    L = json.loads((ORIG_DATA / 'lsug_attributes.json').read_text('utf-8'))
    S = json.loads((ORIG_DATA / 'network_snaps.json').read_text('utf-8'))
    R_orig = pd.read_csv(ORIG_RES / 'origin_results.csv')
    D14 = np.load(ORIG_RES / 'distance_14_ordinary.npz')['origin']
    D23 = np.load(ORIG_RES / 'distance_23_ordinary.npz')['origin']
    B14 = np.load(ORIG_RES / 'distance_14_bf.npz')['origin']
    B23 = np.load(ORIG_RES / 'distance_23_bf.npz')['origin']
    L23_flat = np.load(ORIG_RES / 'distance_23_ordinary.npz')['lsug']
    L23_bf_flat = np.load(ORIG_RES / 'distance_23_bf.npz')['lsug']
    V = np.load(ORIG_RES / 'euclidean_distances.npz')['distance']

    active = [i for i, f in enumerate(F) if f['category'] != 'candidate']
    night = [i for i, f in enumerate(F) if f['category'] == 'overnight']
    W = np.array([o['older'] for o in O])
    P = np.array([o['population'] for o in O])

    # Run all 4 modules
    o_heat, l_heat, heat_qa = build_heat_hazard(O, L, S)
    T14_phys, L14_phys, T23_phys, L23_phys, T23_bf_phys, L23_bf_phys, route_audit, phys_sens = build_physiological_3d(E, F, O, L, S)
    o_df, dist_df, strat_df, eco_meta = run_ecological_models(
        O, L, F, R_orig, o_heat, l_heat, D14, D23, B14, B23, T14_phys, T23_phys, T23_bf_phys, L23_flat, L23_phys, L23_bf_flat
    )
    winners, pareto_df, marginal = run_pareto_optimization(o_df, F, D23, B23, T23_phys)

    # Master Cascade Summary Table + Hard Integrity Assertions
    def summ(mask, label, n_sites):
        return {
            'stage': label, 'n_sites': n_sites,
            'older_covered': round(float(W @ mask), 1),
            'older_pct': round(float(100.0 * (W @ mask) / W.sum()), 2),
            'older_uncovered': round(float(W @ (~mask)), 1),
            'all_pop_pct': round(float(100.0 * (P @ mask) / P.sum()), 2),
        }

    m_s1 = np.min(V[active], axis=0) <= 720.0
    m_s2 = np.min(D14[active], axis=0) <= 720.0
    m_s3 = np.min(T14_phys[active], axis=0) <= 900.0
    m_s4_flat = np.min(D23[night], axis=0) <= 720.0
    m_s4_phys = np.min(T23_phys[night], axis=0) <= 900.0
    m_s5_bf = np.min(B23[night], axis=0) <= 720.0
    m_s5_bf_phys = np.min(T23_bf_phys[night], axis=0) <= 900.0
    # Decomposition at 23:00 physiological: all 27 open on 23:00 network
    m_27_23_phys = np.min(T23_phys[active], axis=0) <= 900.0

    # Strict monotonicity & conservation assertions
    assert abs(W.sum() - 1451444.0) < 1e-4, "Older population conservation failed!"
    assert abs(P.sum() - 7411945.0) < 1e-4, "Total population conservation failed!"
    assert (W @ m_s1) >= (W @ m_s2) >= (W @ m_s3), "Daytime cascade monotonicity violated!"
    assert (W @ m_s2) >= (W @ m_s4_flat) >= (W @ m_s5_bf), "Flat nighttime cascade monotonicity violated!"
    assert (W @ m_s3) >= (W @ m_27_23_phys) >= (W @ m_s4_phys) >= (W @ m_s5_bf_phys), "Physiological nighttime cascade monotonicity violated!"

    cascade = [
        summ(m_s1, 'Stage 1: Straight-line 720 m (all 27 sites)', 27),
        summ(m_s2, 'Stage 2: Flat 3D network 14:00 (0.8 m/s)', 27),
        summ(m_s3, 'Stage 3: Physiological 3D network 14:00 (slope+stair+lift)', 27),
        summ(m_27_23_phys, 'Decomposition: Physiological 3D at 23:00, all 27 open', 27),
        summ(m_s4_flat, 'Reference: Flat 3D network 23:00 (19 overnight sites)', 19),
        summ(m_s4_phys, 'Stage 4: Physiological 3D network 23:00 (19 overnight sites)', 19),
        summ(m_s5_bf, 'Stage 5a: Step-free flat 3D network 23:00 (19 sites)', 19),
        summ(m_s5_bf_phys, 'Stage 5b: Step-free physiological 3D network 23:00 (19 sites)', 19),
    ]
    pd.DataFrame(cascade).to_csv(RES / 'accessibility_cascade.csv', index=False)
    print("\n=== MASTER ACCESSIBILITY CASCADE ===")
    print(pd.DataFrame(cascade)[['stage', 'older_covered', 'older_pct', 'all_pop_pct']].to_string(index=False), flush=True)

    # Micro-case diagnostics (Lam Tin East H067, Tung Chung H023, Lai Kok H072, Cheung Ching H049)
    fid_map = {f['id']: i for i, f in enumerate(F)}
    cases_v2 = {}
    for cid in ['H067', 'H023', 'H072', 'H049', 'H034', 'H010', 'H026', 'H112']:
        fi = fid_map[cid]
        c_euclid = W[V[fi] <= 720.0].sum()
        c_flat14 = W[D14[fi] <= 720.0].sum()
        c_phys14 = W[T14_phys[fi] <= 900.0].sum()
        c_phys23_new = W[(T23_phys[fi] <= 900.0) & (~m_s4_phys)].sum()
        c_q1prh_new = W[(T23_phys[fi] <= 900.0) & (~m_s4_phys) & (o_df['inc_q'] == 'Q1 (Lowest)').values & (o_df['is_prh_dom'].fillna(False).values)].sum()
        cases_v2[cid] = {
            'name': F[fi]['name'], 'district': F[fi]['district'], 'category': F[fi]['category'],
            'address': F[fi]['address'], 'accessible_entrance': F[fi]['accessible_entrance'],
            'accessible_lift': F[fi]['accessible_lift'],
            'euclid_720_older': round(float(c_euclid), 1),
            'flat14_720_older': round(float(c_flat14), 1),
            'phys14_900_older': round(float(c_phys14), 1),
            'standalone_new_phys23': round(float(c_phys23_new), 1),
            'standalone_new_q1prh_phys23': round(float(c_q1prh_new), 1),
        }

    master = {
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'runtime_sec': round(time.time() - t0, 1),
        'assertions_passed': True,
        'cascade': cascade,
        'heat_loocv': heat_qa,
        'route_audit': route_audit,
        'ecological_meta': eco_meta,
        'winners': winners,
        'key_sites': cases_v2,
    }
    (RES / 'master_summary_v2.json').write_text(json.dumps(master, indent=2, ensure_ascii=False), 'utf-8')
    print(f"\nALL ENHANCED ANALYSES COMPLETED & VERIFIED in {time.time()-t0:.1f}s", flush=True)

if __name__ == '__main__':
    main()
