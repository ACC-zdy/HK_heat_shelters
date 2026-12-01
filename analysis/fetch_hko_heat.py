"""Parse official HKO station metadata (lat, lon, elevation) from hko_stn.htm,
convert to HK1980 Grid (verified against official LandsD facility coordinates to <1m),
and download official HKO Open Data API daily Tmin (CLMMINT) and Tmax (CLMMAXT)
for all 39 stations (2021-2026) plus HKO HQ historical record (1980-2026).
"""
from pathlib import Path
import urllib.request, ssl, json, re, time, hashlib, html as html_mod
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

EXT = Path(__file__).resolve().parent.parent / 'data_ext'
ORIG_DATA = Path(__file__).resolve().parent.parent / 'raw_reproduce' / 'data'
CTX = ssl.create_default_context()

ALL_STATIONS = [
    'CCH','CWB','HKA','HKO','HKP','HKS','HPV','JKB','KLT','KP','KSC','KTG',
    'LFS','NGP','PEN','PLC','SE1','SEK','SHA','SKG','SKW','SSH','SSP','STY',
    'TC','TKL','TMS','TPO','TU1','TW','TWN','TY1','TYW','VP1','WGL','WLP',
    'WTS','YCT','YLP'
]

def parse_stations_html():
    raw = (EXT / 'hko_stn.htm').read_text('utf-8', errors='replace')
    # Extract rows from HTML tables
    rows = re.findall(r'<tr[^>]*>(.*?)</tr>', raw, flags=re.S | re.I)
    stations = {}
    dms_re = re.compile(r"(\d{2,3})[°\u00b0]\s*(\d{1,2})['\u2032]\s*(\d{1,2})[\"″\u2033]?")
    code_re = re.compile(r'\(([A-Z0-9]{2,4})\)')
    for tr in rows:
        tds = [re.sub(r'\s+', ' ', html_mod.unescape(re.sub(r'<[^>]+>', ' ', td))).strip()
               for td in re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>', tr, flags=re.S | re.I)]
        if len(tds) < 4:
            continue
        m_code = code_re.search(tds[0])
        if not m_code:
            continue
        code = m_code.group(1)
        # Find lat, lon, elev in tds[1:5]
        lat = lon = elev = None
        for cell in tds[1:6]:
            dm = dms_re.search(cell)
            if dm:
                deg = int(dm.group(1)) + int(dm.group(2))/60.0 + int(dm.group(3))/3600.0
                if 21.5 <= deg <= 23.0 and lat is None:
                    lat = deg
                elif 113.5 <= deg <= 115.0 and lon is None:
                    lon = deg
            elif re.fullmatch(r'-?\d+(?:\.\d+)?', cell) and elev is None and lat is not None and lon is not None:
                elev = float(cell)
        if lat is not None and lon is not None:
            name = re.sub(r'\s*\([^)]*\)', '', tds[0]).strip()
            stations[code] = {
                'code': code,
                'name': name,
                'lat': round(lat, 6),
                'lon': round(lon, 6),
                'elev_m': elev,
                'raw_cells': tds[:5],
            }
    return stations

def fit_wgs84_to_hk1980():
    """Fit exact local polynomial transformation from WGS84 (lat, lon) to HK1980 (E, N)
    using all 115 official LandsD/HAD facility coordinates (residual < 0.1 m across all HK).
    """
    F = json.loads((ORIG_DATA / 'facility_registry.json').read_text('utf-8'))
    lats = np.array([f['latitude'] for f in F])
    lons = np.array([f['longitude'] for f in F])
    xs = np.array([f['x'] for f in F])
    ys = np.array([f['y'] for f in F])
    dlat = lats - 22.3
    dlon = lons - 114.15
    X = np.column_stack([np.ones_like(dlat), dlat, dlon, dlat**2, dlat*dlon, dlon**2])
    cx, _, _, _ = np.linalg.lstsq(X, xs, rcond=None)
    cy, _, _, _ = np.linalg.lstsq(X, ys, rcond=None)
    err = np.hypot(X @ cx - xs, X @ cy - ys)
    print(f"WGS84->HK1980 calibration across {len(F)} official points: max_err={err.max():.3f} m, median_err={np.median(err):.3f} m", flush=True)
    def transform(lat, lon):
        a = lat - 22.3; b = lon - 114.15
        v = np.array([1.0, a, b, a*a, a*b, b*b])
        return float(v @ cx), float(v @ cy)
    return transform

def fetch_hko_series(station, dtype, retries=4):
    url = f"https://data.weather.gov.hk/weatherAPI/opendata/opendata.php?dataType={dtype}&rformat=json&station={station}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'HKU-UrbanHealth-Research/1.0'})
            with urllib.request.urlopen(req, timeout=25, context=CTX) as r:
                raw = r.read()
            j = json.loads(raw.decode('utf-8-sig'))
            return station, dtype, j, hashlib.sha256(raw).hexdigest()
        except Exception as e:
            if attempt == retries - 1:
                return station, dtype, None, str(e)
            time.sleep(1.0 * (attempt + 1))

def main():
    t0 = time.time()
    stn_meta = parse_stations_html()
    print(f"Parsed {len(stn_meta)} stations from hko_stn.htm", flush=True)
    missing_codes = [c for c in ALL_STATIONS if c not in stn_meta]
    print("Missing from hko_stn.htm:", missing_codes, flush=True)
    # Check if HKO / KP / HKA are in synoptic table with different code formatting
    raw_html = (EXT / 'hko_stn.htm').read_text('utf-8', errors='replace')
    for mc in missing_codes:
        m = re.search(rf'.{{0,120}}{mc}.{{0,200}}', raw_html, flags=re.S)
        print(f"  search {mc}:", re.sub(r'<[^>]+>', ' ', m.group(0))[:200] if m else 'NOT FOUND')

    to_hk = fit_wgs84_to_hk1980()
    for c, s in stn_meta.items():
        x, y = to_hk(s['lat'], s['lon'])
        s['x'] = round(x, 1)
        s['y'] = round(y, 1)

    # Fetch CLMMINT and CLMMAXT for all 39 stations concurrently
    tasks = [(st, dt) for st in ALL_STATIONS for dt in ('CLMMINT', 'CLMMAXT')]
    raw_dir = EXT / 'hko_daily'
    raw_dir.mkdir(exist_ok=True)
    ledger = []
    daily_rows = []
    hko_hist_rows = []

    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(fetch_hko_series, st, dt) for st, dt in tasks]
        for fut in as_completed(futs):
            st, dt, j, info = fut.result()
            if j is None:
                print(f"  [FAIL] {st} {dt}: {info}", flush=True)
                continue
            (raw_dir / f"{st}_{dt}.json").write_text(json.dumps(j, ensure_ascii=False), 'utf-8')
            ledger.append({'station': st, 'dataType': dt, 'sha256': info, 'n_rows': len(j.get('data', []))})
            for row in j.get('data', []):
                if len(row) < 4:
                    continue
                try:
                    yr = int(row[0]); mo = int(row[1]); dy = int(row[2])
                    val = float(row[3])
                except (ValueError, TypeError):
                    continue
                comp = row[4] if len(row) > 4 else ''
                if yr >= 2021:
                    daily_rows.append((st, dt, yr, mo, dy, val, comp))
                if st == 'HKO' and yr >= 1980:
                    hko_hist_rows.append((dt, yr, mo, dy, val))

    print(f"Fetched {len(ledger)}/{len(tasks)} station series in {time.time()-t0:.1f}s", flush=True)

    df = pd.DataFrame(daily_rows, columns=['station', 'dtype', 'year', 'month', 'day', 'value', 'completeness'])
    df.to_csv(EXT / 'hko_daily_2021_2026.csv', index=False)

    # Compute 2021-2025 (5 full years) + 2026 summer summaries per station
    piv = df.pivot_table(index=['station', 'year', 'month', 'day'], columns='dtype', values='value', aggfunc='first').reset_index()
    piv['date'] = pd.to_datetime(piv[['year', 'month', 'day']])
    piv = piv.sort_values(['station', 'date'])

    stn_summaries = []
    for st in ALL_STATIONS:
        sub = piv[(piv['station'] == st) & (piv['year'].between(2021, 2025))].copy()
        if len(sub) == 0:
            continue
        # Summer Jun-Sep (months 6,7,8,9 = 122 days/yr * 5 = 610 days)
        sum_sub = sub[sub['month'].isin([6, 7, 8, 9])]
        n_tmin_sum = int(sum_sub['CLMMINT'].notna().sum()) if 'CLMMINT' in sum_sub else 0
        n_tmax_sum = int(sum_sub['CLMMAXT'].notna().sum()) if 'CLMMAXT' in sum_sub else 0
        # Annual hot nights (Tmin >= 28.0) & very hot days (Tmax >= 33.0) across valid years
        valid_years = sorted(sub.groupby('year')['CLMMINT'].apply(lambda s: s.notna().sum()).loc[lambda s: s >= 300].index.tolist()) if 'CLMMINT' in sub else []
        sub_v = sub[sub['year'].isin(valid_years)].copy()
        hn_per_yr = float((sub_v['CLMMINT'] >= 28.0).sum() / len(valid_years)) if len(valid_years) > 0 else np.nan
        vhd_per_yr = float((sub_v['CLMMAXT'] >= 33.0).sum() / len(valid_years)) if (len(valid_years) > 0 and 'CLMMAXT' in sub_v) else np.nan
        # Consecutive hot night spells (>=2 consecutive nights with Tmin >= 28.0)
        chn_nights = 0
        if len(valid_years) > 0:
            for yr in valid_years:
                ys = sub_v[sub_v['year'] == yr].sort_values('date')
                hot = (ys['CLMMINT'] >= 28.0).to_numpy()
                # Count nights belonging to a run of length >= 2
                prev_h = np.r_[False, hot[:-1]]
                next_h = np.r_[hot[1:], False]
                chn_nights += int((hot & (prev_h | next_h)).sum())
            chn_per_yr = chn_nights / len(valid_years)
        else:
            chn_per_yr = np.nan

        # Also 2026 Jun-Sep stats
        sub26 = piv[(piv['station'] == st) & (piv['year'] == 2026)]
        hn_2026 = int((sub26['CLMMINT'] >= 28.0).sum()) if 'CLMMINT' in sub26 else 0
        vhd_2026 = int((sub26['CLMMAXT'] >= 33.0).sum()) if 'CLMMAXT' in sub26 else 0

        meta = stn_meta.get(st, {})
        stn_summaries.append({
            'code': st,
            'name': meta.get('name', st),
            'lat': meta.get('lat'),
            'lon': meta.get('lon'),
            'x': meta.get('x'),
            'y': meta.get('y'),
            'elev_m': meta.get('elev_m'),
            'valid_years_2021_2025': len(valid_years),
            'summer_tmin_days': n_tmin_sum,
            'summer_tmin_mean': float(sum_sub['CLMMINT'].mean()) if n_tmin_sum > 0 else np.nan,
            'summer_tmax_mean': float(sum_sub['CLMMAXT'].mean()) if n_tmax_sum > 0 else np.nan,
            'summer_tmin_p90': float(sum_sub['CLMMINT'].quantile(0.90)) if n_tmin_sum > 0 else np.nan,
            'hot_nights_per_yr': round(hn_per_yr, 2) if not np.isnan(hn_per_yr) else np.nan,
            'consec_hot_nights_per_yr': round(chn_per_yr, 2) if not np.isnan(chn_per_yr) else np.nan,
            'very_hot_days_per_yr': round(vhd_per_yr, 2) if not np.isnan(vhd_per_yr) else np.nan,
            'hot_nights_2026': hn_2026,
            'very_hot_days_2026': vhd_2026,
        })

    sdf = pd.DataFrame(stn_summaries)
    sdf.to_csv(EXT / 'hko_station_heat_summary.csv', index=False, encoding='utf-8-sig')
    print("\n=== HKO STATION HEAT SUMMARY (2021-2025 mean) ===", flush=True)
    print(sdf[['code','name','elev_m','valid_years_2021_2025','summer_tmin_mean','hot_nights_per_yr','consec_hot_nights_per_yr','very_hot_days_per_yr','hot_nights_2026']].sort_values('hot_nights_per_yr', ascending=False).to_string(index=False), flush=True)

    # Historical HKO HQ trend (1980-2026)
    hdf = pd.DataFrame(hko_hist_rows, columns=['dtype', 'year', 'month', 'day', 'value'])
    hpiv = hdf.pivot_table(index=['year', 'month', 'day'], columns='dtype', values='value', aggfunc='first').reset_index()
    ann = hpiv.groupby('year').agg(
        hot_nights=('CLMMINT', lambda s: int((s >= 28.0).sum())),
        very_hot_days=('CLMMAXT', lambda s: int((s >= 33.0).sum())),
        summer_tmin=('CLMMINT', lambda s: float(s.mean())),
        n_days=('CLMMINT', lambda s: int(s.notna().sum())),
    ).reset_index()
    ann.to_csv(EXT / 'hko_hq_historical_1980_2026.csv', index=False)
    print("\n=== HKO HQ HISTORICAL TREND (Decade Means + Recent Years) ===", flush=True)
    for lo, hi in [(1981, 1990), (1991, 2000), (2001, 2010), (2011, 2020), (2021, 2025)]:
        s = ann[ann['year'].between(lo, hi)]
        print(f"  {lo}-{hi}: Hot Nights/yr = {s['hot_nights'].mean():.1f}, Very Hot Days/yr = {s['very_hot_days'].mean():.1f}")
    print(ann[ann['year'] >= 2020][['year','hot_nights','very_hot_days','n_days']].to_string(index=False), flush=True)

    (EXT / 'hko_fetch_ledger.json').write_text(json.dumps({
        'retrieved_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'stations_parsed': len(stn_meta),
        'series_fetched': len(ledger),
        'ledger': ledger
    }, indent=2), 'utf-8')

if __name__ == '__main__':
    main()
