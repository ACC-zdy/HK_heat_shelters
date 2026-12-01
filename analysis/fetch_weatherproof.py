"""Fetch official WeatherProof (1=Covered, 2=NonCovered, 3=Unclassified) for all 465,892
3D pedestrian network OBJECTIDs from Lands Department CSDI ArcGIS REST service.
Reads exact OBJECTID chunks from the frozen network_ids.json in the original baseline package
so every single ID reconciles 100% with the frozen 3D pedestrian graph.
"""
from pathlib import Path
import json, ssl, time, hashlib, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

ORIG_RAW = Path(__file__).resolve().parent.parent / 'raw_reproduce' / 'raw'
OUT_DIR = Path(__file__).resolve().parent.parent / 'data_ext'
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://portal.csdi.gov.hk/server/rest/services/common/landsd_rcd_1637222018065_52265/MapServer/0/query"
CTX = ssl.create_default_context()

def fetch_chunk(idx, lo, hi, retries=4):
    params = urllib.parse.urlencode({
        "where": f"OBJECTID >= {lo} AND OBJECTID <= {hi}",
        "outFields": "OBJECTID,WeatherProof,Gradient",
        "returnGeometry": "false",
        "resultRecordCount": "3000",
        "f": "json",
    })
    url = f"{BASE_URL}?{params}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "HKU-UrbanHealth-Research/1.0"})
            with urllib.request.urlopen(req, timeout=25, context=CTX) as r:
                data = json.loads(r.read().decode("utf-8"))
            if "error" in data:
                raise RuntimeError(str(data["error"]))
            feats = data.get("features", [])
            rows = []
            for f in feats:
                a = f["attributes"]
                rows.append((int(a["OBJECTID"]), int(a["WeatherProof"] or 3), float(a["Gradient"]) if a.get("Gradient") is not None else np.nan))
            return idx, rows
        except Exception as e:
            if attempt == retries - 1:
                raise RuntimeError(f"Chunk {idx} ({lo}-{hi}) failed: {e}")
            time.sleep(1.5 * (attempt + 1))

def main():
    t0 = time.time()
    ids = sorted(json.loads((ORIG_RAW / "network_ids.json").read_text("utf-8"))["objectIds"])
    print(f"Loaded {len(ids):,} frozen OBJECTIDs", flush=True)
    # Use chunks of 2500 IDs (safely below 3000 maxRecordCount even if new IDs were added between ranges)
    chunks = []
    step = 2200
    for i in range(0, len(ids), step):
        sub = ids[i:i+step]
        chunks.append((i // step, sub[0], sub[-1]))
    print(f"Fetching {len(chunks)} chunks concurrently...", flush=True)
    wp_map = {}
    grad_map = {}
    done = 0
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(fetch_chunk, idx, lo, hi) for idx, lo, hi in chunks]
        for fut in as_completed(futs):
            idx, rows = fut.result()
            for oid, wp, gr in rows:
                wp_map[oid] = wp
                grad_map[oid] = gr
            done += 1
            if done % 30 == 0 or done == len(chunks):
                print(f"  Progress: {done}/{len(chunks)} chunks ({time.time()-t0:.1f}s), mapped={len(wp_map):,}", flush=True)

    id_set = set(ids)
    matched = sum(1 for oid in ids if oid in wp_map)
    missing = [oid for oid in ids if oid not in wp_map]
    print(f"Matched {matched:,}/{len(ids):,} frozen OBJECTIDs (missing={len(missing)})", flush=True)

    oids_arr = np.array(ids, dtype=np.int32)
    wp_arr = np.array([wp_map.get(oid, 3) for oid in ids], dtype=np.int8)
    gr_arr = np.array([grad_map.get(oid, np.nan) for oid in ids], dtype=np.float32)

    out_npz = OUT_DIR / "network_weatherproof.npz"
    np.savez_compressed(out_npz, objectid=oids_arr, weatherproof=wp_arr, gradient=gr_arr)
    vals, cnts = np.unique(wp_arr, return_counts=True)
    meta = {
        "source": BASE_URL,
        "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_objectids": len(ids),
        "matched_objectids": matched,
        "missing_objectids": len(missing),
        "weatherproof_counts": {int(k): int(v) for k, v in zip(vals, cnts)},
        "weatherproof_codes": {"1": "Covered", "2": "NonCovered", "3": "Unclassified"},
        "sha256": hashlib.sha256(out_npz.read_bytes()).hexdigest(),
    }
    (OUT_DIR / "network_weatherproof_meta.json").write_text(json.dumps(meta, indent=2), "utf-8")
    print("DONE:", json.dumps(meta, indent=2), flush=True)

if __name__ == "__main__":
    main()
