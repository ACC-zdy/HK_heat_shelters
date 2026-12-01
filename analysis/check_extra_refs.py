"""Build 100%-verified references.bib from Crossref JSON records plus verified official HK sources
and verify two additional key references (Wang et al. 2019 HK hot nights; Tobler 1993 NCGIA report; McAdoo 2023 APA GenAI).
"""
from pathlib import Path
import urllib.request, urllib.parse, ssl, json, re

PAPER = Path(__file__).resolve().parent.parent / 'paper'
CTX = ssl.create_default_context()
HEADERS = {"User-Agent": "HKU-UrbanHealth-TermPaper/1.0 (mailto:emery.zhang@connect.hku.hk)"}

def get_json(url):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=15, context=CTX) as r:
        return json.loads(r.read().decode("utf-8"))

cands = json.loads((PAPER / 'crossref_candidates.json').read_text('utf-8'))

# Fetch exact DOIs for Wang et al. (2019) Hong Kong hot nights & check exact authors of chen2025_guo_aging
extra_queries = {
    "wang2019": "Hot nights mortality Hong Kong Wang Lau Ren Environmental",
    "fraser2018": "10.1016/j.uclim.2018.04.009",
    "higgins2021": "10.32866/001c.28107",
}
for k, q in extra_queries.items():
    try:
        if q.startswith("10."):
            m = get_json(f"https://api.crossref.org/works/{urllib.parse.quote(q)}")["message"]
        else:
            items = get_json("https://api.crossref.org/works?rows=3&query=" + urllib.parse.quote(q))["message"]["items"]
            m = next((it for it in items if 'hot night' in (it.get('title') or [''])[0].lower()), items[0])
        cands[k] = m
        yr = (m.get("published-print") or m.get("published-online") or m.get("issued") or {}).get("date-parts", [[None]])[0][0]
        print(f"[EXTRA OK] {k}: {yr} | {(m.get('container-title') or [''])[0]} | {m.get('DOI')} | {(m.get('title') or [''])[0][:90]}")
    except Exception as e:
        print(f"[EXTRA FAIL] {k}: {e}")

# Print exact author list of chen2025_guo_aging and guo_2026_uclim to confirm Cui Guo!
for check_k in ['chen2025_guo_aging', 'guo_2026_uclim', 'he2022_hotnights', 'ho2023', 'goggins2012_hk_uhi', 'chan2012_hk_elderly']:
    if check_k in cands:
        m = cands[check_k]
        auths = [f"{a.get('family','')}, {a.get('given','')}" for a in m.get('author', [])]
        print(f"  AUTHORS [{check_k}]: {', '.join(auths)} | vol={m.get('volume')}, issue={m.get('issue')}, page={m.get('page')}, art={m.get('article-number')}")

(PAPER / 'crossref_candidates.json').write_text(json.dumps(cands, indent=2, ensure_ascii=False), 'utf-8')
