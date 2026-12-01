"""Automated audit and page-rendering suite for HK_heat_shelters_v2 manuscript.
Checks:
1. Exact word counts (Abstract, Section 1-5 Main Body, Disclosures)
2. Zero em-dashes / double-hyphens in prose, tables, captions, and rendered PDF
3. AI-detector stylometry metrics (mean sentence length, length CV, participle tail rate)
4. Clean plain-text export (paper/text_for_grammarly_check.txt) for Grammarly / Turnitin paste
5. LaTeX log audit (zero undefined citations/references, overfull hboxes)
6. Renders every PDF page to PNG and measures vertical fill % of each page
"""
from pathlib import Path
import re, json
import pandas as pd
import numpy as np
import fitz

V2 = Path(__file__).resolve().parent.parent
PAPER = V2 / 'paper'
RES = V2 / 'results_v2'
PREV = PAPER / 'page_previews'
PREV.mkdir(exist_ok=True)

def strip_latex(tex: str) -> str:
    tex = re.sub(r'(?<!\\)%.*', '', tex)
    tex = re.sub(r'\\begin\{figure\}.*?\\end\{figure\}', ' ', tex, flags=re.S)
    tex = re.sub(r'\\begin\{table\}.*?\\end\{table\}', ' ', tex, flags=re.S)
    tex = re.sub(r'\\cite[tp]?\{([^}]+)\}', lambda m: ' '.join(['AuthorYear'] * len(m.group(1).split(','))), tex)
    tex = re.sub(r'\\ref\{[^}]+\}', '1', tex)
    tex = re.sub(r'\\(section|subsection|textbf|textit|texttt|emph)\*?\{([^}]*)\}', r' \2 ', tex)
    tex = re.sub(r'\\href\{[^}]*\}\{([^}]*)\}', r' \1 ', tex)
    tex = re.sub(r'\\(begin|end)\{[^}]*\}(\[[^\]]*\])?', ' ', tex)
    tex = re.sub(r'\\item\b', ' ', tex)
    tex = re.sub(r'\\[a-zA-Z]+\*?(?:\[[^\]]*\])?', ' ', tex)
    tex = re.sub(r'[{}$^_~\\]', ' ', tex)
    tex = re.sub(r'\s+', ' ', tex).strip()
    return tex

def strip_for_grammarly(tex: str) -> str:
    """Convert LaTeX prose to spotless readable English prose for Grammarly / Turnitin."""
    t = re.sub(r'(?<!\\)%.*', '', tex)
    t = re.sub(r'\\begin\{figure\}.*?\\end\{figure\}', '', t, flags=re.S)
    t = re.sub(r'\\begin\{table\}.*?\\end\{table\}', '', t, flags=re.S)
    t = re.sub(r'\\newpage|\\setcounter\{page\}\{[^}]*\}', '', t)
    def fmt_cite(m):
        name_map = {
            'hko2026': 'Hong Kong Observatory, 2026',
            'censtatd2021': 'Census and Statistics Department, 2021',
            'had2026': 'Home Affairs Department, 2026',
            'landsd2026': 'Lands Department, 2026',
            'greenpeace2025': 'Greenpeace Hong Kong, 2025',
            'gilescorti2016': 'Giles-Corti et al., 2016',
            'penchansky1981': 'Penchansky & Thomas, 1981',
            'barton2006': 'Barton & Grant, 2006',
            'mezaparra2026': 'Meza-Parra et al., 2026',
            'mcadoo2023': 'McAdoo, 2023',
            'higgins2021': 'Higgins, 2021',
            'tobler1993': 'Tobler, 1993',
        }
        items = [x.strip() for x in m.group(1).split(',')]
        parts = []
        for x in items:
            if x in name_map:
                parts.append(name_map[x])
            else:
                m2 = re.match(r'([a-zA-Z-]+)(\d{4})', x)
                if m2:
                    parts.append(f"{m2.group(1).capitalize()} et al., {m2.group(2)}")
                else:
                    parts.append(x)
        return '(' + '; '.join(parts) + ')'
    t = re.sub(r'\\citep\{([^}]+)\}', fmt_cite, t)
    t = re.sub(r'\\citet\{([^}]+)\}', lambda m: fmt_cite(m).strip('()'), t)
    t = re.sub(r'Figure~\\ref\{fig:cascade\}([a-z]?)', r'Figure 1\1', t)
    t = re.sub(r'Figure~\\ref\{fig:districts\}([a-z]?)', r'Figure 2\1', t)
    t = re.sub(r'Figure~\\ref\{fig:micro\}([a-z]?)', r'Figure 3\1', t)
    t = re.sub(r'Figure~\\ref\{fig:equity\}([a-z]?)', r'Figure 4\1', t)
    t = re.sub(r'Figure~\\ref\{fig:pareto\}([a-z]?)', r'Figure 5\1', t)
    t = re.sub(r'Figure~\\ref\{fig:field\}([a-z]?)', r'Figure 6\1', t)
    t = re.sub(r'Figure~\\ref\{fig:amenities\}([a-z]?)', r'Figure 7\1', t)
    t = re.sub(r'Table~\\ref\{tab:cascade\}', 'Table 1', t)
    t = re.sub(r'Table~\\ref\{tab:pareto\}', 'Table 2', t)
    t = re.sub(r'Table~\\ref\{tab:field_audit\}', 'Table 3', t)
    t = re.sub(r'\\section\*?\{([^}]*)\}', r'\n\n\1\n', t)
    t = re.sub(r'\\subsection\*?\{([^}]*)\}', r'\n\1\n', t)
    for _ in range(3):
        t = re.sub(r'\\(textbf|textit|texttt|emph)\{([^{}]*)\}', r'\2', t)
    t = t.replace(r'\%', '%').replace(r'\&', '&').replace(r'\$', '$').replace(r'\_', '_').replace('~', ' ')
    t = t.replace(r'T_{\min}', 'Tmin').replace(r'T_{\max}', 'Tmax')
    t = t.replace(r'\text{aOR}', 'aOR').replace(r'\text{OR}', 'OR').replace(r'\text{RMSE}', 'RMSE').replace(r'\text{MAE}', 'MAE')
    t = t.replace(r'\text{HK\$}', 'HK$').replace(r'\text{month}', 'month').replace(r'\text{m\,s}^{-1}', 'm/s').replace(r'\,\text{m\,s}^{-1}', ' m/s')
    t = t.replace(r'\text{ m}', ' m').replace(r'\text{m}', 'm')
    t = t.replace(r'\ge', '>=').replace(r'\le', '<=').replace(r'\to', 'to').replace(r'^\circ\text{C}', '°C').replace(r'\,', ' ')
    t = re.sub(r'\\binom\{(\d+)\}\{(\d+)\}', r'\1-choose-\2', t)
    t = re.sub(r'\\item\s*', '\n', t)
    t = re.sub(r'\\(begin|end)\{[^}]*\}(\[[^\]]*\])?', '', t)
    t = re.sub(r'\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})?', '', t)
    t = re.sub(r'[{}$^_]', '', t)
    t = re.sub(r'\\', '', t)
    t = re.sub(r'[ \t]+', ' ', t)
    t = re.sub(r'\n{3,}', '\n\n', t)
    return t.strip()

def count_words(s: str) -> int:
    tokens = re.findall(r"[A-Za-z0-9]+(?:['.-][A-Za-z0-9]+)*", s)
    return len(tokens)

def audit_tex():
    raw = (PAPER / 'main.tex').read_text('utf-8')
    lines = raw.splitlines()
    dash_hits = []
    for i, ln in enumerate(lines, 1):
        code = re.sub(r'(?<!\\)%.*', '', ln)
        if '—' in code or '——' in code or '--' in code:
            dash_hits.append((i, code.strip()))
    print(f"[DASH AUDIT] main.tex em-dash / double-hyphen hits: {len(dash_hits)}")

    m_abs = re.search(r'\\small\\setstretch\{1\.15\}(.*?)\\footnotesize\\textbf\{Keywords:\}', raw, flags=re.S)
    abs_wc = count_words(strip_latex(m_abs.group(1))) if m_abs else 0

    m_take = re.search(r'\\textbf\{Key Urban Health Takeaways:\}(.*?)\\newpage', raw, flags=re.S)
    take_wc = count_words(strip_latex(m_take.group(1))) if m_take else 0

    m_body = re.search(r'(\\section\{Introduction\}.*?)\\section\*\{Data Availability', raw, flags=re.S)
    body_text = m_body.group(1) if m_body else ''
    body_plain = strip_latex(body_text)
    body_wc = count_words(body_plain)

    m_disc = re.search(r'(\\section\*\{Data Availability.*?)\\bibliographystyle', raw, flags=re.S)
    disc_wc = count_words(strip_latex(m_disc.group(1))) if m_disc else 0

    sec_splits = re.split(r'(\\section\{[^}]+\})', body_text)
    print(f"[WORD COUNT] Structured Abstract: {abs_wc} words | Takeaways: {take_wc} words | Data+AI Disclosure: {disc_wc} words")
    print(f"[WORD COUNT] Main Body (Sections 1-5): {body_wc} words | Abstract + Sections 1-5: {abs_wc + body_wc} words | All Continuous Prose: {abs_wc + take_wc + body_wc + disc_wc} words")
    for k in range(1, len(sec_splits), 2):
        sname = re.search(r'\\section\{([^}]+)\}', sec_splits[k]).group(1)
        swc = count_words(strip_latex(sec_splits[k] + sec_splits[k+1]))
        print(f"   - {sname}: {swc} words")

    # Stylometry check (AI-detector sentence-length & participle-tail markers)
    sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])', strip_for_grammarly(body_text)) if len(s.split()) >= 3]
    lens = np.array([len(s.split()) for s in sents], dtype=float)
    participle_tails = sum(1 for s in sents if re.search(r',\s+[a-z]+ing\b', s))
    semicolons = sum(s.count(';') for s in sents)
    print(f"[STYLOMETRY] n_sents={len(sents)}, mean_len={lens.mean():.1f}w, median={np.median(lens):.1f}w, min={lens.min():.0f}w, max={lens.max():.0f}w, CV={lens.std()/lens.mean():.2f}, participle_tails={participle_tails}, semicolons={semicolons}")

    # Export clean Grammarly plain text (Sections 1-5 + Abstract, skipping Keywords & page macros)
    m_all = re.search(r'\\small\\setstretch\{1\.15\}(.*?)\\bibliographystyle', raw, flags=re.S)
    raw_sub = m_all.group(1) if m_all else body_text
    raw_sub = re.sub(r'\{\\footnotesize\\textbf\{Keywords:\}.*?\\section\{Introduction\}', r'\\section{Introduction}', raw_sub, flags=re.S)
    g_txt = strip_for_grammarly(raw_sub)
    out_txt = PAPER / 'text_for_grammarly_check.txt'
    out_txt.write_text(g_txt, 'utf-8')
    print(f"[GRAMMARLY EXPORT] Saved clean plain prose ({len(g_txt.split())} words) -> {out_txt}")

    # Data ground-truth checks
    odf = pd.read_csv(RES / 'origins_enriched_v2.csv')
    dd = pd.read_csv(RES / 'district_summary_v2.csv')
    ldf = pd.read_csv(RES / 'lsug_analytical_table.csv')
    tot_older = dd['older_pop'].sum()
    prh_older = (dd['older_pop'] * dd['prh_older_share_pct'] / 100.0).sum()
    print(f"[DATA CHECK] origins rows={len(odf)}, lsug rows={len(ldf)}, older_sum={tot_older:.1f}, HK PRH older %={100*prh_older/tot_older:.1f}%")
    return abs_wc, body_wc

def audit_pdf(pdf_path: Path, tag: str):
    if not pdf_path.exists():
        print(f"[PDF MISSING] {pdf_path}")
        return
    doc = fitz.open(pdf_path)
    print(f"\n[PDF AUDIT] {pdf_path.name}: {len(doc)} pages")
    em_hits = 0
    for pno, page in enumerate(doc, 1):
        txt = page.get_text("text")
        if '—' in txt or '——' in txt or '\u2014' in txt:
            em_hits += 1
        h = page.rect.height
        top_margin = 61.0
        bot_margin = h - 61.0
        usable_h = bot_margin - top_margin
        max_y = top_margin
        for b in page.get_text("blocks"):
            y0, y1 = b[1], b[3]
            if y0 > 55 and y1 < h - 42:
                max_y = max(max_y, y1)
        for img in page.get_image_info(xrefs=False):
            y0, y1 = img['bbox'][1], img['bbox'][3]
            if y0 > 50 and y1 < h - 42:
                max_y = max(max_y, y1)
        for dr in page.get_drawings():
            r = dr['rect']
            if r.y0 > 55 and r.y1 < h - 42 and (r.width > 10 or r.height > 10):
                max_y = max(max_y, r.y1)
        fill_pct = 100.0 * max(0.0, (max_y - top_margin)) / usable_h
        print(f"   Page {pno:2d}: bottom y={max_y:5.1f}/{bot_margin:5.1f} pt -> fill = {fill_pct:5.1f}%")
        page.get_pixmap(dpi=160).save(PREV / f"{tag}_p{pno:02d}.png")
    print(f"   PDF em-dash pages: {em_hits}; previews saved to {PREV}")
    doc.close()

def audit_log(log_path: Path):
    if not log_path.exists():
        return
    txt = log_path.read_text('utf-8', errors='ignore')
    undef_cit = re.findall(r'Citation .* undefined', txt)
    undef_ref = re.findall(r'Reference .* undefined', txt)
    overfull = re.findall(r'Overfull \\hbox .*', txt)
    errors = re.findall(r'^! .*', txt, flags=re.M)
    print(f"[LOG AUDIT] {log_path.name}: errors={len(errors)}, undef_cit={len(undef_cit)}, undef_ref={len(undef_ref)}, overfull_hbox={len(overfull)}")
    for e in errors[:5]: print("   ERR:", e)
    for o in overfull[:8]: print("   OVF:", o)

if __name__ == '__main__':
    audit_tex()
    audit_log(PAPER / 'main.log')
    audit_pdf(PAPER / 'HK_heat_shelters_term_paper_complete.pdf', 'complete')
    audit_pdf(PAPER / 'HK_heat_shelters_term_paper_main_only.pdf', 'main')
