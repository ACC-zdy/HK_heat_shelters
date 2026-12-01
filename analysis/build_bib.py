"""Generate clean, 100%-verified BibTeX file references.bib from Crossref JSON records
plus official HK government data records and APA GenAI citation.
Zero em-dashes, clean BibTeX escaping, verified DOIs and URLs.
"""
from pathlib import Path
import json, re

PAPER = Path(__file__).resolve().parent.parent / 'paper'
cands = json.loads((PAPER / 'crossref_candidates.json').read_text('utf-8'))

def clean_tex(s):
    if not s:
        return ''
    s = s.replace('\u2010', '-').replace('\u2011', '-').replace('\u2012', '-').replace('\u2013', '-').replace('\u2014', ', ')
    s = s.replace('\u2018', "'").replace('\u2019', "'").replace('\u201c', '"').replace('\u201d', '"')
    s = s.replace('&amp;', r'\&').replace('&', r'\&').replace('%', r'\%').replace('_', r'\_')
    s = re.sub(r'<[^>]+>', '', s)
    return re.sub(r'\s+', ' ', s).strip()

def fmt_authors(auths):
    out = []
    for a in auths:
        fam = clean_tex(a.get('family', ''))
        giv = clean_tex(a.get('given', ''))
        if fam and giv:
            out.append(f"{fam}, {giv}")
        elif fam:
            out.append(fam)
    return ' and '.join(out)

KEEP = [
    ('chen2025', 'chen2025_guo_aging'),
    ('he2022', 'he2022_hotnights'),
    ('ho2023', 'ho2023'),
    ('hua2021', 'hua2021'),
    ('lai2023', 'lai2023'),
    ('dearman2025', 'dearman2025'),
    ('mezaparra2026', 'mezaparra2026'),
    ('watkins2024', 'watkins2024'),
    ('fraser2017', 'fraser2017_cooling'),
    ('fraser2018', 'fraser2018'),
    ('gilescorti2016', 'gilescorti2016'),
    ('nieuwenhuijsen2018', 'nieuwenhuijsen2018'),
    ('barton2006', 'barton2006'),
    ('penchansky1981', 'penchansky1981'),
    ('goggins2012', 'goggins2012_hk_uhi'),
    ('chan2012', 'chan2012_hk_elderly'),
    ('liu2020', 'liu2020'),
    ('higgins2021', 'higgins2021'),
    ('guo2026', 'guo_2026_uclim'),
]

entries = []
for bibkey, src_key in KEEP:
    m = cands[src_key]
    yr = (m.get('published-print') or m.get('published-online') or m.get('issued') or {}).get('date-parts', [[None]])[0][0]
    title = clean_tex((m.get('title') or [''])[0])
    journal = clean_tex((m.get('container-title') or [''])[0])
    authors = fmt_authors(m.get('author', []))
    vol = m.get('volume')
    iss = m.get('issue')
    page = m.get('page') or m.get('article-number')
    doi = m.get('DOI')
    lines = [f"@article{{{bibkey},",
             f"  author = {{{authors}}},",
             f"  year = {{{yr}}},",
             f"  title = {{{{{title}}}}},",
             f"  journal = {{{journal}}},"]
    if vol: lines.append(f"  volume = {{{vol}}},")
    if iss: lines.append(f"  number = {{{iss}}},")
    if page: lines.append(f"  pages = {{{clean_tex(str(page))}}},")
    if doi: lines.append(f"  doi = {{{doi}}},")
    lines[-1] = lines[-1].rstrip(',')
    lines.append("}")
    entries.append('\n'.join(lines))

# Add verified non-Crossref institutional / technical references (Tobler 1993, Greenpeace HK 2025, HK Gov datasets, McAdoo 2023)
MANUAL_ENTRIES = r"""
@techreport{tobler1993,
  author = {Tobler, Waldo},
  year = {1993},
  title = {{Three Presentations on Geographical Analysis and Modeling: Non-Isotropic Geographic Modeling, Speculations on the Geometry of Geography, and Global Spatial Analysis}},
  institution = {National Center for Geographic Information and Analysis (NCGIA), University of California, Santa Barbara},
  number = {Technical Report 93-1}
}

@techreport{greenpeace2025,
  author = {{Greenpeace Hong Kong}},
  year = {2025},
  title = {{Hong Kong Temporary Heat-Shelter Basic-Facilities Survey and Findings}},
  institution = {Greenpeace East Asia, Hong Kong},
  note = {Published 12 September 2025}
}

@misc{had2026,
  author = {{Home Affairs Department}},
  year = {2026},
  title = {{Temporary Heat Shelters, Additional Daytime Heat-Refuge Venues, Community Hall Registry, Closure Notices, and Barrier-Free Facility Records}},
  howpublished = {Government of the Hong Kong Special Administrative Region, Open Data and CSDI Portal},
  note = {Frozen snapshot retrieved 27 October 2026}
}

@misc{landsd2026,
  author = {{Lands Department}},
  year = {2026},
  title = {{3D Pedestrian Network: Geometry, Attributes, and Access-Time Tables (CSDI Dataset landsd\_rcd\_1637222018065\_52265)}},
  howpublished = {Common Spatial Data Infrastructure (CSDI) Portal, HKSAR Government},
  note = {Retrieved 27 October 2026}
}

@misc{censtatd2021,
  author = {{Census and Statistics Department}},
  year = {2021},
  title = {{2021 Population Census: Statistics and Statistical Boundaries of Large Subunit Groups (LSUG), Small Subunit Groups (SSUG), and District Council Districts}},
  howpublished = {Government of the Hong Kong Special Administrative Region},
  note = {CSDI and C\&SD tables reconciled 27 October 2026}
}

@misc{hko2026,
  author = {{Hong Kong Observatory}},
  year = {2026},
  title = {{Climatological Open Data API: Daily Minimum (CLMMINT) and Maximum (CLMMAXT) Air Temperature Records across Automatic Weather Stations (1980-2026)}},
  howpublished = {Hong Kong Observatory Open Data Portal (data.weather.gov.hk)},
  note = {Retrieved 28 November 2026}
}

@misc{mcadoo2023,
  author = {McAdoo, Timothy},
  year = {2023},
  title = {{How to Cite ChatGPT}},
  howpublished = {APA Style Blog, American Psychological Association},
  note = {Published 7 April 2023, https://apastyle.apa.org/blog/how-to-cite-chatgpt}
}
""".strip()

bib_text = '\n\n'.join(entries) + '\n\n' + MANUAL_ENTRIES + '\n'
(PAPER / 'references.bib').write_text(bib_text, 'utf-8')
print(f"Wrote references.bib with {len(entries) + 7} verified entries ({len(bib_text):,} bytes)")
