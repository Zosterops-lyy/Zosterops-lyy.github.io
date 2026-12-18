"""Build the inline paper-map snapshot. Run with Python 3.10+, lxml, numpy and scipy.
From the repo root run python _paper_map.py and review the index.html diff.
To add an article, extend PAPERS with its HTML-enabled arXiv ID and coauthors'
OpenAlex IDs (exclude Yang-Yang Li), add its published DOI to seeds when
available, then supply the bilingual label in setupPaperMap and check layout.
The public indexes change over time. The site never fetches data at runtime.

X uses counts of paths of length one or two from each bibliography. Y uses
binary author membership in the coauthors' network since 2015. Each score
is a cosine. We give them equal weight and fit all pairwise dissimilarities
in two dimensions with Sammon stress. Neither plot axis has a physical unit.
The faint background is a density texture, not additional measured positions.
Only the labeled dots are fitted. Dot shading follows the first arXiv submission date.
"""
import json
import math
import re
import time
from collections import Counter
from datetime import date
from itertools import combinations
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from lxml import html
from scipy.optimize import least_squares

INDEX = Path(__file__).resolve().parent / "index.html"
# OpenAlex IDs for Song-Bo Zhang, Yi-Zhuang You, Juven Wang, Zheyan Wan and Shing-Tung Yau.
ZHANG, YOU, WANG, WAN, YAU = "A5005949658", "A5015225562", "A5088718265", "A5051752423", "A5006865040"
PAPERS = {
    "majorana": ("2611.40484", [ZHANG]),
    "crt": ("2412.11958", [YOU, WANG, WAN, YAU]),
    "floating": ("2408.14793", [ZHANG]),
    "smg": ("2412.19691", [YOU, WANG]),
}


def fetch(url):
    if url.startswith("https://arxiv.org/"):
        time.sleep(3)
    with urlopen(url, timeout=60) as response:
        return response.read()


def works(filters, fields):
    params = dict(filter=filters, select=fields, per_page=100, page=1)
    while True:
        data = json.loads(fetch("https://api.openalex.org/works?" + urlencode(params)))
        yield from data["results"]
        if params["page"] * 100 >= data["meta"]["count"]:
            return
        params["page"] += 1


def references(arxiv):
    paper = html.fromstring(fetch("https://arxiv.org/html/" + arxiv))
    result = set()
    for entry in paper.xpath('//li[contains(@class,"ltx_bibitem")]'):
        urls = entry.xpath(".//a/@href")
        links = [u.split("doi.org/")[-1].lower() for u in urls if "doi.org/" in u]
        preprints = ["10.48550/arxiv." + u.split("/abs/")[-1].lower() for u in urls
                     if "arxiv.org/abs/" in u and "http" not in u.split("/abs/")[-1]]
        if links or preprints:
            result.add((links or preprints)[0])
    if not result:
        raise ValueError(f"No bibliography found for {arxiv}")
    return result


def resolve(dois):
    # Published versions may have a different DOI from the arXiv version.
    result = {}
    keys = sorted(dois)
    for i in range(0, len(keys), 40):
        for w in works("doi:" + "|".join(keys[i:i+40]), "id,doi,locations,referenced_works"):
            if w["doi"]:
                result[w["doi"].removeprefix("https://doi.org/").lower()] = w
            for loc in w["locations"]:
                url = (loc["landing_page_url"] or "").lower()
                if "arxiv.org/abs/" in url:
                    result["10.48550/arxiv." + url.split("/abs/")[-1]] = w
    if dois - result.keys():
        raise ValueError(f"Check unresolved identifiers: {dois - result.keys()}")
    return result


def cosine(a, b):
    dot = sum(n * b[k] for k, n in a.items())
    return round(dot / math.sqrt(sum(n*n for n in a.values()) * sum(n*n for n in b.values())), 6)


def project(pairs):
    # Same order as combinations(PAPERS, 2). Weight small distances more heavily.
    n = len(PAPERS)
    i, j = np.triu_indices(n, 1)
    d = np.array([max(1e-6, 1 - (v["x"] + v["y"])/2) for v in pairs.values()])

    def residual(flat):
        p = flat.reshape(n, 2)
        return (np.linalg.norm(p[i]-p[j], axis=1) - d) / np.sqrt(d)

    trials = (least_squares(residual, np.random.default_rng(s).normal(size=n*2)) for s in range(12))
    p = min(trials, key=lambda trial: trial.cost).x.reshape(n, 2)
    p -= p.mean(axis=0)
    # Fix rotation and reflection so repeated builds keep a stable orientation.
    u = np.linalg.svd(p, full_matrices=False)[2].T
    p = p @ u
    p *= np.where(p[0] > 0, [-1, 1], [1, -1])
    p /= np.ptp(p[:, 0])
    return dict(zip(PAPERS, p.round(6).tolist()))


def build(end):
    refs, dates = {}, {}
    for key, (arxiv, _) in PAPERS.items():
        page = html.fromstring(fetch("https://arxiv.org/abs/" + arxiv))
        dates[key] = page.xpath('//meta[@name="citation_date"]/@content')[0].replace("/", "-")
        refs[key] = references(arxiv)
    seeds = {"10.48550/arxiv." + arxiv for arxiv, _ in PAPERS.values()}
    seeds.update({"10.1103/physrevb.111.045106", "10.1103/fmy2-8s5l"})
    own = {w["id"] for w in works("doi:" + "|".join(sorted(seeds)), "id")}
    if len(own) < len(PAPERS):
        raise ValueError("Check OpenAlex seed records")
    lookup = resolve(set.union(*refs.values()))
    collaborators = {}
    for researcher in sorted({a for _, group in PAPERS.values() for a in group}):
        filters = f"authorships.author.id:{researcher},from_publication_date:2015-01-01,to_publication_date:{end}"
        collaborators[researcher] = {w["id"]: w for w in works(filters, "id,authorships") if w["id"] not in own}
    direct, literature, people = {}, {}, {}
    for key, (_, group) in PAPERS.items():
        cited = {lookup[d]["id"]: lookup[d] for d in refs[key] if lookup[d]["id"] not in own}
        direct[key] = set(cited)
        paths = Counter(cited.keys())
        for w in cited.values():
            paths.update(set(w["referenced_works"]) - own)
        literature[key] = paths
        authors = set(group)
        for a in group:
            for w in collaborators[a].values():
                for item in w["authorships"]:
                    author = item["author"]
                    if author["id"] and re.sub("[^a-z]", "", author["display_name"].lower()) != "yangyangli":
                        authors.add(author["id"].split("/")[-1])
        people[key] = Counter(authors)
    records = set.union(*(set(v) for v in literature.values()))
    team = set.union(*(set(v) for v in collaborators.values()))
    pairs = {}
    for a, b in combinations(PAPERS, 2):
        pairs[a+"-"+b] = dict(x=cosine(literature[a], literature[b]), y=cosine(people[a], people[b]),
                               sharedRefs=len(direct[a] & direct[b]), sharedAuthors=len(people[a].keys() & people[b].keys()))
    return dict(asOf=end, dates=dates, refs=len(set.union(*direct.values())), literature=len(records),
                team=len(team), total=len(team | records), pairs=pairs, positions=project(pairs),
                # Group works by the set of bibliographies that reach them. The browser
                # spreads each group around the centroid of those papers, with seeded
                # jitter to separate coincident specks. No external titles are sent.
                cloud=dict(Counter(str(sum(1 << i for i, key in enumerate(PAPERS)
                                            if record in literature[key])) for record in sorted(records))))


if __name__ == "__main__":
    snapshot = json.dumps(build(date.today().isoformat()), indent=2)
    source = INDEX.read_text()
    source, count = re.subn(r'(<script type="application/json" id="map-data">).*?(</script>)',
                            lambda m: m[1] + snapshot + m[2], source, flags=re.S)
    if count != 1:
        raise ValueError("Expected one map-data script")
    INDEX.write_text(source)
