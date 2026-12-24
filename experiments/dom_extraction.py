"""Which HTML attribute best says what a page is about? Pages are read once, then rated with the attribute names hidden.

python experiments/dom_extraction.py fetch|sheet|score <private folder with urls.json: [{"url", "control"}]>

fetch saves the pages, sheet prints the texts to rate in a shuffled order, and score joins ratings.json ({number: 0, 1 or 2})
with the key. Only the table that score prints may enter the repository: the folder holds personal links.
"""

import asyncio
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from constella.enrich.extract import is_blocked_title, read_signals
from constella.enrich.fetch import Fetcher, site_of

TITLES = ("og_title", "title", "twitter_title", "jsonld_title", "h1")
DESCRIPTIONS = ("og_description", "meta_description", "twitter_description", "jsonld_description", "first_p")
SHOWN_CHARS = 220


async def fetch(folder: Path):
    async with Fetcher() as fetcher:

        async def one(n, entry):
            try:
                page = await fetcher.get(entry["url"])
                (folder / f"{n}.html").write_text(page.text())
                return entry | {"n": n, "status": page.http_status, "type": page.content_type, "bytes": len(page.body)}
            except Exception as ex:  # noqa: BLE001  a page that cannot be read is a result here
                return entry | {"n": n, "status": f"{type(ex).__name__}: {ex}"}

        pages = await asyncio.gather(*(one(n, e) for n, e in enumerate(json.loads((folder / "urls.json").read_text()))))
    (folder / "pages.json").write_text(json.dumps(pages))
    for p in pages:
        print(p["n"], p["status"], p.get("bytes"), p["url"])


def readable(folder: Path):
    """(page number, signals) for the pages that gave real content, and what happened to the rest."""
    good, lost = [], defaultdict(int)
    for p in json.loads((folder / "pages.json").read_text()):
        kind = "control" if p["control"] else "page"
        if p["status"] != 200 or "html" not in p.get("type", ""):
            lost[f"{kind}: HTTP {p['status']}" if isinstance(p["status"], int) else f"{kind}: {p['status'].split(':')[0]}"] += 1
            continue
        signals = read_signals((folder / f"{p['n']}.html").read_text())
        if is_blocked_title(signals.title) or p["control"]:
            lost[f"{kind}: sign-in or challenge page"] += 1
            continue
        good.append((p, signals))
    return good, dict(lost)


def entries(good):
    """One number for each different text on a page, so an attribute that repeats another gets the same rating."""
    texts = {}
    for p, signals in good:
        for name in TITLES + DESCRIPTIONS:
            if value := getattr(signals, name):
                texts.setdefault((p["n"], value), []).append(name)
    keys = sorted(texts)
    random.Random(11).shuffle(keys)
    return [(key, texts[key]) for key in keys]


def sheet(folder: Path):
    good, lost = readable(folder)
    print(len(good), lost)
    for number, ((_, text), _names) in enumerate(entries(good)):
        print(number, "|", text[:SHOWN_CHARS])


def score(folder: Path):
    good, lost = readable(folder)
    ratings = {int(k): v for k, v in json.loads((folder / "ratings.json").read_text()).items()}
    by_page = defaultdict(dict)
    for number, ((page, _), names) in enumerate(entries(good)):
        for name in names:
            by_page[page][name] = ratings[number]
    print(json.dumps({"pages": len(good), "sites": len({site_of(p["url"].split("/")[2]) for p, _ in good}), "lost": lost}))
    print("| attribute | present | median length | repeats the title | says nothing (0) | mean rating |\n|---|---|---|---|---|---|")
    for name in TITLES + DESCRIPTIONS:
        have = [(p, s) for p, s in good if getattr(s, name)]
        if not have:
            print(f"| {name} | 0 | | | | |")
            continue
        got = [by_page[p["n"]][name] for p, _ in have]
        same = sum(getattr(s, name).casefold() in (s.title or "").casefold() for _, s in have) / len(have)
        print(f"| {name} | {len(have)}/{len(good)} | {statistics.median(len(getattr(s, name)) for _, s in have):.0f} | {same:.0%} | {got.count(0)} | {statistics.mean(got):.2f} |")


if __name__ == "__main__":
    folder = Path(sys.argv[2]).expanduser()
    asyncio.run(fetch(folder)) if sys.argv[1] == "fetch" else {"sheet": sheet, "score": score}[sys.argv[1]](folder)
