# Which HTML attribute says what a page is about

Run on 2026-12-23 with `experiments/dom_extraction.py`. It cost $0. Links came from one personal library, so this file names site types and no pages.

**Result:** `TITLE_ORDER` now starts with `<title>`, then `og:title`. `DESCRIPTION_ORDER` starts with `og:description`, then the meta description. Both are in `constella/enrich/extract.py`.

## Pages

47 pages were requested once each with the library's own fetcher, at most 3 per site, plus 4 sign-in-wall controls. The mix was company and personal blogs, papers, product pages, documentation, code repositories, model and dataset pages, video pages, forum threads, shops and course pages.

- 44 pages from 31 sites gave readable HTML.
- 1 refused automated readers (HTTP 403), 1 was gone (404) and 1 timed out.
- All 4 controls answered 200 with a page whose only text was the site's name. The fetcher used to report that as a title; it now reports `empty`.

## Attributes

Each text was rated 0 (says nothing about the page), 1 (partly) or 2 (says what the page is about). Identical texts on one page shared a rating.

| Attribute | Present | Median length | Contained in `<title>` | Rated 0 | Mean rating |
|---|---|---|---|---|---|
| `<title>` | 44/44 | 51 | | 0 | 1.91 |
| `og:title` | 37/44 | 44 | 97% | 0 | 1.92 |
| `twitter:title` | 26/44 | 43 | 100% | 0 | 1.88 |
| JSON-LD headline or name | 19/44 | 33 | 89% | 0 | 1.95 |
| first `<h1>` | 35/44 | 35 | 63% | 5 | 1.54 |
| `og:description` | 36/44 | 128 | 0% | 1 | 1.75 |
| meta description | 36/44 | 126 | 0% | 2 | 1.75 |
| `twitter:description` | 25/44 | 140 | 0% | 1 | 1.84 |
| JSON-LD description | 17/44 | 155 | 0% | 1 | 1.76 |
| first paragraph | 39/44 | 158 | 0% | 14 | 1.10 |

## Order

The rule was fixed before the run: higher mean rating first, and within 0.1 the attribute present more often. All titles except `<h1>` are within 0.1 of each other, so presence decides. The same holds for the descriptions except the first paragraph. `og:description` and the meta description tie on both, so the earlier order stands.

The first paragraph stays last: in 14 of 39 pages it was a byline, a sign-up offer or a cookie line.

## Limits

One agent rated the texts, with attribute names hidden and order shuffled. The owner has not checked the ratings. The sample leans towards technical sites, and JavaScript-only pages show up as `empty`.
