# Clustering: Leiden against MiniBatchKMeans

Run on 2026-12-23 with `experiments/clustering_bakeoff.py`. It cost $0. The data is one personal library of 7,988 saved items (1,024-dimensional vectors, mostly short posts), so this file holds totals only.

**Result: Leiden (`leidenalg`) wins by the rule fixed before the run.** Following the owner's decision, this phase only reports that. MiniBatchKMeans stays the shipped method.

## The rule and what happened

| Condition | Needed | leidenalg | Met |
|---|---|---|---|
| Nameable niche topics at a matched group count (about 120) | 25% more than K-means | 14 against 1 | yes |
| Cohesion lost at a matched count | at most 0.01 | 0.005 at 40 groups, 0.0002 at 120 | yes |
| Same seed gives the same groups | exactly | yes, also in a second process | yes |
| 30,000 items | within 60 s | 7.4 s, of which 6.0 s builds the graph | yes |

A niche topic is a group of 5 to 60 items that is tighter than the median group at that count and comes back in at least 4 of 5 seeds (Jaccard overlap 0.6 or more).

## Measurements

Five seeds each. "Leave-out stability" compares two runs that each dropped a different random tenth of the items. Both stability columns are the adjusted Rand index, where 1 means identical groups.

| Method | Groups | Cohesion | Seed stability | Leave-out stability | Small tight groups per seed | Niche topics per seed | Repeats |
|---|---|---|---|---|---|---|---|
| MiniBatchKMeans | 40 | 0.707 | 0.39 | 0.43 | 0–1 | 0 | yes |
| leidenalg | 39–41 | 0.702 | 0.80 | 0.72 | 1–3 | 1–2 | yes |
| scikit-network | 38–40 | 0.699 | 0.91 | 0.67 | 1–2 | 1 | no |
| MiniBatchKMeans | 120 | 0.738 | 0.39 | 0.39 | 21–26 | 1–2 | yes |
| MiniBatchKMeans, 40 then split | 119–122 | 0.733 | 0.28 | 0.29 | 26–33 | 0 | yes |
| leidenalg | 120–124 | 0.737 | 0.75 | 0.67 | 28–35 | 11–19 | yes |
| scikit-network | 118–121 | 0.736 | 0.96 | 0.68 | 32–35 | 30–32 | no |
| scikit-network, shuffled nodes | 116–121 | 0.736 | 0.71 | 0.65 | 27–38 | 13–17 | no |
| MiniBatchKMeans, the library's own drill-down | about 1,000 | 0.807 | 0.19 | 0.20 | 138–167 | 7–8 | yes |

Seconds for one run, on a 14-core laptop with 8 threads for the maths:

| Items | K-means, 40 / 120 groups | Neighbour graph | leidenalg, 40 / 120 | scikit-network, 40 / 120 |
|---|---|---|---|---|
| 7,988 | 0.3 / 0.8 | 0.4 | 0.5 / 0.5 | 0.07 / 0.06 |
| 30,000 (resampled with noise) | 0.4 / 0.9 | 6.0 | 1.4 / 1.3 | 0.18 / 0.17 |

## How to read it

- Both methods find about as many small, tight groups in a single run (28–35 against 21–26 at 120 groups). The gap comes from stability: K-means draws those groups differently with each seed. If a host always uses one seed and one fixed set, it sees less of the difference than 14 against 1 suggests.
- The leave-out column matters more for a growing library. There leidenalg scores 0.67 against 0.39.
- scikit-network is faster, but the same seed gave different groups even with one thread and sorted input. Its seed stability of 0.96 is flattering, since the seed changes little while nodes are visited in a fixed order. It was ruled out on repeatability and its groups were not judged for names.
- At about 40 groups, the size of the overview an agent reads, neither method isolates niche topics.

## Judging the names

Kosha's distinctive terms were read for 21 groups in a shuffled order: every niche group of leidenalg (14 at 120 groups, 1 at 40) and K-means (1), and 5 random sets as controls. All 16 real groups had a clear subject and all 5 controls were rejected. The judge was an agent, not the owner. One leidenalg group was a weak yes.

## Limits

One library, one embedding model and one neighbour count (15). `leidenalg` and `igraph` are GPL-licensed. Try it on a second collection before shipping it.
