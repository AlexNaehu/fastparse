"""Group free-text icon captions into a fixed label list.

Frequent captions are clustered by embedding similarity and each cluster is
named after its most frequent caption. Rare and unseen captions join the
nearest cluster if close enough. Everything else maps to ``OTHER``.
"""
import re
from collections import Counter
from typing import Callable, Iterable

import numpy as np

OTHER = "other"


def normalize_caption(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", s.lower()).strip()


def to_label(caption: str, label_map: dict[str, str]) -> str:
    return label_map.get(normalize_caption(caption), OTHER)


def build_label_map(
    counts: dict[str, int],
    embed: Callable[[list[str]], np.ndarray],
    *,
    min_caption_count: int = 5,
    distance_threshold: float = 0.25,
    min_label_count: int = 40,
    max_labels: int = 400,
    overrides: dict[str, str] | None = None,
    extra_captions: Iterable[str] = (),
) -> dict[str, str]:
    """Map every caption in ``counts`` and ``extra_captions`` to a label name or ``OTHER``.

    ``counts``: normalized train caption -> train count. ``embed`` returns one L2-normalized row per string.
    ``overrides``: cluster name -> another label name (merge or rename) or "other" (drop).
    """
    from sklearn.cluster import AgglomerativeClustering

    overrides = overrides or {}
    frequent = sorted((c for c, n in counts.items() if c and n >= min_caption_count), key=lambda c: (-counts[c], c))
    seen = set(frequent)
    rest = sorted({c for c in [*counts, *extra_captions] if c and c not in seen})
    result = {c: OTHER for c in [*counts, *extra_captions] if not c}
    if not frequent:
        return result | {c: OTHER for c in rest}

    emb = embed(frequent)
    if len(frequent) > 1:
        ids = AgglomerativeClustering(
            n_clusters=None, metric="cosine", linkage="average", distance_threshold=distance_threshold
        ).fit_predict(emb)
    else:
        ids = np.zeros(1, dtype=int)

    # frequent is sorted by count, so the first member of each cluster is its most frequent caption
    names, centroids = [], []
    for k in range(ids.max() + 1):
        members = np.flatnonzero(ids == k)
        names.append(frequent[members[0]])
        c = (emb[members] * np.array([counts[frequent[i]] for i in members])[:, None]).sum(axis=0)
        centroids.append(c / np.linalg.norm(c))
    cluster_label = [overrides.get(n, n) for n in names]

    assigned = {c: cluster_label[k] for c, k in zip(frequent, ids)}
    if rest:
        dist = 1 - embed(rest) @ np.array(centroids).T
        near = dist.argmin(axis=1)
        assigned |= {c: cluster_label[k] if dist[i, k] <= distance_threshold else OTHER for i, (c, k) in enumerate(zip(rest, near))}

    totals = Counter()
    for c, label in assigned.items():
        totals[label] += counts.get(c, 0)
    totals.pop(OTHER, None)
    kept = {l for l, n in sorted(totals.items(), key=lambda t: (-t[1], t[0])) if n >= min_label_count}
    kept = set(sorted(kept, key=lambda l: (-totals[l], l))[:max_labels])
    return result | {c: l if l in kept else OTHER for c, l in assigned.items()}
