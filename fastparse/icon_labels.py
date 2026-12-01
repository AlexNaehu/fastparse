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


def _resolve_overrides(overrides: dict[str, str]) -> dict[str, str]:
    """Follow each override chain to its end; a cycle is an error."""
    resolved = {}
    for name in overrides:
        path = [name]
        while path[-1] in overrides and overrides[path[-1]] != path[-1]:
            nxt = overrides[path[-1]]
            if nxt in path:
                raise ValueError("override cycle: " + " -> ".join([*path, nxt]))
            path.append(nxt)
        resolved[name] = path[-1]
    return resolved


def cluster_captions(
    counts: dict[str, int],
    embed: Callable[[list[str]], np.ndarray],
    *,
    min_caption_count: int = 5,
    distance_threshold: float = 0.25,
    overrides: dict[str, str] | None = None,
    extra_captions: Iterable[str] = (),
) -> dict[str, str]:
    """Cluster and name: map every caption in ``counts`` and ``extra_captions`` to a cluster label or ``OTHER``.

    The count cut-offs are applied separately by ``cut_labels``.
    """
    from sklearn.cluster import AgglomerativeClustering

    overrides = _resolve_overrides(overrides or {})
    frequent = sorted((c for c, n in counts.items() if c and n >= min_caption_count), key=lambda c: (-counts[c], c))
    seen = set(frequent)
    rest = {c for c in [*counts, *extra_captions] if c and c not in seen}
    assigned = {c: OTHER for c in [*counts, *extra_captions] if not c}
    if not frequent:
        return assigned | {c: OTHER for c in rest}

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
    unknown = sorted(set(overrides) - set(names))
    if unknown:
        raise ValueError(f"override keys that are not cluster names: {unknown}")
    cluster_label = [overrides.get(n, n) for n in names]

    assigned |= {c: cluster_label[k] for c, k in zip(frequent, ids)}
    if rest:
        rest = list(rest)
        dist = 1 - embed(rest) @ np.array(centroids).T
        near = dist.argmin(axis=1)
        assigned |= {c: cluster_label[k] if dist[i, k] < distance_threshold else OTHER for i, (c, k) in enumerate(zip(rest, near))}
    return assigned


def pin_captions(assigned: dict[str, str], caption_overrides: dict[str, str], overrides: dict[str, str]) -> dict[str, str]:
    """Move each pinned caption to its target label (cluster-level ``overrides`` apply to the target name)."""
    unknown = sorted(set(caption_overrides) - assigned.keys())
    if unknown:
        raise ValueError(f"caption override keys that are not known captions: {unknown}")
    resolved = _resolve_overrides(overrides)
    return assigned | {c: resolved.get(t, t) for c, t in caption_overrides.items()}


def cut_labels(
    assigned: dict[str, str], counts: dict[str, int], *, min_label_count: int = 40, max_labels: int = 400
) -> dict[str, str]:
    """Send labels under ``min_label_count`` total or beyond the ``max_labels`` largest to ``OTHER``.

    Every surviving label name also maps to itself, so ``to_label`` is stable on label names.
    """
    totals = Counter()
    for c, label in assigned.items():
        totals[label] += counts.get(c, 0)
    totals.pop(OTHER, None)
    ranked = sorted(totals, key=lambda l: (-totals[l], l))
    kept = set([l for l in ranked if totals[l] >= min_label_count][:max_labels])
    return {c: l if l in kept else OTHER for c, l in assigned.items()} | {l: l for l in kept}


def build_label_map(
    counts: dict[str, int],
    embed: Callable[[list[str]], np.ndarray],
    *,
    min_caption_count: int = 5,
    distance_threshold: float = 0.25,
    min_label_count: int = 40,
    max_labels: int = 400,
    overrides: dict[str, str] | None = None,
    caption_overrides: dict[str, str] | None = None,
    extra_captions: Iterable[str] = (),
) -> dict[str, str]:
    """Map every caption in ``counts`` and ``extra_captions`` to a label name or ``OTHER``.

    ``counts``: normalized train caption -> train count. ``embed`` returns one L2-normalized row per string.
    ``overrides``: cluster name -> another label name (merge or rename) or "other" (drop); chains are followed.
    ``caption_overrides``: caption -> label name; pins a caption to that label (created if no cluster has the name),
    leaving its cluster. ``overrides`` still apply to the target name. Unknown keys raise ``ValueError``.
    """
    assigned = cluster_captions(
        counts, embed, min_caption_count=min_caption_count, distance_threshold=distance_threshold,
        overrides=overrides, extra_captions=extra_captions)
    assigned = pin_captions(assigned, caption_overrides or {}, overrides or {})
    return cut_labels(assigned, counts, min_label_count=min_label_count, max_labels=max_labels)
