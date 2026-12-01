"""One-hop passage retrieval through shared, explicitly named entities."""

import json
import math
import re
from collections import defaultdict


def _identifier(value):
    if type(value) not in (str, int) or not str(value).strip():
        raise ValueError("each passage needs a nonempty string or integer id")
    return str(value)


def _entity_matcher(glossary):
    """Prefer the longest alias at a position. Keep ASCII IDs such as H7 distinct from H70."""
    if not isinstance(glossary, dict) or not glossary:
        raise ValueError("glossary must map canonical entity names to lists of aliases")
    aliases = {}
    for name, variants in glossary.items():
        if not isinstance(variants, list) or not isinstance(name, str) or not name.strip():
            raise ValueError("each glossary entry needs a name and a list of aliases")
        for variant in [name, *variants]:
            if not isinstance(variant, str) or not variant.strip():
                raise ValueError("entity aliases must be nonempty strings")
            alias = variant.strip().casefold()
            if aliases.setdefault(alias, name) != name:
                raise ValueError(f"ambiguous entity alias: {variant}")
    patterns = []
    for alias in sorted(aliases, key=lambda key: (-len(key), key)):
        left = r"(?<![a-z0-9_])" if re.match(r"[a-z0-9_]", alias[0]) else ""
        right = r"(?![a-z0-9_])" if re.match(r"[a-z0-9_]", alias[-1]) else ""
        patterns.append(left + re.escape(alias) + right)
    pattern = re.compile("|".join(patterns))

    def match_entities(text):
        return {aliases[m.group()] for m in pattern.finditer(text.casefold())}

    return match_entities


class EntityEvidenceGraph:
    """A passage--entity index for a single text corpus with stable passage IDs."""

    def __init__(self, corpus_path, glossary_path, seed_count=1, max_degree=32):
        if type(seed_count) is not int or seed_count < 1:
            raise ValueError("seed_count must be a positive integer")
        if type(max_degree) is not int or max_degree < 2:
            raise ValueError("max_degree must be an integer of at least 2")
        self.seed_count = seed_count
        self.passages = {}
        self.entities = {}
        self.postings = defaultdict(list)
        with open(glossary_path, encoding="utf-8-sig") as stream:
            match_entities = _entity_matcher(json.load(stream))
        with open(corpus_path, encoding="utf-8-sig") as stream:
            seen = set()
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    doc = json.loads(line)
                    doc_id = _identifier(doc["id"])
                    if doc_id in seen:
                        raise ValueError(f"duplicate passage id: {doc_id}")
                    seen.add(doc_id)
                    names = match_entities(doc["contents"])
                except (KeyError, TypeError, AttributeError, ValueError) as exc:
                    raise ValueError(f"{corpus_path}, line {line_number}: {exc}") from exc
                if names:
                    self.passages[doc_id] = doc
                    self.entities[doc_id] = sorted(names)
                    for name in names:
                        self.postings[name].append(doc_id)
        self.postings = {name: ids for name, ids in self.postings.items() if 2 <= len(ids) <= max_degree}

    def fuse(self, documents, scores, limit):
        """Return (passages with provenance, RRF scores) within the given passage budget."""
        if len(documents) != len(scores):
            raise ValueError("retriever must return one score per document")
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        direct = {}
        for rank, (doc, score) in enumerate(zip(documents, scores), 1):
            doc_id = _identifier(doc["id"])
            if doc_id in self.passages and doc["contents"] != self.passages[doc_id]["contents"]:
                raise ValueError(f"passage {doc_id} differs from the indexed corpus")
            direct.setdefault(doc_id, (doc, rank, float(score)))

        strength = defaultdict(float)
        paths = defaultdict(list)
        for seed_id, (_, rank, _) in list(direct.items())[:self.seed_count]:
            for name in self.entities.get(seed_id, ()):
                neighbors = self.postings.get(name, ())
                for neighbor_id in neighbors:
                    if neighbor_id != seed_id:
                        strength[neighbor_id] += 1 / (rank * (len(neighbors) - 1))
                        paths[neighbor_id].append({"seed_id": seed_id, "entity": name})

        graph_order = sorted(strength, key=lambda doc_id: (-strength[doc_id], doc_id))
        graph_rank = {doc_id: i for i, doc_id in enumerate(graph_order, 1)}
        fused = {doc_id: 1 / (60 + rank) for doc_id, (_, rank, _) in direct.items()}
        for doc_id, rank in graph_rank.items():
            fused[doc_id] = fused.get(doc_id, 0) + 1 / (60 + rank)

        # Break equal RRF scores in favor of the direct result, then by a stable ID.
        def order(doc_id):
            direct_rank = direct[doc_id][1] if doc_id in direct else math.inf
            return -fused[doc_id], direct_rank, doc_id

        ranked = sorted(fused, key=order)[:limit]
        result = []
        for doc_id in ranked:
            if doc_id in direct:
                doc, rank, base_score = direct[doc_id]
            else:
                doc, rank, base_score = self.passages[doc_id], None, None
            trace = {
                "direct_rank": rank,
                "direct_score": base_score,
                "graph_rank": graph_rank.get(doc_id),
                "via": paths.get(doc_id, []),
            }
            result.append({**doc, "score": fused[doc_id], "entity_evidence": trace})
        return result, [fused[doc_id] for doc_id in ranked]
