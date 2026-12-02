#!/usr/bin/env python3
# *****
# Date: 2026-12-02
# Editor: WangZX
# Remark: FOUND's ontology aligner (found.kg_align.KGAlignerAdapter) in the form the HyLR anchor cache expects
#         (anchor_cache.load_aligner / init_target): align(label) -> {class_iri, label, aliases, ancestors,
#         align_score}, or None when FOUND abstains. FOUND answers with an Alignment dataclass whose `aligned`
#         is the ontology class's local name ("DesignedChair"); the anchor cache looks templates up by
#         human-readable names, so the class name is split into words and joined by the class's rdfs:label /
#         skos:altLabel values and FOUND's envelope keys ("designed chair" -> "chair").
# *****
"""Adapter: FOUND KGAlignerAdapter -> HyLR anchor aligner interface.

    task.objectnav.anchor.aligner: found_anchor_aligner:FoundAnchorAligner

FOUND must be importable (its checkout on sys.path, e.g. EXT_INFO_GAIN_ONTOLOGY_PATH). An already loaded
KGAlignerAdapter can be passed in (info_gain_node shares the one it loads for the semantic gain), so the
e5 model and the ontology are loaded once per run.
"""

import re

_CAMEL = re.compile(r"(?<!^)(?=[A-Z])")


def _words(name):
    """'DesignedChair' -> 'designed chair'."""
    return _CAMEL.sub(" ", str(name or "")).replace("_", " ").strip().lower()


class FoundAnchorAligner:
    def __init__(self, inner=None):
        if inner is None:
            from found.kg_align import KGAlignerAdapter
            inner = KGAlignerAdapter()
        self.inner = inner
        self._cache = {}

    def _graph_names(self, iri):
        """rdfs:label and skos:altLabel values of the class, when the adapter exposes its graph."""
        g = getattr(self.inner, "_g", None)
        rdflib = getattr(self.inner, "_rdflib", None)
        if g is None or rdflib is None or not iri:
            return []
        node = rdflib.URIRef(iri)
        skos = rdflib.Namespace("http://www.w3.org/2004/02/skos/core#")
        names = []
        for pred in (rdflib.RDFS.label, skos.altLabel):
            names.extend(str(o) for o in g.objects(node, pred))
        return names

    def align(self, label):
        key = str(label or "").strip().lower()
        if key in self._cache:
            return self._cache[key]
        result = self.inner.align(label)
        cls = getattr(result, "aligned", None)
        if not cls:
            self._cache[key] = None                 # FOUND abstained: the label key is used as before
            return None
        iri = getattr(result, "iri", None)
        aliases = [_words(cls)] + self._graph_names(iri)
        envelope = getattr(self.inner, "envelope_candidates", None)
        if callable(envelope):
            try:
                aliases.extend(envelope(cls))
            except Exception:                       # noqa: BLE001 - aliases are a bonus, never a failure
                pass
        seen, clean = {key}, []
        for a in aliases:
            a = _words(a) if a and a[:1].isupper() and " " not in a else str(a or "").strip().lower()
            if a and a not in seen:
                seen.add(a)
                clean.append(a)
        out = {"class_iri": iri, "label": _words(cls), "aliases": clean, "ancestors": [],
               "align_score": round(float(getattr(result, "score", 0.0)), 4),
               "evidence": str(getattr(result, "evidence", ""))}
        self._cache[key] = out
        return out
