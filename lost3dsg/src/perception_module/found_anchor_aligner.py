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
# *****
# Date: 2026-12-02
# Editor: WangZX
# Remark: FOUND dev/ontology_materialization adopts Wikidata classes, whose local name is an id ("Q7857"),
#         so the readable label is the class's rdfs:label ("toilet"), the local name only when there is none.
#         Superclass names are dropped from the aliases: envelope_candidates walks up to "furniture" /
#         "object", and such a name would match a template or a SUN RGB-D class of a different kind.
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
        self._dims = None                       # FOUND DimensionDB, loaded on the first envelope() call
        self._class = {}                        # label -> aligned class local name | None
        self._disjoint = {}

    # *****
    # Date: 2026-12-02
    # Editor: WangZX
    # Remark: envelope(name): FOUND's measured size envelope (found.dims.DimensionDB: Metric-Tree, ABO, HSSD,
    #         ProcTHOR, envelopes_ext) in the {small, mid, large, n} shape of data/envelopes.json, or None.
    #         The anchor cache registers it as an extra envelope source (anchor_template._envelope).
    # *****
    def envelope(self, name):
        if self._dims is None:
            try:
                from found.dims import DimensionDB
                self._dims = DimensionDB()
            except Exception:                   # noqa: BLE001 - no database: no extra envelopes
                self._dims = False
        if not self._dims or not name:
            return None
        env = self._dims.envelope(str(name))
        return dict(env) if env else None

    def aligned_class(self, label):
        key = str(label or "").strip().lower()
        if key not in self._class:
            try:
                self._class[key] = getattr(self.inner.align(label), "aligned", None) or None
            except Exception:                   # noqa: BLE001
                self._class[key] = None
        return self._class[key]

    # *****
    # Date: 2026-12-02
    # Editor: WangZX
    # Remark: disjoint(label_a, label_b) -> (verdict, why). True only when both labels align and FOUND's
    #         DisjointnessIndex (owl:disjointWith / AllDisjointClasses, closed over subClassOf) says no object
    #         can be both classes; None when either label does not align, the index is absent or does not know
    #         a class. Used to reject a target match before the VLM confirmation is paid for.
    # *****
    def disjoint(self, label_a, label_b):
        a, b = self.aligned_class(label_a), self.aligned_class(label_b)
        if a is None or b is None:
            return None, "not aligned"
        if a == b:
            return False, f"same class {a}"
        key = (a, b) if a <= b else (b, a)
        if key not in self._disjoint:
            fn = getattr(self.inner, "disjoint", None)
            if not callable(fn):
                return None, "no disjointness index"
            try:
                self._disjoint[key] = bool(fn(a, b))
            except Exception:                   # noqa: BLE001 - unknown class: no verdict
                self._disjoint[key] = None
        verdict = self._disjoint[key]
        return verdict, f"{a} vs {b}"

    def _collapse(self, name):
        return re.sub(r"[\s_\-]+", "", _words(name))

    def _ancestor_names(self, iri):
        """Collapsed local names and labels of every superclass of the class (not the class itself)."""
        g = getattr(self.inner, "_g", None)
        rdflib = getattr(self.inner, "_rdflib", None)
        if g is None or rdflib is None or not iri:
            return set()
        node = rdflib.URIRef(iri)
        out = set()
        for sup in g.transitive_objects(node, rdflib.RDFS.subClassOf):
            if sup == node:
                continue
            for name in [str(sup).rsplit("#", 1)[-1].rsplit("/", 1)[-1]] + [str(o) for o in
                                                                           g.objects(sup, rdflib.RDFS.label)]:
                out.add(self._collapse(name))
                words = _words(name).split()
                if words:
                    out.add(words[-1])          # head token too: "designed furniture" -> "furniture"
        return out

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
        names = self._graph_names(iri)
        readable = str(names[0]).strip().lower() if names else _words(cls)
        aliases = [readable, _words(cls)] + names
        envelope = getattr(self.inner, "envelope_candidates", None)
        if callable(envelope):
            try:
                aliases.extend(envelope(cls))
            except Exception:                       # noqa: BLE001 - aliases are a bonus, never a failure
                pass
        ancestors = self._ancestor_names(iri)
        # 2026-12-02 WangZX: envelope lookup keys of the class itself (FOUND's curated same-concept aliases and
        # its own candidate keys), never a superclass key: "furniture" is no size prior for a wardrobe
        env_keys = []
        same = getattr(self.inner, "same_concept_keys", None)
        if callable(same):
            try:
                env_keys.extend(same(cls))
            except Exception:                       # noqa: BLE001
                pass
        if callable(envelope):
            try:
                env_keys.extend(envelope(cls))
            except Exception:                       # noqa: BLE001
                pass
        env_keys = list(dict.fromkeys(str(k) for k in env_keys
                                      if k and self._collapse(k) not in ancestors and str(k) not in ancestors
                                      and not re.fullmatch(r"q\d+", str(k).lower())))
        seen, clean = {key, readable}, []
        for a in aliases:
            a = _words(a) if a and a[:1].isupper() and " " not in a else str(a or "").strip().lower()
            if not a or a in seen or self._collapse(a) in ancestors or re.fullmatch(r"q\d+", a):
                continue
            seen.add(a)
            clean.append(a)
        out = {"class_iri": iri, "label": readable, "aliases": clean, "ancestors": sorted(ancestors),
               "envelope_keys": env_keys,
               "align_score": round(float(getattr(result, "score", 0.0)), 4),
               "evidence": str(getattr(result, "evidence", ""))}
        self._cache[key] = out
        return out
