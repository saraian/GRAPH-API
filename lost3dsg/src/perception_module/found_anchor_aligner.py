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

import os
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
        self._iri = {}                          # aligned class local name -> class IRI
        self._disjoint = {}
        self._groups = None                     # confusability groups: list of sets of class IRIs
        self._gate = None                       # 2026-12-14 WangZX: found.admission.Gate for size_envelopes
        self._size_cache = {}                   # 2026-12-14 WangZX: label -> envelopes | None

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

    # *****
    # Date: 2026-12-14
    # Editor: WangZX
    # Remark: size_envelopes(label): the measured envelopes FOUND's admission gate would judge an object of
    #         this class against -- found.admission.Gate's same-concept keys (most specific key, then the
    #         curated aliases with support; FITS-ANY), each with support >= the gate's min_support. Used by the
    #         target-confirmation size check (info_gain_node, hylr_belief.size_check); FOUND's global admission
    #         filter is not installed. [] = the class has no usable envelope, None = FOUND unavailable. The
    #         gate is built once with an empty room table (the room prior is not used here) and this adapter's
    #         ontology aligner, so no second model is loaded.
    # *****
    def size_envelopes(self, label):
        key = str(label or "").strip().lower()
        if not key:
            return []
        if key in self._size_cache:
            return self._size_cache[key]
        try:
            gate = self._gate
            if gate is None:
                from found.admission import Gate
                if not self._dims:
                    from found.dims import DimensionDB
                    self._dims = DimensionDB()
                gate = self._gate = Gate(db=self._dims, aligner=self.inner,
                                         rooms={"compat": {}, "scenes": {}})
            res = self.inner.align(label)
            out = []
            if getattr(res, "placed", False) and getattr(res, "aligned", None):
                for k in gate._same_concept_keys(res.aligned):
                    env = self._dims.envelope(k) if k else None
                    n = self._dims.support(k) if k else 0
                    if env and n >= gate.min_support:
                        out.append({"key": str(k), "n": int(n), "class": str(res.aligned),
                                    **{a: [float(v) for v in env[a]] for a in ("small", "mid", "large")}})
        except Exception:                       # noqa: BLE001 - FOUND unavailable: the check abstains
            out = None
        self._size_cache[key] = out
        return out

    def aligned_class(self, label):
        key = str(label or "").strip().lower()
        if key not in self._class:
            try:
                res = self.inner.align(label)
                cls = getattr(res, "aligned", None) or None
                if cls and getattr(res, "iri", None):
                    self._iri[cls] = str(res.iri)
                self._class[key] = cls
            except Exception:                   # noqa: BLE001
                self._class[key] = None
        return self._class[key]

    # *****
    # Date: 2026-12-02
    # Editor: WangZX
    # Remark: FOUND's confusability groups, read from its retired extension (data/ontology/retired/
    #         found_home_ext.ttl, or FOUND_CONFUSABILITY_GROUPS): one owl:AllDisjointClasses whose members are
    #         groups of classes a detector may use for ONE object (chair / sofa / stool / bench), disjoint
    #         across groups (bed vs sofa, sink vs toilet, tv vs laptop). The ontology FOUND loads now
    #         (stitch_home.ttl) dropped them, so its index has no furniture pairs. Member names are mapped to
    #         the loaded classes through found.stitch.NAMES (the retirement record), else by the same local
    #         name (SOMA classes). Used only by this adapter's disjoint(): FOUND's graph is not changed.
    # *****
    def confusability_groups(self):
        if self._groups is not None:
            return self._groups
        self._groups = []
        g = getattr(self.inner, "_g", None)
        rdflib = getattr(self.inner, "_rdflib", None)
        if g is None or rdflib is None:
            return self._groups
        try:
            from pathlib import Path
            from rdflib.collection import Collection
            try:
                from found.stitch import NAMES
            except ImportError:
                NAMES = {}
            path = os.environ.get("FOUND_CONFUSABILITY_GROUPS")
            if not path:
                import found
                path = str(Path(found.__file__).resolve().parents[1] / "data" / "ontology" / "retired"
                           / "found_home_ext.ttl")
            ext = rdflib.Graph()
            ext.parse(path, format="turtle")
            owl, rdf = rdflib.OWL, rdflib.RDF
            by_local = {}
            for c in set(g.subjects(rdflib.RDFS.subClassOf, None)) | set(g.subjects(rdf.type, owl.Class)):
                if isinstance(c, rdflib.URIRef):       # every class of that name (SOMA, DogOnt, ...)
                    by_local.setdefault(str(c).rsplit("#", 1)[-1].rsplit("/", 1)[-1], set()).add(c)
            for lst in ext.subjects(rdf.type, owl.AllDisjointClasses):
                for m in Collection(ext, ext.value(lst, owl.members)):
                    union = ext.value(m, owl.unionOf)
                    members = list(Collection(ext, union)) if union is not None else [m]
                    group = set()
                    for c in members:
                        name = str(c).rsplit("#", 1)[-1].rsplit("/", 1)[-1]
                        group |= {rdflib.URIRef(NAMES[name])} if name in NAMES else by_local.get(name, set())
                    if group:
                        self._groups.append(group)
        except Exception:                       # noqa: BLE001 - no groups: FOUND's own index only
            self._groups = []
        return self._groups

    def _group_ids(self, cls):
        iri = self._iri.get(cls)
        g = getattr(self.inner, "_g", None)
        rdflib = getattr(self.inner, "_rdflib", None)
        if iri is None or g is None or rdflib is None:
            return set()
        node = rdflib.URIRef(iri)
        lineage = set(g.transitive_objects(node, rdflib.RDFS.subClassOf)) | {node}
        return {i for i, group in enumerate(self.confusability_groups()) if group & lineage}

    # *****
    # Date: 2026-12-02
    # Editor: WangZX
    # Remark: disjoint(label_a, label_b) -> (verdict, why). True only when both labels align and FOUND's
    #         DisjointnessIndex (owl:disjointWith / AllDisjointClasses, closed over subClassOf) says no object
    #         can be both classes; None when either label does not align, the index is absent or does not know
    #         a class. Used to reject a target match before the VLM confirmation is paid for.
    # *****
    # *****
    # Date: 2026-12-03
    # Editor: WangZX
    # Remark: same_group(label_a, label_b) -> (verdict, why): True when both labels align to classes that fall in
    #         one shared confusability group (subclasses included: Wardrobe and Dresser are both storage), False
    #         when both are in groups but no shared one, None when either is not aligned or in no group. Used to
    #         admit a detection named differently from the target (a "dresser" for the target "wardrobe") as a
    #         candidate that the VLM judge must still accept.
    # *****
    def same_group(self, label_a, label_b):
        a, b = self.aligned_class(label_a), self.aligned_class(label_b)
        if a is None or b is None:
            return None, "not aligned"
        if a == b:
            return True, f"same class {a}"
        ga, gb = self._group_ids(a), self._group_ids(b)
        if not ga or not gb:
            return None, f"{a} vs {b}: not in a confusability group"
        return (not ga.isdisjoint(gb)), f"{a} vs {b} (confusability groups)"

    def disjoint(self, label_a, label_b):
        a, b = self.aligned_class(label_a), self.aligned_class(label_b)
        if a is None or b is None:
            return None, "not aligned"
        if a == b:
            return False, f"same class {a}"
        key = (a, b) if a <= b else (b, a)
        if key not in self._disjoint:
            # FOUND's own index (stitch_home.ttl) first, then the confusability groups: disjoint when both
            # classes fall in groups and share none; no verdict when neither source knows both classes
            verdict, source = None, ""
            fn = getattr(self.inner, "disjoint", None)
            if callable(fn):
                try:
                    verdict, source = bool(fn(a, b)), "ontology"
                except Exception:               # noqa: BLE001 - unknown class: no verdict
                    verdict = None
            if not verdict:
                ga, gb = self._group_ids(a), self._group_ids(b)
                if ga and gb:
                    verdict, source = ga.isdisjoint(gb), "confusability groups"
            self._disjoint[key] = (verdict, source)
        verdict, source = self._disjoint[key]
        return verdict, f"{a} vs {b}" + (f" ({source})" if source else "")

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
