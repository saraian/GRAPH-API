#!/usr/bin/env python3
"""Self-check for the host dashboard server.

The defect this exists to catch: viewer.html fetched /graph_data and /set_config,
server.py defined neither, and the viewer's .catch() swallowed the 404 so the
controls looked as though they worked. A silently-404ing toggle answers the same
whether or not the endpoint exists, so only a check that reads both sides finds it.

Run: python3 found/dashboard/test_routes.py
"""
import ast
import collections
import importlib.util
import json
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load_server(output_dir=None):
    """Execute server.py fresh. Path resolution happens at import time, so a branch
    can only be exercised by re-executing the module with the environment set."""
    prev = os.environ.get("GRAPH_API_OUTPUT_DIR")
    if output_dir is not None:
        os.environ["GRAPH_API_OUTPUT_DIR"] = str(output_dir)
    try:
        spec = importlib.util.spec_from_file_location("srv", HERE / "server.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if output_dir is not None:
            if prev is None:
                os.environ.pop("GRAPH_API_OUTPUT_DIR", None)
            else:
                os.environ["GRAPH_API_OUTPUT_DIR"] = prev


def test_every_endpoint_the_viewer_fetches_is_defined():
    """Read the viewer the SERVER serves, resolved exactly as it resolves it.

    This read `HERE / "viewer.html"` until 2026-09-10 — a copy last touched on 31 August, 1,457
    lines against the served viewer's 4,898, differing by 3,947. So the check that every endpoint
    the viewer fetches is defined was reading a viewer nobody serves, and had been blind to
    `/cycle_series` for ten days. The endpoint turned out to be served, so nothing was broken; the
    INSTRUMENT was, which is worse, because it reported green about a file it was not testing.
    """
    import importlib.util as _ilv
    _spec = _ilv.spec_from_file_location("rs_viewer_probe", HERE / "replay_server.py")
    _rs = _ilv.module_from_spec(_spec)
    _spec.loader.exec_module(_rs)

    # TWO SERVERS, TWO VIEWERS, and each must be checked against the file IT serves. Pairing the
    # replay server's viewer with server.py's routes is how the corrected read first "failed" on
    # /cycle_series: the replay server imports the bridge, which defines it; server.py does not
    # import the bridge and serves its own older viewer, which does not fetch it. Both pairs are
    # consistent; only crossing them is not.
    srv = _load_server()
    # The replay server's routes are the BRIDGE's, which it loads in-process; building the app
    # here needs a real bundle and config, so the bridge's routes are read from its source the way
    # the tools-menu check reads the dashboard's. Static, and it answers the question asked.
    bridge_routes = set(re.findall(r'@app\.(?:get|post)\("(/[a-z_]+)',
                                   _rs.BRIDGE.read_text()))
    assert len(bridge_routes) > 10, f"the bridge route parse found {len(bridge_routes)}; stale pattern"
    # ONE VIEWER, and this asserts it stays one. server.py served a SECOND copy until 2026-09-10 --
    # 1,457 lines against the canonical 4,898 -- and that pair was self-consistent, which is why the
    # old form of this check passed for ten days while reading a file nobody served. Both halves are
    # asserted: server.py serves no viewer at all, and the canonical one is checked against the
    # routes that actually answer it.
    srv_paths = {r.path for r in srv.app.routes if hasattr(r, "path")}
    assert "/" not in srv_paths, \
        "server.py serves a viewer again; there is one viewer and replay_server.py serves it"
    assert not (Path(srv.DASHBOARD_DIR) / "viewer.html").exists(), \
        "the retired second viewer is back in the dashboard directory"
    pairs = [("replay_server.py", _rs.BRIDGE.parent / "viewer" / "viewer.html", bridge_routes)]
    fetched = set()
    for label, viewer_path, have in pairs:
        assert viewer_path.is_file(), f"{label}: the viewer it serves is missing at {viewer_path}"
        want = set(re.findall(r"fetch\('(/[a-z_]+)", viewer_path.read_text()))
        assert want, f"{label}: no fetch() found in {viewer_path}; the pattern is stale"
        assert not (want - have), \
            f"{label} serves a viewer fetching endpoints it does not define: {sorted(want - have)}"
        fetched |= want
    # (a `missing = set(); assert not missing` pair stood here -- an assertion that could never
    #  fail, left behind when the second viewer was retired. The live check is `want - have` in
    #  the loop above; ruff F841 on its unused `served` is what surfaced it.)
    return sorted(fetched)


def test_the_tools_menu_never_links_to_a_route_that_is_not_served():
    """The menu is injected into EVERY page, so a link with no handler is a 404 one click from
    everywhere. Read statically from the source: the page routes are registered inside
    `build_app(bundle)`, which the import-time app in `_load_server()` has not run, so asking
    the live app would say every one of them is missing. /arch was added 2026-09-06."""
    src = (HERE / "replay_server.py").read_text()
    menu = src[src.index("def _tools_menu_html"):]
    menu = menu[:menu.index("\ndef ")]
    # GA-380: the menu's hrefs are RELATIVE now, so the app works under a path prefix. Parsed in
    # that spelling, and the set is asserted NON-EMPTY: with the old absolute pattern this check
    # would have found nothing and passed vacuously, which is the shape it exists to catch.
    # digits included: a re-added link with a digit in its name (scene3d was one) would otherwise be
    # skipped in silence -- the same vacuity this check exists to catch, one character narrower.
    # ATTRIBUTES MAY PRECEDE href. The pattern used to require `<a href=` with nothing between,
    # so the moment a link gained an id -- `<a id="liveLink" href="dash">` -- it vanished from
    # the parse and this check quietly stopped covering it. `[^>]*?` before the href is what
    # makes the parse about links rather than about attribute order.
    linked = {"/" + h.rstrip("/") if h != "./" else "/"
              for h in re.findall(r'<a [^>]*?href="([a-z0-9_/-]*|\./)"', menu)}
    # NEW, LIVE, LOAD and BASELINE REPLAY. The bundle picker lives on the Load page.
    # The floor exists to catch a
    # pattern that has gone stale and matches nothing, so it tracks the real count.
    assert len(linked) >= 3, f"the menu parse found almost nothing ({linked}); the pattern is stale"
    # Both spellings: the page routes are hung on `m.app` inside build_app, the start page and
    # /dash on the bare `app` in another function. Matching only one of them made this check
    # report /dash as unserved when it has been served all along.
    declared = set(re.findall(r'@(?:m\.)?app\.(?:get|post)\("(/[a-z_]*)"', src)) | {"/"}
    declared |= set(re.findall(r'app\.mount\("(/[a-z0-9_-]+)"', src))
    assert "/baseline-replay" in linked, "baseline replay disappeared from the Tools menu"
    missing = linked - declared
    assert not missing, f"the tools menu links routes nothing registers: {sorted(missing)}"
    # /arch was asserted here by name until 2026-09-10. It is an EXTENSION page now, so naming it
    # would put a deployment's page in the generic suite -- and the property it stood for is no
    # longer a thing to check at all: extension links and extension routes are built from the same
    # Page objects, so they cannot drift. What still CAN drift is the static list above, and that
    # is what the assertions keep. The extension's own pages are covered on its side.
    assert "/dash" in linked and "/dash" in declared, "the dashboard lost its own link"


def test_no_duplicate_routes():
    """F811: /logs was registered twice; Starlette keeps the first, so the second
    handler never served and half the code implementing /logs was dead."""
    paths = [r.path for r in _load_server().app.routes if hasattr(r, "path")]
    dupes = {p for p in paths if paths.count(p) > 1}
    assert not dupes, f"duplicate route registrations (only the first serves): {sorted(dupes)}"


def test_crops_dir_never_created_inside_output_dir():
    """Rule 12: a tool that inspects an artefact must not write to it.

    The old code ran CROPS_DIR.mkdir() unconditionally against OUTPUT_DIR, so
    pointing GRAPH_API_OUTPUT_DIR at a run bundle -- the documented mechanism --
    would have created cropped_images/ inside a citable bundle.

    Driven by GRAPH_API_OUTPUT_DIR so it actually exercises the branch instead of
    depending on where this happens to be run from.
    """
    # (a) a bundle-shaped dir that already has crops/: resolve to it, create nothing
    with tempfile.TemporaryDirectory() as bundle:
        b = Path(bundle)
        (b / "crops").mkdir()
        before = set(p.name for p in b.iterdir())
        mod = _load_server(output_dir=b)
        assert mod.CROPS_DIR == b / "crops", \
            f"must resolve to the bundle's own crops dir, got {mod.CROPS_DIR}"
        assert set(p.name for p in b.iterdir()) == before, \
            f"created something inside the artefact: {set(p.name for p in b.iterdir()) - before}"

    # (b) a dir with no crops dir at all: must still create nothing inside it
    with tempfile.TemporaryDirectory() as bare:
        b = Path(bare)
        mod = _load_server(output_dir=b)
        assert list(b.iterdir()) == [], \
            f"created something inside the artefact: {[p.name for p in b.iterdir()]}"
        assert mod.CROPS_DIR.is_dir(), "fallback crops dir must exist so /crops can mount"
        assert b not in mod.CROPS_DIR.parents and mod.CROPS_DIR != b, \
            f"fallback must be outside OUTPUT_DIR, got {mod.CROPS_DIR}"


def test_output_dir_follows_the_environment_and_never_this_source_directory():
    """OUTPUT_DIR must come from the environment, and must never be the dashboard's own directory.

    WHAT THIS CHECK USED TO SAY, and why it was retired. It asserted that OUTPUT_DIR must not
    start with "/DATA/GRAPH-API", because at the time that checkout was a REMEDY SOURCE and the
    run data lived elsewhere. On 2026-09-10 the owner ruled that /DATA/GRAPH-API is the
    authoritative workspace root: runs/ holds the bundles, results/ holds the scratch. The moment
    /DATA/GRAPH-API/runs/latest existed the old assertion began REFUSING the correct answer --
    rule 78, a policy change can freeze a check on refuse, and a refusal reads as rigour.

    WHAT SURVIVES IS THE PROPERTY, not the path. FD-31 was never about which directory was
    forbidden; it was that OUTPUT_DIR silently became the dashboard's own SOURCE directory and the
    crops mkdir wrote into it. That is still a defect under any root, so it is what is asserted
    here, together with the thing that makes a root swap safe at all: the value FOLLOWS the
    environment rather than a literal in the file.
    """
    import tempfile
    from pathlib import Path as _P

    src = (HERE / "server.py").read_text()
    # An absolute deployment path in the source is wrong whichever deployment it names: it is what
    # made the value survive a root change without anyone noticing.
    hits = [ln.strip() for ln in src.splitlines()
            if "/DATA/" in ln and not ln.strip().startswith("#")]
    assert not hits, f"server.py hardcodes a deployment path: {hits}"

    with tempfile.TemporaryDirectory() as td:
        runs = _P(td) / "runs"
        (runs / "latest").mkdir(parents=True)
        saved = {k: os.environ.get(k) for k in ("GRAPH_API_RUNS_DIR", "GRAPH_API_OUTPUT_DIR")}
        try:
            os.environ.pop("GRAPH_API_OUTPUT_DIR", None)
            os.environ["GRAPH_API_RUNS_DIR"] = str(runs)
            for m in ("server", "dash_env"):
                sys.modules.pop(m, None)
            mod = _load_server()
            assert mod.OUTPUT_DIR == runs / "latest", \
                f"OUTPUT_DIR did not follow GRAPH_API_RUNS_DIR: {mod.OUTPUT_DIR}"
            # the FD-31 defect itself, under any root
            assert _P(mod.OUTPUT_DIR).resolve() != HERE.resolve(), \
                "OUTPUT_DIR is the dashboard's own source directory (FD-31)"
        finally:
            for k, v in saved.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
            for m in ("server", "dash_env"):
                sys.modules.pop(m, None)


def test_no_health_component_reports_itself_active_unconditionally():
    """Rule 2: assert the identity of what answered, never that something answered.

    components["bridge"] was hardcoded active:True with details "Port 8080 Active".
    It reported the health of THIS process -- necessarily up if it is answering --
    under the key the viewer renders as the bridge, so the panel showed the bridge
    green whether or not the bridge was running.

    The defect is `True` with nothing tested, NOT the literal itself: the perception
    and object_manager entries also write active:True, but inside a branch on a log
    mtime, which is a real probe. So flag only an assignment sitting at the top level
    of the handler, guarded by no `if` and no `try`.
    """
    tree = ast.parse((HERE / "server.py").read_text())
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "get_pipeline_health")

    def is_bare_true_assign(stmt):
        # A BARE assignment at the handler's top level: no `if`, no `try` above it.
        # Statements that are themselves If/Try are probes and are not examined.
        if not isinstance(stmt, ast.Assign) or not isinstance(stmt.value, ast.Dict):
            return False
        return any(
            isinstance(k, ast.Constant) and k.value == "active"
            and isinstance(v, ast.Constant) and v.value is True
            for k, v in zip(stmt.value.keys, stmt.value.values)
        )

    unguarded = [ast.unparse(stmt) for stmt in fn.body if is_bare_true_assign(stmt)]
    assert not unguarded, \
        f"health component reports active:True with nothing probed: {unguarded}"


# GRAPH-API is the CONSOLIDATED checkout since 2026-09-10; the vendored submodule is retired.
# Resolved the same way found/hooks.py and found/probes.py do, so the three agree.
VENDOR = Path(os.environ.get("GRAPH_API_ROOT", str(HERE.parents[1]))) / "lost3dsg"


_STUB_ROOTS = {"rclpy", "cv2", "cv_bridge", "sensor_msgs", "std_msgs", "geometry_msgs", "lost3dsg",
               "habitat_sim", "box_view", "config"}


def _purge_modules(before):
    """Drop the stubs a test installed and the modules it loaded under test. A stub left in
    sys.modules (rclpy, cv2, config...) breaks unrelated tests in the same session. Only
    these names: dropping numpy re-imports its C extension, which refuses ("cannot load
    module more than once per process")."""
    for name in list(sys.modules):
        if name.split(".")[0] in _STUB_ROOTS or name.endswith("_under_test"):
            if name in before:
                sys.modules[name] = before[name]
            else:
                del sys.modules[name]


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bridge_objects_carry_the_admission_grade_and_the_log_is_read_incrementally():
    """GA-102 / GA-40 / GA-221 on the vendored bridge, loaded with replay_server's ROS stubs.

    /persistent_perception stamps each object with the grade of the admission row its `link`
    row points at; two objects that share a label get their OWN records (the label-keyed
    map handed both the last one); and hook_decisions.jsonl is filtered as bytes and read
    from the last offset, so a poll after the log grew parses only the new lines and a
    half-written tail waits for its newline."""
    def adm(did, grade, label):
        return json.dumps({"kind": "admission", "object": label, "outcome": "admit",
                           "annotation": {"decision_id": did, "verdict": {"grade": grade}}})

    def link(oid, did, label):
        return json.dumps({"kind": "link", "object": oid, "decision_id": did, "label": label})

    noise = json.dumps({"kind": "merge_refused", "outcome": "decline"})
    before, prev = dict(sys.modules), os.environ.get("GRAPH_API_OUTPUT_DIR")
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        (out / "persistent_perception.json").write_text(json.dumps([
            {"object_id": "obj_a", "label": "chair", "bbox": {}},
            {"object_id": "obj_b", "label": "chair", "bbox": {}},
            {"object_id": "obj_c", "label": "lamp", "bbox": {}}]))
        log = out / "hook_decisions.jsonl"
        log.write_text("\n".join([adm("d1", "admit", "chair"), noise, link("obj_a", "d1", "chair"),
                                  adm("d2", "decline", "chair"), link("obj_b", "d2", "chair")]) + "\n")
        os.environ["GRAPH_API_OUTPUT_DIR"] = d
        try:
            rs = _load_module(HERE / "replay_server.py", "replay_server_under_test")
            rs._install_ros_stubs()
            m = rs._load_bridge()

            assert [o["grade"] for o in m.persistent_perception()] == ["admit", "decline", None]
            assert len(m._DECISIONS_CACHE["records"]) == 4, "the merge_refused row was parsed"
            assert m._DECISIONS_CACHE["skipped"] == 1
            g = m.graph_data(request=None)
            dids = {n["id"]: ((n.get("decision") or {}).get("annotation") or {}).get("decision_id")
                    for n in g["objects"]}
            assert dids == {"n_obj_a": "d1", "n_obj_b": "d2", "n_obj_c": None}, dids
            assert g["admission_summary"]["skipped_records"] == 1
            assert len(g["admission_summary"]["rejected"]) == 1, "the noise row's outcome was graded"

            offset = m._DECISIONS_CACHE["offset"]
            with log.open("a") as f:
                f.write(adm("d3", "hold", "lamp")[:12])          # a write in progress
            assert len(m._decision_records()) == 4
            assert m._DECISIONS_CACHE["offset"] == offset, "the half line was consumed"
            with log.open("a") as f:
                f.write(adm("d3", "hold", "lamp")[12:] + "\n" + link("obj_c", "d3", "lamp") + "\n")
            assert len(m._decision_records()) == 6
            assert [o["grade"] for o in m.persistent_perception()] == ["admit", "decline", "hold"]
        finally:
            if prev is None:
                os.environ.pop("GRAPH_API_OUTPUT_DIR", None)
            else:
                os.environ["GRAPH_API_OUTPUT_DIR"] = prev
            _purge_modules(before)


def test_feed_host_grade_toggles_filter_and_count():
    """GA-102 on the feed host: the four grade layers filter what draw_belief receives and
    the HUD count beside each is per grade -- or None (rendered "n/a") when the bridge sent
    no grade at all, which is a different statement from 0."""
    import types
    before = dict(sys.modules)
    try:
        hab = types.ModuleType("habitat_sim")
        hab.agent = types.SimpleNamespace(ActionSpec=object, ActuationSpec=object,
                                          AgentConfiguration=object)
        hab.SensorType = types.SimpleNamespace(COLOR=0, DEPTH=1)
        sys.modules["habitat_sim"] = hab
        box = types.ModuleType("box_view")
        box.BOX_EDGES, box.box_corners_map, box.project_visible = [], None, None
        sys.modules["box_view"] = box
        cfg = types.ModuleType("config")
        cfg.CFG, cfg.CFG_PATH = {"habitat": {}}, None
        sys.modules["config"] = cfg
        # habitat_feed_host imports siblings from its own directory; loading by file path does
        # not put that directory on sys.path, so this check failed on import. (It used to name
        # adaptive_hold, removed with the sampling policy on 2026-09-11.)
        sys.path.insert(0, str(VENDOR / "test"))
        try:
            h = _load_module(VENDOR / "test/habitat_feed_host.py", "feed_host_under_test")
        finally:
            sys.path.remove(str(VENDOR / "test"))

        belief = [{"grade": "admit"}, {"grade": "hold"}, {"grade": "decline"},
                  {"grade": "no_grounds"}, {"grade": "decline"}, {"grade": None}, {"label": "x"}]
        layers = dict(h.LAYERS, admitted=True, held=False, declined=False, nogrounds=True)
        kept = [o.get("grade") for o in h.visible_belief(belief, layers)]
        assert kept == ["admit", "no_grounds", None, None], kept   # ungraded is never hidden
        assert h.grade_counts(belief) == {"admitted": 1, "held": 1, "declined": 2, "nogrounds": 1}
        assert h.grade_counts([{"label": "chair"}, {"label": "lamp"}]) is None
        assert h.grade_counts([]) is None
    finally:
        _purge_modules(before)


def _replay_server():
    return _load_module(HERE / "replay_server.py", "replay_server_under_test")


def test_replay_reads_no_live_service():
    """2026-09-07: a replay instance pinned to run H answered /walls_view and /feed_layers from
    the LIVE run's bridge and feed host (live: true, enabled HABITAT WINDOW buttons on an archived
    run's page). In replay mode neither route may open a socket at all."""
    import urllib.request
    rs = _replay_server()
    with tempfile.TemporaryDirectory() as td:
        b = Path(td) / "20260101_000000_test"
        b.mkdir()
        (b / "persistent_perception.json").write_text("[]")
        before = dict(sys.modules)
        real = urllib.request.urlopen
        def refuse(*a, **k):
            raise AssertionError(f"network call in replay: {a[0]}")
        urllib.request.urlopen = refuse
        try:
            rs.MODE.update(mode="replay", why="test")
            m = rs.build_app(b)
            ep = {r.path: r.endpoint for r in m.app.router.routes if hasattr(r, "endpoint")}
            walls = json.loads(bytes(ep["/walls_view"]().body))
            assert walls["live"] is False and "replay" in walls["why"], walls
            layers = json.loads(bytes(ep["/feed_layers"]().body))
            assert layers["live"] is False and layers["layers"] is None, layers
        finally:
            urllib.request.urlopen = real
            os.environ.pop("GRAPH_API_OUTPUT_DIR", None)
            _purge_modules(before)


def test_discovered_bridge_port_survives_an_empty_runs_dir():
    """resolve_bundle raises SystemExit on an EMPTY runs dir; `except Exception` did not catch
    it, and the same escape killed the mode-follower thread."""
    rs = _replay_server()
    with tempfile.TemporaryDirectory() as td:
        rs.RUNS_ROOT = Path(td)
        assert rs.discovered_bridge_port() is None


def test_explicit_mode_flag_pins_the_mode():
    """--mode replay went live 15 s after start because the follower ran in every mode."""
    src = (HERE / "replay_server.py").read_text()
    main = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "main")
    guarded = [n for n in ast.walk(main) if isinstance(n, ast.If)
               and ast.unparse(n.test).replace('"', "'") == "args.mode == 'auto'"
               and any("_follow_mode()" in ast.unparse(st) for st in n.body)]
    assert len(guarded) == 1, "the follower must start only under --mode auto"
    assert ast.unparse(main).count("_follow_mode()") == 1


def test_live_app_serves_what_the_tools_menu_links():
    """Rule 19: the tools menu linked /bundles and /replay and posted /start_rviz; in the live
    app all three fell through the catch-all to a bridge that has none (404)."""
    rs = _replay_server()
    with tempfile.TemporaryDirectory() as td:
        app = rs.build_live_app(Path(td))
    paths = {r.path for r in app.router.routes if hasattr(r, "endpoint")}
    linked = set(re.findall(r"(?:href=\"|fetch\(')(/[a-z0-9_]+)", rs.TOOLS_MENU_TEMPLATE))
    missing = {p for p in linked if p not in paths and p != "/dash"} - {"/"}
    assert not missing, f"tools menu targets with no live route: {sorted(missing)}"
    assert {"/bundles", "/start_rviz", "/replay"} <= paths


def test_live_proxy_follows_a_run_started_after_the_dashboard(monkeypatch, tmp_path):
    import io
    import urllib.request
    from fastapi.testclient import TestClient

    rs = _replay_server()
    rs.BRIDGE_URL = "http://127.0.0.1:8081"
    monkeypatch.setattr(rs, "discovered_bridge_port", lambda: 18042)
    urls = []

    def open_response(request, **_kwargs):
        urls.append(request.full_url)
        response = io.BytesIO(b'{"objects": [1]}')
        response.status = 200
        response.headers = {"Content-Type": "application/json"}
        return response

    monkeypatch.setattr(urllib.request, "urlopen", open_response)
    with TestClient(rs.build_live_app(tmp_path)) as client:
        response = client.get("/graph_data")
    assert response.status_code == 200
    assert response.json() == {"objects": [1]}
    assert urls == ["http://127.0.0.1:18042/graph_data"]


def test_live_camera_stream_closes_when_bridge_truncates_chunked_response(monkeypatch, tmp_path):
    import http.client
    import urllib.request
    from fastapi.testclient import TestClient

    class Upstream:
        status = 200
        headers = {"Content-Type": "multipart/x-mixed-replace; boundary=frame"}
        closed = False
        reads = 0

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.closed = True

        def read1(self, _size):
            self.reads += 1
            if self.reads == 1:
                return b"--frame\r\nContent-Type: image/jpeg\r\n\r\nframe\r\n"
            raise http.client.IncompleteRead(b"")

    upstream = Upstream()
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_args, **_kwargs: upstream)
    rs = _replay_server()
    monkeypatch.setattr(rs, "discovered_bridge_port", lambda: None)
    app = rs.build_live_app(tmp_path)
    with TestClient(app) as client:
        response = client.get("/feed")
    assert response.status_code == 200
    assert response.content.endswith(b"frame\r\n")
    assert upstream.closed


def test_live_nonstream_truncation_returns_an_explicit_bridge_error(monkeypatch, tmp_path):
    import http.client
    import urllib.request
    from fastapi.testclient import TestClient

    class Upstream:
        status = 200
        headers = {"Content-Type": "application/json"}
        closed = False

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.closed = True

        def read(self):
            raise http.client.IncompleteRead(b'{"objects":')

    upstream = Upstream()
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_args, **_kwargs: upstream)
    rs = _replay_server()
    monkeypatch.setattr(rs, "discovered_bridge_port", lambda: None)
    with TestClient(rs.build_live_app(tmp_path)) as client:
        response = client.get("/graph_data")
    assert response.status_code == 503
    assert "IncompleteRead" in response.json()["error"]
    assert upstream.closed


def test_rviz_button_targets_acquisition_through_shared_service(monkeypatch):
    from types import SimpleNamespace
    from graphapi_cli import viewer
    rs = _replay_server()
    row = {"operation_id": "acquisition-id"}
    seen = {}
    monkeypatch.setattr(viewer, "acquisition", lambda workspace: row)

    def launch(root, env, selected, *, detach):
        seen.update(row=selected, detach=detach)
        return {"started": True, "operation_id": selected["operation_id"]}

    monkeypatch.setattr(viewer, "start", launch)
    with tempfile.TemporaryDirectory() as td:
        app = rs.build_live_app(Path(td))
        endpoint = next(route.endpoint for route in app.routes if route.path == "/start_rviz")
        result = endpoint(SimpleNamespace(client=SimpleNamespace(host="127.0.0.1")))
    assert result["operation_id"] == "acquisition-id"
    assert seen == {"row": row, "detach": True}


def test_rviz_button_reports_startup_failure(monkeypatch):
    from types import SimpleNamespace
    from graphapi_cli import viewer
    rs = _replay_server()

    def missing(workspace):
        raise ValueError("RViz requires exactly one active acquisition; found 0")

    monkeypatch.setattr(viewer, "acquisition", missing)
    with tempfile.TemporaryDirectory() as td:
        app = rs.build_live_app(Path(td))
        endpoint = next(route.endpoint for route in app.routes if route.path == "/start_rviz")
        result = endpoint(SimpleNamespace(client=SimpleNamespace(host="127.0.0.1")))
    assert result.status_code == 409
    assert json.loads(result.body)["started"] is False
    assert "found 0" in json.loads(result.body)["reason"]


def test_rviz_button_only_accepts_local_requests(monkeypatch):
    from types import SimpleNamespace
    from graphapi_cli import viewer
    rs = _replay_server()

    def unexpected(workspace):
        raise AssertionError("remote request must not launch Docker")

    monkeypatch.setattr(viewer, "acquisition", unexpected)
    with tempfile.TemporaryDirectory() as td:
        app = rs.build_live_app(Path(td))
        endpoint = next(route.endpoint for route in app.routes if route.path == "/start_rviz")
        result = endpoint(SimpleNamespace(client=SimpleNamespace(host="192.0.2.1")))
    assert result.status_code == 403


def test_replay_verdicts_are_keyed_the_way_the_page_reads_them():
    """GA-239 changed object_verdicts' shape; /replay/verdicts passed it through and the page
    counted its four keys as four objects (0/0/0/0 on every bundle). One grade per label where
    the label got one; ambiguous labels named, not resolved."""
    rs = _replay_server()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        b = root / "20260101_000000_test"
        b.mkdir()
        (b / "persistent_perception.json").write_text("[]")

        def adm(did, grade, obj):
            return json.dumps({"kind": "admission", "t": 1.0, "object": obj,
                               "annotation": {"decision_id": did, "verdict": {"grade": grade}}})
        (b / "hook_decisions.jsonl").write_text("\n".join([
            adm("d1", "admit", "chair#1"), adm("d2", "decline", "chair#1"), adm("d3", "hold", "lamp#1"),
            json.dumps({"kind": "link", "decision_id": "d3", "object": "obj_x"})]) + "\n")
        before = dict(sys.modules)
        prev_runs = os.environ.get("GRAPH_API_RUNS_DIR")
        os.environ["GRAPH_API_RUNS_DIR"] = str(root)          # replay_view reads it at import
        sys.modules.pop("replay_view", None)
        try:
            rs.MODE.update(mode="replay", why="test")
            m = rs.build_app(b)
            ep = {r.path: r.endpoint for r in m.app.router.routes if hasattr(r, "endpoint")}
            out = json.loads(bytes(ep["/replay/verdicts/{bundle}"](b.name).body))
            assert out["verdicts"] == {"lamp#1": "hold"}, out
            assert out["ambiguous"] == ["chair#1"] and out["by_object"] == {"obj_x": "hold"}, out
        finally:
            os.environ.pop("GRAPH_API_OUTPUT_DIR", None)
            if prev_runs is None:
                os.environ.pop("GRAPH_API_RUNS_DIR", None)
            else:
                os.environ["GRAPH_API_RUNS_DIR"] = prev_runs
            sys.modules.pop("replay_view", None)
            _purge_modules(before)


def test_runs_root_follows_the_environment_like_its_siblings():
    """GA-380: RUNS_ROOT was the literal laptop path, so a container rendered an EMPTY bundle picker
    and /load_bundle refused every name (owner, 2026-09-08, on the public copy). Asserted by
    EXECUTING the module with the variable set -- the earlier version of this check asserted a value
    the test itself had just assigned to the module, which could not have failed."""
    import importlib.util as _il
    prev = os.environ.get("GRAPH_API_RUNS_DIR")
    with tempfile.TemporaryDirectory() as td:
        os.environ["GRAPH_API_RUNS_DIR"] = td
        before = dict(sys.modules)
        try:
            spec = _il.spec_from_file_location("rs_env_probe", HERE / "replay_server.py")
            mod = _il.module_from_spec(spec)
            spec.loader.exec_module(mod)
            assert str(mod.RUNS_ROOT) == td, (str(mod.RUNS_ROOT), td)
        finally:
            if prev is None:
                os.environ.pop("GRAPH_API_RUNS_DIR", None)
            else:
                os.environ["GRAPH_API_RUNS_DIR"] = prev
            _purge_modules(before)
    # And with nothing set it falls back to the documented default, which is deliberately NOT a
    # deployment's path any more: the dashboard now ships upstream, so an unset checkout must get a
    # directory beside ITS OWN tree and an empty bundle picker, rather than silently reading runs
    # that belong to whoever happens to have a directory at a hardcoded location.
    before = dict(sys.modules)
    prev_root = os.environ.get("GRAPH_API_ROOT")
    try:
        os.environ["GRAPH_API_ROOT"] = "/tmp/some-graph-api-checkout"
        spec = _il.spec_from_file_location("rs_env_probe2", HERE / "replay_server.py")
        mod = _il.module_from_spec(spec)
        spec.loader.exec_module(mod)
        expected = Path(os.environ.get("WORKSPACE_ROOT", "/tmp/some-graph-api-checkout")) / "results"
        assert mod.RUNS_ROOT == expected, str(mod.RUNS_ROOT)
        assert str(mod.RUNS_ROOT).startswith(str(expected.parent)), \
            "the default must follow this tree, not a deployment; that is what lets it ship"
    finally:
        if prev_root is None:
            os.environ.pop("GRAPH_API_ROOT", None)
        else:
            os.environ["GRAPH_API_ROOT"] = prev_root
        _purge_modules(before)


def test_the_legacy_readers_environment_entry_can_actually_fire():
    """GA-380: the first fix put the environment-aware candidate SECOND, behind a hardcoded path that
    exists on this machine, so the variable could never change the answer and the fix was untestable
    here -- a remedy placed behind the thing it was meant to replace. An explicitly set
    GRAPH_API_RUNS_DIR must now win; unset, the old order must stand unchanged."""
    prev_out = os.environ.pop("GRAPH_API_OUTPUT_DIR", None)
    prev_runs = os.environ.get("GRAPH_API_RUNS_DIR")
    try:
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "latest").mkdir()
            os.environ["GRAPH_API_RUNS_DIR"] = td
            mod = _load_server()
            assert str(mod.OUTPUT_DIR) == str(Path(td) / "latest"), str(mod.OUTPUT_DIR)
        os.environ.pop("GRAPH_API_RUNS_DIR", None)
        mod = _load_server()
        # With the variable unset AND no candidate on disk -- a fresh checkout of the repository
        # that ships this dashboard -- OUTPUT_DIR is the neutral no-run directory. It must NOT be
        # this file's own directory: that is the FD-31 defect, where OUTPUT_DIR silently became the
        # dashboard SOURCE tree and the crops mkdir wrote into it. Asserted as "not the source",
        # which is the property, rather than "not /tmp", which was a proxy for it that stopped
        # being true the day the neutral fallback was added.
        assert Path(mod.OUTPUT_DIR) != Path(mod.HERE), \
            f"OUTPUT_DIR fell back to the dashboard's own source directory: {mod.OUTPUT_DIR}"
        assert Path(mod.HERE) not in Path(mod.OUTPUT_DIR).parents, str(mod.OUTPUT_DIR)
    finally:
        if prev_runs is None:
            os.environ.pop("GRAPH_API_RUNS_DIR", None)
        else:
            os.environ["GRAPH_API_RUNS_DIR"] = prev_runs
        if prev_out is not None:
            os.environ["GRAPH_API_OUTPUT_DIR"] = prev_out


def test_transport_bar_is_served_in_both_modes_and_pollers_blocked_only_in_replay():
    """GA-345: live and replay were two pages. One bar now rides both: the live page gets the
    bar with a LIVE state and keeps its pollers; the replay page gets the bar plus the poller
    blocker. The viewer's five pollers that would overwrite a scrubbed frame (logs, heartbeat, BEV +
    metrics cells, graph, health) stand back on window.REPLAY_DETACHED as their FIRST statement --
    asserted per function, because a bare count passed with two of three guards deleted -- and a
    frame younger than 3 s is never cached (it may be mid-write)."""
    import time as _time

    from fastapi.testclient import TestClient
    rs = _replay_server()
    with tempfile.TemporaryDirectory() as td:
        b = Path(td) / "20260101_000000_test"
        (b / "frames").mkdir(parents=True)
        (b / "persistent_perception.json").write_text("[]")
        (b / "frames" / "1700000000_000000000.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        # replay_view reads GRAPH_API_RUNS_DIR at import; it is imported lazily on the first /replay/*
        # request, so the env must be set and any earlier import dropped before that request.
        prev_runs = os.environ.get("GRAPH_API_RUNS_DIR")
        os.environ["GRAPH_API_RUNS_DIR"] = td
        # both spellings: loose module and package module, whichever an extension imported first
        _rv = ("replay_view", f"{__package__}.replay_view" if __package__ else "replay_view")
        parked = {k: sys.modules.pop(k) for k in _rv if k in sys.modules}
        before = dict(sys.modules)
        try:
            rs.RUNS_ROOT = Path(td)
            rs.MODE.update(mode="replay", why="test")
            m = rs.build_app(b)
            c = TestClient(m.app)
            replay = c.get("/dash").text
            rs.MODE.update(mode="live", why="test")
            live = c.get("/dash").text
            for page, mode in ((replay, "replay"), (live, "live")):
                assert 'id="rLive"' in page and "dash-scrub" in page, f"no transport bar on the {mode} page"
                for fn in ("updateLogs", "updateBEV", "refreshGraph", "updateHealthStatus"):
                    # 2026-12-01 WangZX: accept a parameter list. refreshGraph gained `showBusy = false`
                    # and the empty-parens pattern then failed on a guard that was in fact present.
                    assert re.search(r"function %s\([^)]*\) \{\s*\n\s*if \(window\.REPLAY_DETACHED\) return;" % fn, page), \
                        f"{mode}: viewer poller {fn} lacks the detach guard as its first statement"
                assert re.search(r"function checkFeedHeartbeat\(\) \{[^}]*?if \(window\.REPLAY_DETACHED\) \{ heartbeatPaused = true; return; \}", page, re.S), \
                    f"{mode}: the heartbeat must pause on detach and reset its clock on re-attach"
            assert "__replayBlocked" in replay and "__replayBlocked" not in live, "the poller blocker is replay-only"
            assert "DASH_MODE='live'" in live and "DASH_MODE='replay'" in replay
            # Owner 2026-09-08: the private infra link is printed unless DASH_PUBLIC is set.
            # 2026-09-10: the host is no longer written in the source — it comes from
            # DASH_INFRA_URL — so all THREE states are asserted. The old check only covered
            # "printed" and "not printed for a public copy", which a hardcoded host satisfies
            # just as well as a configured one; unset-means-no-link is the state that proves
            # the host left the file.
            assert "INFRA" not in live, "no infra link when DASH_INFRA_URL is unset"
            os.environ["DASH_INFRA_URL"] = "https://infra.example.invalid:7443/"
            try:
                configured = c.get("/dash").text
            finally:
                os.environ.pop("DASH_INFRA_URL", None)
            assert "INFRA" in configured and "infra.example.invalid" in configured, \
                "a configured infra URL must appear in the menu"
            assert "__INTERNAL_LINKS__" not in live
            try:
                from found.dashboard import dash_ext
            except ImportError:
                import dash_ext
            os.environ["DASH_PUBLIC"] = "1"
            try:
                pub = c.get("/dash").text
            finally:
                os.environ.pop("DASH_PUBLIC", None)
            assert "INFRA" not in pub and "__INTERNAL_LINKS__" not in pub
            # owner 2026-09-08 (via ARIA): a PUBLIC deployment's start page offers no launch section;
            # a lab-host dashboard in replay mode (started before a run) keeps it -- that is where it is needed
            rs.MODE.update(mode="replay", why="test")
            assert "Start a new run" in c.get("/").text
            os.environ["DASH_PUBLIC"] = "1"
            try:
                start = c.get("/").text
            finally:
                os.environ.pop("DASH_PUBLIC", None)
            # THE RECORDED-RUN LIST IS NOT ON THIS PAGE ANY MORE (owner 2026-09-11): NEW opens
            # the configure-and-launch form and nothing else, and the runs are on LOAD. So the
            # PUBLIC start page, which also has no launch section, is left with neither -- and
            # that is only acceptable because LOAD is still reachable from the menu for a public
            # deployment. Asserted here, or a later edit could drop that link and leave a public
            # reader with no way to reach any run at all.
            assert "Start a new run" not in start, "a public deployment must not offer a launch"
            assert "Open a recorded run" not in start, "the run list moved to the LOAD page"
            assert 'href="bundles"' in pub, \
                "a public deployment has no start-page run list, so LOAD is its only way to a run"
            # the crop ticker is NAMED (so it is greppable and its guard is assertable) but must NOT
            # be blocked in replay: that is the one mode where it is needed, because the graph
            # version never changes there and a crop that failed once would stay missing
            assert "function refreshCropBackgrounds()" in replay
            assert "'refreshCropBackgrounds'" not in replay, "the crop retry must not be in the replay blocker"
            assert re.search(r"function refreshCropBackgrounds\(\) \{\s*\n\s*if \(window\.REPLAY_DETACHED\) return;", replay), \
                "the crop retry must still stand back while a live page is scrubbed"
            # the mode reason is stamped by every probe, not only on a transition (a sticky "pick"
            # left every live tab ignoring the end of the run)
            follower = re.search(r"def _follow_mode.*?threading\.Thread", (HERE / "replay_server.py").read_text(), re.S).group(0)
            assert follower.count('by="probe"') == 2, "the follower must stamp the reason on every probe"
            # /mode_info says WHO moved the mode, so a live tab can ignore another tab's bundle pick
            assert json.loads(c.get("/mode_info").text).get("by") is not None
            # GA-379: exactly ONE route per retained-perception path. The bridge defines both, and a
            # second registration is never served -- FastAPI answers with the first match, which
            # would be the bridge's stub-node reply instead of the relay to the running node.
            for path in ("/last_perception/meta", "/last_perception.jpg"):
                n = sum(1 for r in m.app.router.routes if getattr(r, "path", None) == path)
                assert n == 1, f"{path} is registered {n} times; the first match wins"
            # GA-379: the two failures must not share one sentence. In REPLAY there is no second
            # feed at all; LIVE with a dead bridge has one and it is broken, and telling a live
            # viewer "no second feed in a replay" is a transport failure wearing a mode's clothes.
            rs.MODE.update(mode="replay", why="test")
            body = json.loads(c.get("/last_perception/meta").text)
            assert body.get("available") is False and body.get("mode") == "replay" \
                and "replay" in body.get("error", ""), body
            rs.MODE.update(mode="live", why="test")
            body = json.loads(c.get("/last_perception/meta").text)
            assert body.get("mode") == "live" and "did not answer" in body.get("error", "") \
                and "replay" not in body.get("error", ""), body
            # and the page must READ that body rather than throw the reason away on the status
            assert "meta.error ||" in live, "the pane discards the server's reason"
            assert "twoFeedMode = meta.mode" in live, "the switch never follows a mode change"
            # owner 2026-09-08: the 3D scene has no window of its own -- no menu link, and the page
            # the tab's iframe loads carries no nested tools menu of its own
            assert 'href="/scene3d"' not in live and 'href="/scene3d"' not in replay
            assert 'id="scene3dMaxBtn"' in live and 'id="scene3dMaxBtn"' in replay
            scene = c.get("/scene3d").text
            assert 'id="toolsMenu"' not in scene, "the scene page must not nest a second tools menu inside the tab"
            # the framed scene forwards Escape to the parent: key events do not cross the boundary,
            # so without this the overlay could not be closed once the scene had focus
            assert "window.parent.toggleScene3dMax" in scene, "the scene page must forward Escape to the parent"
            # the tab switcher must drop the maximize state, or a programmatic switch pins the
            # overlay and its backdrop over another tab
            assert re.search(r"function switchTab\(tabId\) \{.*?SCENE3D_MAXIMIZED && tabId !== 'scene3d'\) toggleScene3dMax\(false\)",
                             live, re.S), "switchTab must clear the maximized overlay"
            # GA-399: a bundle can be UPLOADED, so every string it carries is untrusted text rendered
            # into an authenticated page. Scanned as a CLASS rather than as the four sites found by
            # hand: any interpolation of a bundle-derived field into markup must go through escHtml.
            # The first version of this check matched ONE assignment shape with a case-sensitive
            # keyword list, so it passed while TWELVE siblings in the same two templates stayed raw,
            # one of them a link address. Checking names is checking the wrong thing: the guarantee
            # is STRUCTURAL. Every panel that renders bundle data must build it with the escaping
            # tag `h`, where substitutions are escaped by DEFAULT and markup is opted in with raw().
            import re as _re
            assert "function h(strings, ...vals)" in live and "function raw(s)" in live, \
                "the escaping tag is gone; substitutions are no longer escaped by default"
            for fn in ("showNodeDetails", "showEdgeDetails"):
                i = live.index("function %s" % fn)
                body = live[i:i + 9000]
                assert ".innerHTML = h`" in body, f"{fn} builds markup without the escaping tag"
            # and no panel may go back to an untagged template that interpolates anything
            for m in _re.finditer(r"\.innerHTML\s*=\s*`", live):
                seg = live[max(0, m.start() - 300):m.start()]
                assert "function renderRoomLegend" in seg or "${" not in live[m.end():m.end() + 400], \
                    "an untagged template with substitutions is building markup again"
            # every raw() must be greppable and deliberate, not a wildcard
            assert live.count("raw(") >= 4, "the markup opt-outs disappeared; check what replaced them"
            # AND the tag must only ever be an OPENING delimiter. Prefixing a CLOSING backtick pushes
            # a literal "h" into the rendered text, which happened 13 times while this was written
            # and shows up as a stray character rather than as an error.
            # Scoped to the two builders and to non-comment lines: the first version scanned the
            # whole page and matched a backtick used as PROSE QUOTING inside a comment, failing on
            # correct code -- a check reading prose as code, the same fault the scene page's own
            # self-check had earlier tonight.
            for fn in ("showNodeDetails", "showEdgeDetails"):
                i = live.index("function %s" % fn)
                seg = "\n".join(ln for ln in live[i:i + 9000].split("\n")
                                 if not ln.strip().startswith("//"))
                for m in _re.finditer(r"h`", seg):
                    lead = seg[max(0, m.start() - 24):m.start()]
                    assert _re.search(r"(\$\{|\(|\?|:|=|&&|\|\||,|^)\s*(raw\()?\s*$", lead), \
                        f"{fn}: an 'h' is prefixed to a CLOSING backtick and renders as a stray letter: ...{lead[-20:]!r}"
            # and no markup substitution may be left unwrapped inside a tagged template
            assert "${raw(" in live, "the nested-markup wrappers are gone"
            assert "${escHtml(roomId)}" in live, "the room cell renders its id unescaped"
            # GA-380: every URL the SCRIPTS build must carry the path prefix, because the proxy that
            # adapts this app to a path prefix can only rewrite literal src="/ and fetch('/. One helper per
            # script, not a copy per site -- three inline copies is how the fourth and fifth sites
            # were missed. The trailing-slash strip matters: at the start page the path is "/" or
            # "/<prefix>/", and without it the result was "//dash", which a browser reads as a HOST.
            for page_src, where in ((replay, "replay"), (live, "live")):
                assert "const PFX = location.pathname" in page_src, f"{where}: no prefix helper"
                assert "replace(new RegExp('/+$'), '')" in page_src, f"{where}: no trailing-slash strip"
                assert "feed.src = PFX + '/replay/frame/" in page_src, f"{where}: frame URL not prefixed"
                assert "= '/replay/frame/'" not in page_src and "src = '/feed" not in page_src, \
                    f"{where}: an unprefixed image URL remains"
                # the viewer page builds URLs at runtime too -- the feed re-source and every crop
                # thumbnail. Measured on the public copy: the feed died and the crops 404ed.
                assert "img.src = PFX + '/feed" in page_src, f"{where}: the feed re-source is unprefixed"
                # every crop URL the page builds must be prefixed: scan each occurrence rather than
                # counting, so one unprefixed site among several cannot hide behind the others
                for m in re.finditer(r"'/crop/'", page_src):
                    lead = page_src[max(0, m.start() - 60):m.start()]
                    assert "PFX + (" in lead, f"{where}: a crop URL is built without the prefix"
            # GA-398: a bundle that cannot be replayed says so ON THE ROW. "No frames" and "empty"
            # are DIFFERENT tags on purpose: the 26 August archives have no frames because that era
            # wrote none, and one of them is the only citable run in the project.
            assert "_bundle_tag" in (HERE / "replay_server.py").read_text()
            # the fixture HAS one frame, so it must not be tagged empty; a name with nothing behind
            # it must be. Both directions, so the tag cannot be a constant.
            # THREE elements: (machine, short tag, long title). The machine came first when
            # bundles began arriving from other hosts; this check was written against the
            # two-element shape and failed on a tuple that was correct. Indexed by position
            # with the shape asserted, so the next element added here fails loudly rather than
            # silently shifting what "the short tag" means.
            tag_frames = rs._bundle_tag("20260101_000000_test")
            assert len(tag_frames) == 3, tag_frames
            assert tag_frames[1].startswith("1 frames"), tag_frames
            assert "no detections.jsonl" in tag_frames[2], tag_frames
            (Path(td) / "20260101_000001_bare").mkdir()
            tag_empty = rs._bundle_tag("20260101_000001_bare")
            assert len(tag_empty) == 3, tag_empty
            assert tag_empty[1].startswith("EMPTY"), tag_empty
            assert "aborted launch or a mapping-only run" in tag_empty[2], tag_empty
            start_page = c.get("/").text
            assert "location.href = location.pathname.replace" in start_page, \
                "the start page still navigates to an absolute /dash"
            # GA-380: run the SAME assertion over every page this server serves. Three sites survived
            # two sweeps by living in files the check never re-entered: the start page's resume link,
            # the replay page's back link, and its log window. A per-page check is why they hid.
            for path, name in (("/", "start page"), ("/dash", "dashboard"), ("/replay", "replay page")):
                page = c.get(path).text
                assert 'href="/' not in page, f"{name}: an absolute link navigates to the site root"
                assert "= '/replay/" not in page, f"{name}: an unprefixed /replay/ URL is built here"
            # owner 2026-09-08 (via ARIA): a public copy's menu drops the links that need a live stack
            os.environ["DASH_PUBLIC"] = "1"
            try:
                pubmenu = c.get("/dash").text
            finally:
                os.environ.pop("DASH_PUBLIC", None)
            # the filter's strings and the template's hrefs must move together: a stale filter entry
            # silently re-exposes a link the owner ordered removed, and nothing errors
            for dead in ('href="./"', 'href="dash"', 'href="replay"'):
                assert dead not in pubmenu, f"public menu still offers {dead}"
            assert 'href="bundles"' in pubmenu, "a public copy keeps the links that work offline"
            # An EXTENSION's pages used to be named here, so the menu could offer a page the app had
            # not installed. Both are built from the same Page objects now, and this asserts the seam
            # in BOTH directions: absent without an extension, present with one. A check that only
            # looked for the links would pass on a dashboard that hard-coded them again.
            assert 'href="blockers"' not in pubmenu and 'href="arch"' not in pubmenu, \
                "an extension page is in the menu with no extension registered"
            _saved_ext = dash_ext.extension()
            try:
                dash_ext.register(dash_ext.Extension(pages=[
                    dash_ext.Page("widgets", lambda b: "<p>w</p>", menu_label="WIDGETS"),
                    dash_ext.Page("quiet", lambda b: "<p>q</p>")]))
                withext = c.get("/dash").text
                assert 'href="widgets"' in withext, "a registered page is missing from the menu"
                assert "WIDGETS" in withext, "the menu label is not the one the extension gave"
                assert 'href="quiet"' not in withext, \
                    "a page with no menu_label must exist without being advertised"
            finally:
                dash_ext.register(_saved_ext)
            assert 'href="dash"' in live, "a lab instance keeps every link"
            # and every menu href is relative, or the app breaks under a path prefix
            assert 'href="/' not in live, "an absolute menu href is back; it will navigate to the site root"
            # THE POST-PICK NAVIGATION MOVED WITH THE PICKER. It was in the tools menu's
            # LOAD button; the menu has no picker since the 2026-09-11 restructure, so the
            # check follows it to the LOAD page, where a bundle is chosen now. Still asserted
            # RELATIVE ('dash', not '/dash') -- that is the property, and it is what lets the
            # app work under a path prefix.
            _bi = (HERE / "bundle_index.py").read_text()
            assert "location.href = 'dash'" in _bi, "the post-pick navigation is absolute again"
            assert "location.href = '/dash'" not in _bi, "the post-pick navigation is absolute again"
            rs.MODE.update(mode="replay", why="test")
            url = "/replay/frame/20260101_000000_test/1700000000_000000000.jpg"
            r = c.get(url)
            assert r.status_code == 200, (r.status_code, r.text[:200])
            assert r.headers["cache-control"] == "no-store"
            old = _time.time() - 60
            os.utime(b / "frames" / "1700000000_000000000.jpg", (old, old))
            assert c.get(url).headers["cache-control"].startswith("public")
        finally:
            os.environ.pop("GRAPH_API_OUTPUT_DIR", None)
            if prev_runs is None:
                os.environ.pop("GRAPH_API_RUNS_DIR", None)
            else:
                os.environ["GRAPH_API_RUNS_DIR"] = prev_runs
            _purge_modules(before)
            sys.modules.update(parked)


def test_only_directories_named_like_a_run_are_served():
    """A directory that is not a run must not be listed, and must never become "latest".

    `resolve_bundle` orders runs lexicographically because "the names are timestamps". On
    2026-09-10 a tree migration left `_volume_output_backup_20260910` beside the runs; "_" is
    0x5F and every digit is 0x3x, so it sorted LAST and the dashboard adopted it as the newest
    run. It has no run_metadata.json, so the 3D tab's mesh request 404'd and the banner named a
    backup folder as the run being served.

    BOTH DIRECTIONS, and the intruder is placed where it actually did damage -- sorting after a
    real run. A filter checked only against names it rejects proves nothing about the ones it
    must keep.
    """
    import tempfile
    from pathlib import Path as _P

    import replay_server as _rs

    with tempfile.TemporaryDirectory() as td:
        root = _P(td)
        for name in ("20260910_141811_hm3d_00861", "20260910_170036_hm3d_00861"):
            (root / name / "logs").mkdir(parents=True)
            (root / name / "room.json").write_text("{}")
        # sorts AFTER every digit, which is exactly how it won
        (root / "_volume_output_backup_20260910").mkdir()
        (root / "_volume_output_backup_20260910" / "room.json").write_text("{}")
        (root / "notes").mkdir()                       # no timestamp at all
        (root / "latest").symlink_to(root / "20260910_170036_hm3d_00861")

        old_root = _rs.RUNS_ROOT
        try:
            _rs.RUNS_ROOT = root
            names = _rs._bundle_names()
            assert names == ["20260910_170036_hm3d_00861", "20260910_141811_hm3d_00861"], names
            # and "latest" resolves to the newest REAL run, not the intruder
            got = _rs.resolve_bundle("latest")
            assert got is not None and got.name == "20260910_170036_hm3d_00861", got
            # the predicate itself, both ways
            assert _rs.is_run_dir(root / "20260910_141811_hm3d_00861")
            assert not _rs.is_run_dir(root / "_volume_output_backup_20260910")
            assert not _rs.is_run_dir(root / "notes")
            assert not _rs.is_run_dir(root / "latest"), "a symlink is not a run directory"
        finally:
            _rs.RUNS_ROOT = old_root


def test_the_ros_stub_covers_every_ros_import_the_bridge_makes():
    """The in-process bridge must not be able to grow an import the stub has never heard of.

    WHY THIS EXISTS. replay_server loads graph_api_bridge IN THIS PROCESS to reuse its routes,
    with `_install_ros_stubs()` standing in for ROS. The bridge is another lane's file, so it
    grows imports on its own schedule, and the stub only learns about them when the dashboard
    STOPS STARTING. That happened on 2026-09-11: a `from rclpy.qos import DurabilityPolicy,
    HistoryPolicy, QoSProfile, ReliabilityPolicy` landed upstream and the dashboard died with
    "No module named 'rclpy.qos'; 'rclpy' is not a package" -- which reads like a broken ROS
    install, not like a stub that is one module behind.

    ASSERTED AGAINST THE BRIDGE'S OWN SOURCE, so the next such import fails here, in a test
    that names the missing module, instead of at start-up in a message that misdirects. The
    NAMES are checked too, not just the module: `from X import a, b` fails on a stub module
    that lacks the attributes, which is a different failure from a missing module.
    """
    import ast
    import importlib.util as _ilv

    # Loaded the same way the viewer check loads it, and for the same reason: this file must
    # read the module it is testing, not a second copy that could differ.
    _spec = _ilv.spec_from_file_location("rs_stub_probe", HERE / "replay_server.py")
    _rs = _ilv.module_from_spec(_spec)
    _spec.loader.exec_module(_rs)

    src = _rs.BRIDGE.read_text()
    tree = ast.parse(src)
    # Only the ROS-side imports: those are what the stub exists to replace. cv2 and cv_bridge
    # are in the same family and already stubbed, so they are checked with them.
    ROSY = ("rclpy", "sensor_msgs", "geometry_msgs", "std_msgs", "nav_msgs",
            "visualization_msgs", "cv_bridge", "cv2", "lost3dsg", "tf2_ros", "builtin_interfaces")
    # MODULE LEVEL ONLY -- `tree.body`, not `ast.walk`. An import at the top of the file must
    # resolve for the module to import at all, which is what the stub has to satisfy. An import
    # inside a function is a different promise: the bridge guards `tf2_ros` and `rclpy.time`
    # behind try/except precisely so the overlay degrades when TF is absent (graph_api_bridge.py
    # :243, "Optional on purpose"). Requiring those would make this check demand stubs for the
    # things the bridge already handles being without -- a stricter test that is wrong.
    need = {}
    for n in tree.body:
        if isinstance(n, ast.ImportFrom) and n.module:
            root = n.module.split(".")[0]
            if root in ROSY:
                need.setdefault(n.module, set()).update(a.name for a in n.names)
        elif isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split(".")[0] in ROSY:
                    need.setdefault(a.name, set())
    assert need, "no ROS imports found in the bridge; this check is reading the wrong file"

    _rs._install_ros_stubs()
    missing_mod, missing_name = [], []
    for mod_name, names in sorted(need.items()):
        m = sys.modules.get(mod_name)
        if m is None:
            missing_mod.append(mod_name)
            continue
        for nm in sorted(names):
            if not hasattr(m, nm):
                missing_name.append(f"{mod_name}.{nm}")
    assert not missing_mod, (
        "the bridge imports ROS modules the dashboard's stub does not provide, so the "
        f"dashboard will not start: {missing_mod}")
    assert not missing_name, (
        "the stub provides these modules but not the names imported from them, so "
        f"`from X import ...` will fail: {missing_name}")
    print(f"  ros stub: covers {len(need)} ROS modules the bridge imports")


def test_an_empty_timeline_names_this_runs_reason_not_a_generic_one():
    """A bundle with no frames must say WHY THIS bundle has none, from its own record.

    The page used to state one reason for all of them -- "a mapping-only run writes none".
    That was the wrong answer for 20260910_141811_hm3d_00861, which detected for 87 minutes
    with `archive.per_detection` false, and the wrong reason sent the reader to the run
    instead of to the config. The reason now comes from run_metadata.json, which records the
    RESOLVED value (owner ruling 16).

    EXERCISED WHERE THE ANSWER IS PRESENT, all three states. A reader tested only on the
    bundle that says nothing proves nothing about the two that do.
    """
    import json as _json
    import tempfile
    from pathlib import Path as _P

    with tempfile.TemporaryDirectory() as td:
        root = _P(td)

        def bundle(name, per_detection, n_frames=0):
            d = root / name
            (d / "frames").mkdir(parents=True)
            for i in range(n_frames):
                # a 1x1 JPEG, so _jpeg_size finds real dimensions rather than (0, 0)
                (d / "frames" / f"{1000 + i}.jpg").write_bytes(bytes.fromhex(
                    "ffd8ffe000104a46494600010100000100010000ffdb004300"
                    + "08" * 64 +
                    "ffc0000b080001000101011100ffc40014000100000000000000000000000000000000"
                    "03ffda0008010100003f0037ffd9"))
            if per_detection is not None:
                (d / "run_metadata.json").write_text(_json.dumps({
                    "resolved_config": {"effective_config": {"archive.per_detection": per_detection}}}))
            return d

        bundle("off", False)
        bundle("on", True, n_frames=2)
        bundle("silent", None)

        import replay_view as rv
        old = rv.RUNS_DIR
        try:
            rv.RUNS_DIR = root
            assert rv.frame_index("off")["archiving"] is False
            assert rv.frame_index("on")["archiving"] is True
            # a bundle that records nothing must say NOTHING, not False: "archiving was off"
            # is a claim, and every bundle before 2026-09-08 would have it made about it.
            assert rv.frame_index("silent")["archiving"] is None
            # a metadata file that exists but is corrupt is also "does not say"
            (root / "silent" / "run_metadata.json").write_text("{not json")
            assert rv.frame_index("silent")["archiving"] is None
        finally:
            rv.RUNS_DIR = old

    # and the PAGE branches on it: three distinct sentences, none of them the old blanket one
    src = _P(__file__).with_name("replay_server.py").read_text()
    i = src.find("function armTransport")
    assert i != -1, "armTransport is gone; this check is looking at the wrong page"
    arm = src[i - 900:i + 1400]
    assert "IDX.archiving === false" in arm and "IDX.archiving === true" in arm, \
        "the empty-timeline message does not read the bundle's own archiving flag"
    assert "archive.per_detection was off" in arm, "the settings reason is not offered"
    # IDX must be ASSIGNED, or every branch reads undefined and the blanket sentence wins again.
    # ANCHORED TO THE START OF THE LINE: the first version asked only whether the text "IDX = d;"
    # appeared, and a mutation that commented the line out still contained it -- the check passed
    # on the broken tree. A substring test cannot tell live code from a comment.
    assert re.search(r"^\s*IDX = d;", src, re.M), \
        "the index payload is never stored (or the assignment is commented out), so archiving is undefined"


def test_the_bundle_tag_says_which_machine_recorded_it():
    """A picker can hold bundles from two machines only if each row says which one made it.

    Until 2026-09-10 no bundle recorded the machine at all, so a reader comparing a local run with
    a remote one could not have noticed they were different systems (found by the experiment lane
    syncing a second machine's runs). Three cases, and the third is the one that matters: a bundle
    with no `machine` key must SAY it is not recorded, never be assumed local -- a bundle that does
    not say is not a bundle from here.
    """
    import json as _json
    import socket as _sock
    rs = _replay_server()
    prev = os.environ.get("GRAPH_API_RUNS_DIR")
    with tempfile.TemporaryDirectory() as td:
        os.environ["GRAPH_API_RUNS_DIR"] = td
        before = dict(sys.modules)
        try:
            rs.RUNS_ROOT = Path(td)
            here = _sock.gethostname()
            for name, machine in (("20260101_000000_local", here),
                                  ("20260101_000001_remote", "somewhere-else"),
                                  ("20260101_000002_old", None)):
                d = Path(td) / name
                d.mkdir()
                meta = {"run_id": name}
                if machine:
                    meta["machine"] = machine
                (d / "run_metadata.json").write_text(_json.dumps(meta))
            rs._load_bundle_index().RUNS_DIR = Path(td)
            # THREE elements: (machine, short tag, long title). This check was written when the
            # machine was a PREFIX on the short tag and unpacked two; the machine is its own
            # element now, so unpacking two raised ValueError on a correct return. The
            # assertions below were already aimed at the right thing, they just had the wrong
            # name bound to it.
            local_m, local_s, local_l = rs._bundle_tag("20260101_000000_local")
            remote_m, remote_s, remote_l = rs._bundle_tag("20260101_000001_remote")
            old_m, old_s, old_l = rs._bundle_tag("20260101_000002_old")
            # THE MACHINE IS ITS OWN COLUMN (owner 2026-09-11), so it is the bare name, not a
            # bracketed prefix on the tag. The bracket form was the previous design and this
            # check still asserted it. Every case is named, including this machine -- "no
            # marking" used to mean both "recorded here" and "nobody recorded one", which is
            # the ambiguity the column removes.
            assert remote_m == "somewhere-else", remote_m
            assert "not this machine" in remote_l, remote_l
            # a run recorded HERE names this host rather than being left blank
            assert local_m == here, (local_m, here)
            assert here in local_l, local_l
            # and an OLD bundle says it does not know, rather than reading as local
            # "?" and not "": a blank column cannot be told apart from a column with nothing
            # to say, which is the ambiguity this column was added to remove.
            assert old_m == "?", old_m
            assert "not recorded" in old_l, old_l
            assert here not in old_l, "a bundle with no machine key must not read as this machine"
        finally:
            if prev is None:
                os.environ.pop("GRAPH_API_RUNS_DIR", None)
            else:
                os.environ["GRAPH_API_RUNS_DIR"] = prev
            _purge_modules(before)



def test_the_sidebar_is_closed_on_load_and_can_be_clicked_away():
    """Two defects in one style attribute, and neither is visible by reading it left to right.

    `#toolsPanel` carried `display:none` AND, forty characters later, `display:flex`. The last
    declaration wins, so the sidebar was open on every page load while the code comment beside it
    said its own `display:none` kept it shut. CSS decides that, not reading order, so the check
    counts the declarations rather than looking for the one it hopes is there.

    The panel also has to close when the reader clicks the page instead of the menu.
    """
    whole = (HERE / "replay_server.py").read_text()
    # SCOPE IT TO THE TEMPLATE. The first draft searched the whole file for
    # `document.addEventListener('click'` and matched an unrelated one in the BEV declutter
    # block, then asserted about that. A check that reads the wrong region is a check that
    # answers a question nobody asked.
    src = whole[whole.index("TOOLS_MENU_TEMPLATE = "):]
    src = src[:src.index('\n"""', src.index('"""') + 3)]
    i = src.index('<div id="toolsPanel"')
    style = src[src.index('style="', i) + 7:src.index('">', i)]
    decls = [d.strip() for d in style.split(";") if d.strip().startswith("display")]
    assert len(decls) == 1, f"#toolsPanel declares display {len(decls)} times: {decls}"
    assert decls[0].replace(" ", "") == "display:none", \
        f"the sidebar is not closed on load: {decls[0]}"
    # It must still be able to OPEN as a flex column, or the fix above closes it forever.
    assert "flex-direction:column" in style.replace(" ", "").replace("\n", "")
    assert "p.style.display = 'flex'" in src or "'none' : 'flex'" in src, \
        "nothing reopens the panel"
    # And a click outside it closes it (owner 2026-09-11). `toolsMenu` wraps the panel AND the
    # hamburger, so the containment test must name the WRAPPER: testing against the panel alone
    # would close the sidebar on the press that opened it.
    assert "document.addEventListener('click'" in src, "no outside-click handler"
    outside = src[src.index("document.addEventListener('click'"):]
    outside = outside[:outside.index("});")]
    assert "toolsMenu" in outside and "contains(e.target)" in outside, outside


def test_the_log_panel_shows_every_source_not_just_the_loudest():
    """The terminal merges several log files. Every one that has content must appear in it.

    TWICE this panel has shown ONE source and looked like a broken feed. The mechanism is the
    same both times: `_line_stamp` carries the last stamp it saw so a traceback line stays
    attached to the message above it, and that carry used to survive from one FILE to the next.
    MEASURED on 20260911_184539: launch.log carries a ROS stamp on 355 of 400 lines while
    feed_host.log and system_health.log carry NONE, so those two inherited launch.log's final
    stamp, sorted to the very end, and the tail cut kept nothing else. Before launch.log was
    added to the order the same carry started at 0.0 and system_health won instead.

    The fixture reproduces exactly that shape -- one stamped source, two stampless ones -- and
    asserts what the panel is FOR, which is the merge. Asserting only "some lines came back"
    is what let this ship twice.
    """
    from fastapi.testclient import TestClient
    rs = _replay_server()
    with tempfile.TemporaryDirectory() as td:
        b = Path(td) / "20260101_000000_test"
        (b / "frames").mkdir(parents=True)
        (b / "persistent_perception.json").write_text("[]")
        logs = b / "logs"
        logs.mkdir()
        # STAMPED, and chatty: 800 lines inside two seconds, the way a ros2 launch log runs.
        (logs / "launch.log").write_text("".join(
            f"[object_manager_6.py-4] [INFO] [178900000{i % 10}.{i:09d}] [om6]: cycle {i}\n"
            for i in range(800)))
        # STAMPLESS, both of them, exactly like the real files.
        (logs / "feed_host.log").write_text("".join(
            f"[feed] frame {i} rendered\n" for i in range(300)))
        (logs / "system_health.log").write_text("".join(
            f"=== health sample {i} ===\n" for i in range(300)))
        prev_runs = os.environ.get("GRAPH_API_RUNS_DIR")
        os.environ["GRAPH_API_RUNS_DIR"] = td
        _rv = ("replay_view", f"{__package__}.replay_view" if __package__ else "replay_view")
        parked = {k: sys.modules.pop(k) for k in _rv if k in sys.modules}
        before = dict(sys.modules)
        try:
            rs.RUNS_ROOT = Path(td)
            rs.MODE.update(mode="replay", why="test")
            m = rs.build_app(b)
            got = TestClient(m.app).get("/logs?lines=400").json()
            lines = got.get("logs") or []
            assert len(lines) > 0, f"the panel returned nothing: {got}"
            tags = collections.Counter(
                ln.split("]")[0].lstrip("[") for ln in lines if ln.startswith("["))
            # 2026-11-26 WangZX: launch.log lines are tagged by the node that wrote them, so the launch
            # source of this fixture (every line from object_manager_6.py) shows as `object_manager`.
            for want in ("object_manager", "feed_host", "system_health"):
                assert tags.get(want), (
                    f"{want} is missing from the merged panel; it showed {dict(tags)}")
            # And no single source may own the window: that is the failure wearing its
            # other face, and a floor of one line each would satisfy the loop above.
            assert max(tags.values()) < len(lines), f"one source took everything: {dict(tags)}"
            assert max(tags.values()) <= 0.9 * len(lines), \
                f"one source took {max(tags.values())} of {len(lines)} lines: {dict(tags)}"
        finally:
            if prev_runs is None:
                os.environ.pop("GRAPH_API_RUNS_DIR", None)
            else:
                os.environ["GRAPH_API_RUNS_DIR"] = prev_runs
            _purge_modules(before)
            sys.modules.update(parked)


# *****
# Date: 2026-12-01
# Editor: WangZX
# Remark: The live catch-all asks discovered_bridge_port() before forwarding EVERY request, and that walked
#         the whole operation registry (~700 ms measured with 306 records), so the viewer's BEV poll queued
#         behind half a second of registry scan per fetch. The answer is cached now: one lookup per
#         DISCOVERY_TTL_S, and invalidate_bridge_discovery() forces the next one.
# *****
def test_bridge_port_discovery_is_cached_instead_of_scanned_per_request():
    rs = _load_module(HERE / "replay_server.py", "replay_server_ttl_under_test")
    calls = []

    def fake_active_run():
        calls.append(1)
        return {"ports": {"BRIDGE_PORT": 18000, "FEED_CTRL_PORT": 18002}}

    rs._managed_active_run = fake_active_run
    rs._DISCOVERY.update(at=None, port=None, feed_host=None)
    assert rs.discovered_bridge_port() == 18000 and len(calls) == 1
    for _ in range(5):
        assert rs.discovered_bridge_port() == 18000
    assert len(calls) == 1, "a cached hit must not walk the registry again"
    assert rs._INPROC["feed_host"] == "http://127.0.0.1:18002", "the feed side effect survives the cache"
    rs.invalidate_bridge_discovery()
    assert rs.discovered_bridge_port() == 18000 and len(calls) == 2



# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: OVON multi-episode sweep on the start page: request parsing (bounds, fixed seed, memory name, path),
#         the run_episodes arguments and the detached controller argv, progress parsing, loopback-only routes,
#         and the form elements the page script reads.
# *****
def test_sweep_request_parsing_and_arguments():
    rs = _replay_server()
    params, why = rs.parse_sweep_request({"sample": "3", "repeats": 2, "episodes": "/data/ovon/hm3d/"})
    assert why is None and params == {"sample": 3, "repeats": 2, "seed": None, "memory": "default",
                                      "freeze": False, "episodes": "/data/ovon/hm3d", "dry_run": False,
                                      "protocol": "hybrid", "frontend": "task",    # 2026-12-18: frontend
                                      "observe": "", "benchmark": ""}
    assert not {"--protocol", "--detector", "--focus-confirmation"} & set(rs.sweep_arguments(params, "/r/out"))
    args = rs.sweep_arguments(params, "/r/out")
    assert args[:2] == ["run", "--episodes"] and "--seed" not in args and "--memory-freeze" not in args
    assert args[args.index("--sample") + 1] == "3" and args[args.index("--repeats") + 1] == "2"
    fixed, _ = rs.parse_sweep_request({"seed": "417617", "memory": "p3v4",
                                       "memory_freeze": True, "episodes": "/x"})
    args = rs.sweep_arguments(fixed, "/r/out")
    assert args[args.index("--seed") + 1] == "417617" and "--memory-freeze" in args
    assert args[args.index("--memory") + 1] == "p3v4"
    for bad in ({"sample": 0}, {"sample": 51}, {"repeats": "x"}, {"seed": "abc"},
                {"seed": -1}, {"memory": "a b"}, {"episodes": "rel/path"},
                {"episodes": "/a:/b"}):
        params, why = rs.parse_sweep_request(dict({"episodes": "/x"}, **bad))
        assert params is None and why, bad
    # 2026-12-14 WangZX: the seed box is used whenever it is filled; empty = a new random draw
    assert rs.parse_sweep_request({"seed": "12", "episodes": "/x"})[0]["seed"] == 12
    assert rs.parse_sweep_request({"seed": " ", "fixed_seed": True, "episodes": "/x"})[0]["seed"] is None


# *****
# Date: 2026-12-16
# Editor: WangZX
# Remark: Evaluation protocol / perception frontend of the sweep reach run_episodes, bad values are refused,
#         and the page has the controls its script reads (2026-12-18: frontend replaced detector + focus).
# *****
def test_sweep_protocol_and_frontend_options():
    # 2026-12-18 WangZX: one perception frontend choice (task | boxer | vlm) replaced detector + focus confirmation
    rs = _replay_server()
    params, why = rs.parse_sweep_request({"episodes": "/x", "protocol": "ovon", "frontend": "boxer"})
    assert why is None and (params["protocol"], params["frontend"]) == ("ovon", "boxer")
    args = rs.sweep_arguments(params, "/r/out")
    assert args[args.index("--protocol") + 1] == "ovon" and args[args.index("--frontend") + 1] == "boxer"
    assert not {"--detector", "--focus-confirmation"} & set(args)
    assert rs.parse_sweep_request({"episodes": "/x"})[0]["frontend"] == "task"              # ours by default
    assert rs.parse_sweep_request({"episodes": "/x", "detector": "boxer"})[0]["frontend"] == "boxer"   # old API
    assert rs.parse_sweep_request({"episodes": "/x", "frontend": "vlm"})[0]["frontend"] == "vlm"
    for bad in ({"protocol": "habitat"}, {"frontend": "owl"}):
        params, why = rs.parse_sweep_request(dict({"episodes": "/x"}, **bad))
        assert params is None and why, bad
    page = rs._start_page_html([], None, "live", "")
    for element in ('id="sw_protocol"', 'id="sw_frontend"', 'onchange="toggleFrontend()"',
                    '<option value="task" selected>', '<option value="boxer">', '<option value="vlm">'):
        assert element in page, element
    assert 'id="sw_detector"' not in page and 'id="sw_focus"' not in page
    assert "function toggleFrontend" in rs.START_PAGE_JS and "frontend: val('sw_frontend')" in rs.START_PAGE_JS
    assert "protocol: val('sw_protocol')" in rs.START_PAGE_JS and "sw_focus" not in rs.START_PAGE_JS


def test_sweep_observe_wait_is_a_choice_with_full_vlm_only():
    # 2026-12-18 WangZX: observe wait checkbox, honoured only with the full VLM frontend
    rs = _replay_server()
    on = rs.parse_sweep_request({"episodes": "/x", "frontend": "vlm", "observe_wait": True})[0]
    off = rs.parse_sweep_request({"episodes": "/x", "frontend": "vlm"})[0]
    ours = rs.parse_sweep_request({"episodes": "/x", "frontend": "task", "observe_wait": False})[0]
    assert (on["observe"], off["observe"], ours["observe"]) == ("on", "off", "")
    args = rs.sweep_arguments(on, "/r/out")
    assert args[args.index("--observe-wait") + 1] == "on"
    assert args_off_has(rs.sweep_arguments(off, "/r/out"), "off")
    assert "--observe-wait" not in rs.sweep_arguments(ours, "/r/out")          # the run config value
    page = rs._start_page_html([], None, "live", "")
    assert 'id="sw_observe"' in page and 'id="sw_observe_hint"' in page
    box = page[page.index('id="sw_observe"'):page.index('>observe wait<')]
    assert "disabled" in box                                                    # ours is the default frontend
    assert "observe_wait: document.getElementById('sw_observe').checked" in rs.START_PAGE_JS
    assert "box.disabled = !full" in rs.START_PAGE_JS
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "config").mkdir()
        (Path(td) / "config" / "graphapi.yaml").write_text("task: {objectnav: {observe_wait: {enabled: true}}}\n")
        assert rs.config_observe_wait(td) is True
        assert rs.config_observe_wait(Path(td) / "missing") is None


def args_off_has(args, value):
    return args[args.index("--observe-wait") + 1] == value


# *****
# Date: 2026-12-18
# Editor: WangZX
# Remark: Compare with benchmark: OVON only, a known comparison set, scenes capped by its size, no seed; the runner
#         gets --benchmark results/ovon-comparison/NAME --limit N instead of --sample / --seed. The page shows the
#         option inside the OVON box and the script locks the seed controls while it is ticked.
# *****
def test_sweep_compare_with_benchmark(monkeypatch):
    rs = _replay_server()
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / rs.BENCHMARK_DIR
        for name, count in (("pilot", 5), ("eight", 8)):
            (base / name).mkdir(parents=True)
            (base / name / "manifest.json").write_text(json.dumps(
                {"split": "val_unseen", "episodes": [{"scene_id": "s", "episode_id": str(i), "target": "t"}
                                                     for i in range(count)]}))
        (base / "pilot" / "dagger").mkdir()
        (base / "pilot" / "dagger" / "episodes.json").write_text("[]")
        (base / "runtime_only").mkdir()                                   # no manifest: not a set
        monkeypatch.setattr(rs, "GRAPH_API_ROOT", Path(td))
        sets = rs.benchmark_sets()
        assert [(b["name"], b["episodes"], b["methods"]) for b in sets] == [("eight", 8, []),
                                                                             ("pilot", 5, ["DAgRL"])]
        params, why = rs.parse_sweep_request({"episodes": "/x", "protocol": "ovon", "benchmark": "pilot",
                                              "sample": 3, "repeats": 2, "seed": "77"})
        assert why is None and params["benchmark"] == "pilot" and params["seed"] is None
        args = rs.sweep_arguments(params, "/r/out")
        assert args[args.index("--benchmark") + 1] == str(rs.BENCHMARK_DIR / "pilot")
        assert args[args.index("--limit") + 1] == "3" and args[args.index("--repeats") + 1] == "2"
        assert "--sample" not in args and "--seed" not in args
        for bad in ({"benchmark": "pilot"},                               # hybrid evaluation
                    {"benchmark": "nope", "protocol": "ovon"},
                    {"benchmark": "../pilot", "protocol": "ovon"},
                    {"benchmark": "pilot", "protocol": "ovon", "sample": 6}):  # more than the set has
            params, why = rs.parse_sweep_request(dict({"episodes": "/x"}, **bad))
            assert params is None and why, bad
        assert rs.parse_sweep_request({"episodes": "/x", "protocol": "ovon"})[0]["benchmark"] == ""
        page = rs._start_page_html([], None, "live", "")
    for element in ('id="sw_bench_box" hidden', 'id="sw_bench"', 'id="sw_bench_set"', 'data-n="5"',
                    'onchange="toggleBench()"', 'id="sw_seed_new"', 'id="sw_seed_last"', 'id="sw_sample_hint"'):
        assert element in page, element
    js = rs.START_PAGE_JS
    assert "function toggleBench" in js and "box.hidden = !ovon" in js
    assert "benchmark: benchSelected() ? val('sw_bench_set') : ''" in js
    p = rs.sweep_progress(["benchmark: pilot (val_unseen) -> hm3d_00815:4745, hm3d_00847:3040",
                           "[1/2] 4745 run 1/1 ..."])
    assert p["benchmark"] == "pilot" and p["episodes"] == "hm3d_00815:4745, hm3d_00847:3040"


def test_sweep_command_is_a_detached_controller_with_the_episodes_mounted(monkeypatch):
    rs = _replay_server()
    from graphapi_cli import bootstrap
    seen = {}

    def fake(root, env, arguments, *, name, operation, executable="python3"):
        seen.update(arguments=arguments, name=name, operation=operation, executable=executable)
        return ["docker", "run", "--rm", "--init", "--name", name, "graphapi-cli:latest", *arguments]

    monkeypatch.setattr(bootstrap, "controller_command", fake)
    params, _ = rs.parse_sweep_request({"sample": 5, "repeats": 1, "episodes": "/data/ovon/hm3d"})
    cmd = rs.sweep_command(Path("/repo"), {}, params, "graphapi-ovon-sweep-1", "/repo/results/ovon/dash_1")
    assert cmd[:5] == ["docker", "run", "-d", "-v", "/data/ovon/hm3d:/data/ovon/hm3d:ro"]
    assert seen["executable"] == "bash" and seen["name"] == seen["operation"] == "graphapi-ovon-sweep-1"
    script = seen["arguments"][1]
    assert "tools.ovon.run_episodes" in script and "sweep.log" in script
    assert seen["arguments"][3] == "/repo/results/ovon/dash_1" and seen["arguments"][4] == "run"


def test_sweep_progress_reads_the_run_episodes_log():
    rs = _replay_server()
    lines = ["memory: shared", "sample: seed 417617 -> hm3d_00861:12, hm3d_00800:3  (repeat this draw with "
             "--seed 417617)", "[1/4] 12 run 1/2 ...", "      success=1 spl=0.5", "[2/4] 12 run 2/2 ..."]
    p = rs.sweep_progress(lines)
    assert p["seed"] == 417617 and p["done"] == 2 and p["total"] == 4 and p["repeat"] == "2/2"
    assert p["episodes"].startswith("hm3d_00861:12")


def test_sweep_routes_are_loopback_only_and_the_form_is_served(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    rs = _replay_server()
    monkeypatch.setattr(rs.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("a remote request must not reach Docker")))
    remote = SimpleNamespace(client=SimpleNamespace(host="192.0.2.1"))
    with tempfile.TemporaryDirectory() as td:
        app = rs.build_live_app(Path(td))
        routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
        assert {"/start_sweep", "/sweep_status", "/stop_sweep"} <= set(routes)
        assert asyncio.run(routes["/start_sweep"](remote)).status_code == 403
        assert routes["/stop_sweep"](remote).status_code == 403
    html = rs._start_page_html([], None, "live", "")
    for element in ("f_onmode", "sweepBox", "sw_sample", "sw_repeats", "sw_seed", "sw_memory",
                    "sw_freeze", "sw_episodes", "stopSweepBtn", "sweepLog", "sceneBox", "targetOne",
                    "sweepCharts", "chScore", "chSpl"):                  # 2026-12-14 WangZX: charts
        assert f'id="{element}"' in html, element
    # 2026-12-14 WangZX: a '\\n' written as '\n' in the Python string broke a JS string literal and with it
    # the whole start page script (no node in the image, so: no line may leave a quote open)
    open_quotes = [line for line in rs.START_PAGE_JS.splitlines()
                   if not line.strip().startswith("//") and line.count("'") % 2]
    assert not open_quotes, open_quotes
    for path in re.findall(r"fetch\('(/[a-z_]+)'", rs.START_PAGE_JS):
        assert path in routes or path in ("/load_bundle", "/delete_bundle"), path
    assert "sweepShown = {runs: s.runs" in rs.START_PAGE_JS and "renderSweepCharts(sweepShown.runs" in rs.START_PAGE_JS   # 2026-12-18 WangZX


def test_stop_sweep_signals_once(monkeypatch, tmp_path):
    # 2026-12-18 WangZX: a repeated STOP SWEEP must not send a second SIGINT (it aborted the sim cleanup)
    from types import SimpleNamespace
    rs = _replay_server()
    kills = []
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(rs, "_sweep_alive", lambda name: True)
    monkeypatch.setenv("WORKSPACE_ROOT", str(tmp_path / "ws"))          # empty registry: no episode to name
    monkeypatch.setattr(rs.subprocess, "run", lambda argv, **k: kills.append(argv))
    rs._sweep_state_path().parent.mkdir(parents=True)
    rs._sweep_state_path().write_text(json.dumps({"name": "graphapi-ovon-sweep-1", "out": "/o", "log": "/o/l"}))
    local = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))
    app = rs.build_live_app(tmp_path)
    routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
    first = json.loads(routes["/stop_sweep"](local).body)
    second = json.loads(routes["/stop_sweep"](local).body)
    assert first["stopped"] and not first.get("already") and second.get("already")
    assert [a for a in kills if a[:4] == ["docker", "kill", "-s", "INT"]] == [
        ["docker", "kill", "-s", "INT", "graphapi-ovon-sweep-1"]]
    assert rs._read_sweep_state()["stop_requested"]
    assert "stopSweepBtn').disabled = !!s.stop_requested" in rs.START_PAGE_JS


def test_start_page_restores_its_last_state():
    # 2026-12-18 WangZX: the start form is saved in localStorage and restored before the pollers start
    rs = _replay_server()
    js = rs.START_PAGE_JS
    assert "localStorage.setItem(FORM_KEY" in js and "function restoreForm" in js
    assert js.index("restoreForm();\npollRun();") > js.index("function restoreForm")
    assert "document.addEventListener('change', saveForm)" in js


# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: The sweep charts' data: one point per finished run with the cumulative SR / SPL, and the run's wall
#         time split into startup / travel / scan / settle / teardown from its bundle (sums to duration_s).
# *****
def test_sweep_series_scores_and_splits_each_run(tmp_path):
    rs = _replay_server()
    bundle = tmp_path / "bundle"
    (bundle / "anchor").mkdir(parents=True)
    frames = [(1000.0, "travel"), (1010.0, "scan"), (1016.0, "travel"), (1030.0, "done"), (1100.0, "done")]
    (bundle / "frame_poses.jsonl").write_text("".join(
        json.dumps({"frame_id": k, "stamp": t, "activity": a}) + "\n" for k, (t, a) in enumerate(frames, 1)))
    (bundle / "feed_ended.json").write_text(json.dumps({"reason": "task_complete", "t": 1120.0}))
    (bundle / "run_metadata.json").write_text(json.dumps({"start_time": "1970-01-01T00:16:15+00:00"}))   # 975
    (bundle / "anchor" / "init.json").write_text(json.dumps({"mode": "fallback"}))
    (bundle / "anchor" / "init_L.json").write_text("{}")
    rows = [{"episode_id": "1", "scene": "a", "target": "chair", "repeat": 1, "bundle": str(bundle),
             "duration_s": 150.0, "success": 1.0, "spl": 0.5},
            {"episode_id": "2", "scene": "b", "target": "bed", "repeat": 1, "bundle": None,
             "duration_s": 9.0, "success": None, "spl": None, "reason": "run did not start"},
            {"episode_id": "3", "scene": "c", "target": "sofa", "repeat": 1, "bundle": str(tmp_path / "gone"),
             "duration_s": 300.0, "success": 0.0, "spl": 0.0}]
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"rows": rows}))
    runs = rs.sweep_series(results)
    assert [r["i"] for r in runs] == [1, 2, 3]
    assert runs[0]["phases"] == {"startup": 25.0, "travel": 24.0, "scan": 6.0, "settle": 90.0, "teardown": 5.0}
    assert sum(runs[0]["phases"].values()) == 150.0
    assert runs[0]["prior"] == "fallback->L"
    assert (runs[0]["sr_cum"], runs[0]["spl_cum"]) == (1.0, 0.5)
    assert runs[1]["phases"] is None and (runs[1]["sr_cum"], runs[1]["spl_cum"]) == (1.0, 0.5)   # not scored
    assert runs[2]["phases"] is None and (runs[2]["sr_cum"], runs[2]["spl_cum"]) == (0.5, 0.25)
    assert rs.sweep_series(tmp_path / "missing.json") == []


def test_sweep_series_draws_the_baselines_of_a_benchmark_sweep(tmp_path, monkeypatch):
    # 2026-12-18 WangZX: SR / SPL charts per method; a baseline is cumulative over the same scored episodes
    rs = _replay_server()
    directory = tmp_path / rs.BENCHMARK_DIR / "pilot"
    (directory / "dagger").mkdir(parents=True)
    episodes = [{"scene_id": "hm3d/val//00815-h1zeeAwLh9Z/h1zeeAwLh9Z.basis.glb", "episode_id": "4745",
                 "target": "stair"},
                {"scene_id": "hm3d/val//00847-bCPU9suPUw9/bCPU9suPUw9.basis.glb", "episode_id": "3040",
                 "target": "rug"}]
    (directory / "manifest.json").write_text(json.dumps({"split": "val_unseen", "episodes": episodes}))
    (directory / "dagger" / "episodes.json").write_text(json.dumps(
        [dict(episodes[0], success=1.0, spl=0.6), dict(episodes[1], success=0.0, spl=0.0)]))
    monkeypatch.setattr(rs, "GRAPH_API_ROOT", tmp_path)
    rows = [{"episode_id": "4745", "scene": "hm3d_00815", "target": "stair", "repeat": 1, "bundle": None,
             "success": 0.0, "spl": 0.0},
            {"episode_id": "3040", "scene": "hm3d_00847", "target": "rug", "repeat": 1, "bundle": None,
             "success": None, "spl": None},
            {"episode_id": "3040", "scene": "hm3d_00847", "target": "rug", "repeat": 2, "bundle": None,
             "success": 1.0, "spl": 0.4}]
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"rows": rows, "benchmark": {"directory": "/elsewhere/ovon-comparison/pilot"}}))
    runs = rs.sweep_series(results)
    assert runs[0]["bl"]["DAgRL"] == {"success": 1.0, "spl": 0.6, "sr_cum": 1.0, "spl_cum": 0.6}
    assert runs[1]["bl"]["DAgRL"]["sr_cum"] == 1.0                       # ours not scored: not counted
    assert runs[2]["bl"]["DAgRL"] == {"success": 0.0, "spl": 0.0, "sr_cum": 0.5, "spl_cum": 0.3}
    assert (runs[2]["sr_cum"], runs[2]["spl_cum"]) == (0.5, 0.2)
    assert rs.sweep_benchmark(results) == {"name": "pilot", "methods": ["DAgRL"],
                                           "missing": ["VLFM", "DAgRL+OD"]}
    results.write_text(json.dumps({"rows": rows}))
    assert "bl" not in rs.sweep_series(results)[0] and rs.sweep_benchmark(results) is None
    js = rs.START_PAGE_JS
    assert "swScoreSvg(sweepRuns, key)" in js and "swTimeSvg" not in js
    assert "sweepShown = {runs: s.runs || [], bench: s.benchmark || null}" in js and "function refreshCharts" in js
    # 2026-12-18 WangZX: preview of a set's baselines before any run (manifest order, cumulative)
    preview = rs.benchmark_preview("pilot")
    assert preview["methods"] == ["DAgRL"] and [e["episode"] for e in preview["episodes"]] == ["4745", "3040"]
    assert preview["episodes"][1]["bl"]["DAgRL"] == {"success": 0.0, "spl": 0.0, "sr_cum": 0.5, "spl_cum": 0.3}
    assert rs.benchmark_preview("nope") is None
    assert "/benchmark_preview?name=" in js and 'oninput="toggleBench()"' in rs._start_page_html([], None, "live", "")

if __name__ == "__main__":
    # REBUILT 2026-09-10 after a bad slice removed it. A suite whose runner is gone still EXITS 0
    # and prints nothing, which is the most dangerous green there is -- so the names are derived
    # from the file below rather than retyped, and the count is asserted against what ran.
    # FIRST, because every check below it loads the bridge in-process and a stub gap kills
    # that import. Run later, this one never gets to speak: the suite dies on the raw
    # "No module named 'rclpy.qos'" instead of on a line naming the missing stub entry.
    test_the_ros_stub_covers_every_ros_import_the_bridge_makes()
    fetched = test_every_endpoint_the_viewer_fetches_is_defined()
    test_the_tools_menu_never_links_to_a_route_that_is_not_served()
    test_no_duplicate_routes()
    test_crops_dir_never_created_inside_output_dir()
    test_output_dir_follows_the_environment_and_never_this_source_directory()
    test_no_health_component_reports_itself_active_unconditionally()
    test_bridge_objects_carry_the_admission_grade_and_the_log_is_read_incrementally()
    test_feed_host_grade_toggles_filter_and_count()
    test_replay_reads_no_live_service()
    test_discovered_bridge_port_survives_an_empty_runs_dir()
    test_bridge_port_discovery_is_cached_instead_of_scanned_per_request()
    test_explicit_mode_flag_pins_the_mode()
    test_live_app_serves_what_the_tools_menu_links()
    test_replay_verdicts_are_keyed_the_way_the_page_reads_them()
    test_runs_root_follows_the_environment_like_its_siblings()
    test_the_legacy_readers_environment_entry_can_actually_fire()
    test_transport_bar_is_served_in_both_modes_and_pollers_blocked_only_in_replay()
    test_the_bundle_tag_says_which_machine_recorded_it()
    test_an_empty_timeline_names_this_runs_reason_not_a_generic_one()
    test_only_directories_named_like_a_run_are_served()
    test_the_sidebar_is_closed_on_load_and_can_be_clicked_away()
    test_the_log_panel_shows_every_source_not_just_the_loudest()
    _ran = 23
    print(f"all {_ran} checks passed (viewer fetches {len(fetched)} endpoints: "
          f"{', '.join(fetched)})")


# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: The live page reloads once when a different run becomes active: discovered_run() names the
#         active operation, /mode_info reports it, and /dash stamps the run the page was built for.
# *****
def test_live_page_reloads_when_a_new_run_becomes_active(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    rs = _replay_server()
    active = {"row": None}
    monkeypatch.setattr(rs, "_managed_active_run", lambda: active["row"])
    monkeypatch.setattr(rs, "bridge_identified", lambda *a, **k: (False, "test"))
    rs.invalidate_bridge_discovery()
    assert rs.discovered_run() is None
    active["row"] = {"operation_id": "20261214T160446Z_c3947f825c", "ports": {"BRIDGE_PORT": 18042}}
    rs.invalidate_bridge_discovery()
    assert rs.discovered_run() == "20261214T160446Z_c3947f825c"
    with TestClient(rs.build_live_app(tmp_path)) as client:
        assert client.get("/mode_info").json()["run"] == "20261214T160446Z_c3947f825c"
        page = client.get("/dash").text
        assert 'var built="20261214T160446Z_c3947f825c"' in page and "location.reload()" in page
        assert "m.run&&m.run!==built" in page          # a run ending (null) does not reload
    rs.invalidate_bridge_discovery()


# 2026-12-18 WangZX: comparison sets from results/ (local, wins) and benchmarks/ (shared); saved sweep results
def test_shared_benchmark_sets_and_saved_results():
    _spec = importlib.util.spec_from_file_location("rs_bench_probe", HERE / "replay_server.py")
    _rs = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_rs)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        manifest = {"split": "val_unseen", "episodes": [
            {"scene_id": "hm3d/val/00815-h1z/h1z.basis.glb", "episode_id": "1", "target": "bed"}]}
        bigger = dict(manifest, episodes=manifest["episodes"] + [
            {"scene_id": "hm3d/val/00847-bCP/bCP.basis.glb", "episode_id": "2", "target": "rug"}])
        for rel, doc in (("benchmarks/ovon-comparison/s1", manifest), ("benchmarks/ovon-comparison/s2", manifest),
                         ("results/ovon-comparison/s2", bigger)):
            (root / rel).mkdir(parents=True)
            (root / rel / "manifest.json").write_text(json.dumps(doc))
        sets = {b["name"]: b["shared"] for b in _rs.benchmark_sets(root)}
        assert sets == {"s1": True, "s2": False}                   # the local s2 wins over the shared one
        assert str(_rs.benchmark_set_dir("s1", root)) == "benchmarks/ovon-comparison/s1"
        assert _rs.benchmark_set_dir("../etc", root) is None
        run = root / "benchmarks/ovon-runs/r1"
        run.mkdir(parents=True)
        (run / "results.json").write_text(json.dumps({
            "meta": {"protocol": "ovon"}, "aggregate": {"scored_runs": 1, "success_rate": 1.0, "spl_mean": 0.4},
            "rows": [{"scene": "hm3d_00815", "episode_id": "1", "success": 1.0, "spl": 0.4, "bundle": "b1",
                      "phases": {"travel": 5.0}, "prior": "T", "duration_s": 9.0}]}))
        saved = _rs.saved_results(root)
        assert [(s["src"], s["name"], s["protocol"]) for s in saved] == [("shared", "r1", "ovon")]
        path = _rs._saved_path("shared", "r1", root)
        assert _rs._saved_path("shared", "../x", root) is None
        assert _rs.matching_benchmark(path, root) == "s1"           # the smallest covering set
