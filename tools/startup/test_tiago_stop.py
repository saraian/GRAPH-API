"""TIAGo interruption closes the owned workload, including partial startup."""
import json
import os
import re
import signal
import subprocess
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from graphapi_cli import launch
from graphapi_cli.registry import Registry, write_json

ROOT = Path(__file__).resolve().parents[2]


def test_stop_passes_exact_session_and_operation_without_mutating_environment(monkeypatch, tmp_path):
    original = {'FOUND_TMUX_SESSION': 'different'}
    calls = []
    monkeypatch.setattr(launch.subprocess, 'run', lambda command, **kw:
                        calls.append((command, kw['env'])) or SimpleNamespace(returncode=0))
    assert launch.stop_tiago(tmp_path, original, dict(container='private', session='mine', operation_id='op')) == 0
    assert calls[0][1]['FOUND_TMUX_SESSION'] == 'mine'
    assert calls[0][1]['GRAPHAPI_STOP_OPERATION_ID'] == 'op'
    assert original == {'FOUND_TMUX_SESSION': 'different'}


@pytest.mark.parametrize('mode', ['tiago', 'bag'])
@pytest.mark.parametrize('phase', ['startup', 'running'])
@pytest.mark.parametrize('sig', [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize('closes', [True, False])
def test_interrupt_closes_workload_before_launcher_and_releases_lease(monkeypatch, tmp_path, mode, phase, sig, closes):
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))
    state = dict(operation_id='mine', mode=mode, state='PREPARING', container='private',
                 session='my-session', workspace=str(tmp_path), created=1, recording=False,
                 log=str(tmp_path / 'results/operations/mine/launch.log'), bundles=[],
                 bridge_url='http://127.0.0.1:18000', config='test.yaml', project=str(tmp_path))
    registry = Registry(tmp_path)
    registry.db.execute("INSERT INTO leases(resource,operation) VALUES ('dds:1','mine')")
    registry.db.commit()
    handlers, events = {}, []
    active = [True]
    shutdown_succeeds = [closes]
    monkeypatch.setattr(launch.signal, 'signal', lambda s, fn: handlers.setdefault(s, fn))
    monkeypatch.setattr(launch, 'container_alive', lambda _name: True)
    monkeypatch.setattr(launch, 'owned_containers', lambda _op: [])
    monkeypatch.setattr(launch.time, 'sleep', lambda _seconds: None)

    def interrupt():
        handlers[sig](sig, None)
        handlers[sig](sig, None)

    class Output:
        def readline(self):
            if phase == 'startup':
                interrupt()
            return b''

    process = SimpleNamespace(pid=999, stdout=Output(), poll=lambda: process.returncode,
                              wait=lambda **_kw: process.returncode, returncode=None if phase == 'startup' else 0)
    monkeypatch.setattr(launch.subprocess, 'Popen', lambda *_a, **_kw: process)

    def close(_root, _env, row):
        assert row['operation_id'] == 'mine'
        assert row['session'] == 'my-session'
        assert row['state'] in ('DRAINING', 'INTERRUPTED', 'FAILED')
        events.append('stop-workload')
        active[0] = not shutdown_succeeds[0]
        return 0 if shutdown_succeeds[0] else 1

    def kill(_pid, _sig):
        if closes:
            assert not active[0]
        events.append('signal-launcher')
        process.returncode = 130

    monkeypatch.setattr(launch, 'stop_tiago', close)
    monkeypatch.setattr(launch.os, 'killpg', kill)

    def run(command, **_kw):
        if command[:2] == ['docker', 'cp']:
            return SimpleNamespace(returncode=0)
        if command[-2:] == ['cat', '/ws/output/operation_id']:
            return SimpleNamespace(returncode=0, stdout='mine\n')
        if 'list-panes' in command:
            interrupt()
            return SimpleNamespace(returncode=0, stdout='')
        if 'has-session' in command:
            return SimpleNamespace(returncode=0 if active[0] else 1)
        raise AssertionError(command)

    monkeypatch.setattr(launch.subprocess, 'run', run)
    request = dict(mode=mode, bag=str(tmp_path / 'bag'), map_source='robot' if mode == 'tiago' else 'recorded')
    if not closes and phase == 'running':
        with pytest.raises(ValueError, match='private stack is still closing'):
            launch.execute(tmp_path, request, {}, state)
        result = state
    else:
        result = launch.execute(tmp_path, request, {}, state)
    assert result['state'] == ('INTERRUPTED' if closes else 'DRAINING')
    assert result['returncode'] == (130 if closes else 1)
    assert events[0] == 'stop-workload'
    assert active[0] is not closes
    assert registry.db.execute('SELECT count(*) FROM leases').fetchone()[0] == (0 if closes else 1)
    assert json.loads((Path(state['log']).parent / 'status.json').read_text())['state'] == result['state']
    if not closes:
        # A new CLI can finish cleanup after the original supervisor has gone.
        shutdown_succeeds[0] = True
        monkeypatch.setattr('graphapi_cli.registry.actor_alive', lambda *_args: True)
        monkeypatch.setattr(launch, 'environment', lambda _root: ({}, {}))
        assert launch.stop_operation(tmp_path, 'mine')['state'] == 'INTERRUPTED'
        assert not active[0]
        assert registry.db.execute('SELECT count(*) FROM leases').fetchone()[0] == 0


def test_repeated_stop_recovers_draining_private_workload(monkeypatch, tmp_path):
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))
    state = dict(operation_id='mine', mode='tiago', state='DRAINING', actor='supervisor',
                 container='private', session='mine', project=str(tmp_path), pid=7, created=1)
    registry = Registry(tmp_path)
    write_json(registry.operations / 'mine/status.json', state)
    monkeypatch.setattr('graphapi_cli.registry.actor_alive', lambda *_args: True)
    monkeypatch.setattr(launch, 'container_alive', lambda _actor: True)
    monkeypatch.setattr(launch, 'environment', lambda _root: ({}, {}))
    calls = []
    monkeypatch.setattr(launch, 'stop_tiago', lambda root, env, row: calls.append(row['operation_id']) or 0)
    monkeypatch.setattr(launch.subprocess, 'run', lambda *_a, **_kw: pytest.fail('must close workload rather than repeat signal'))
    assert launch.stop_operation(tmp_path, 'mine')['state'] == 'DRAINING'
    assert calls == ['mine']


@pytest.mark.parametrize('owner', [None, 'another-operation', 'mine'])
def test_shell_cancel_prevents_late_start_and_preserves_unrelated_session(tmp_path, owner):
    source = (ROOT / 'tiago/found-docker/found-robot-stack.sh').read_text()
    functions = '\n'.join(re.search(r'(?ms)^' + name + r'\(\) \{.*?^\}', source)[0]
                          for name in ('lock_stack', 'unlock_stack', 'startup_cancelled', 'cancel_startup', 'stop_stack'))
    if owner:
        (tmp_path / 'operation_id').write_text(owner + '\n')
    op = 'test-' + uuid.uuid4().hex
    # Run the actual lifecycle functions with tmux replaced by a recording fake.
    script = '''set -euo pipefail
OUTPUT=$1; SESSION=$2; GRAPHAPI_STOP_OPERATION_ID=$3
tmux() {
  printf '%s\\n' "$*" >> "$OUTPUT/tmux-calls"
  case "$1" in
    list-windows) echo bridge ;;
    list-panes) echo bash ;;
  esac
}
''' + functions + '''
if [ -f "$OUTPUT/operation_id" ] && [ "$(cat "$OUTPUT/operation_id")" = mine ]; then
  printf '%s\\n' "$GRAPHAPI_STOP_OPERATION_ID" > "$OUTPUT/operation_id"
fi
stop_stack
GRAPH_API_RUN_ID=$GRAPHAPI_STOP_OPERATION_ID
startup_cancelled
rm -- "/tmp/graphapi-tiago-cancel-$GRAPH_API_RUN_ID" "/tmp/graphapi-tiago-$SESSION.lock"
'''
    subprocess.run(['bash', '-c', script, 'test', str(tmp_path), op, op], check=True, capture_output=True)
    calls = (tmp_path / 'tmux-calls').read_text() if (tmp_path / 'tmux-calls').exists() else ''
    if owner == 'mine':
        assert 'send-keys -t ' + op + ':bridge C-c' in calls
        assert 'kill-session -t ' + op in calls
    else:
        assert calls == ''


def test_cancel_stops_registered_preflight_and_children_only(tmp_path):
    source = (ROOT / 'tiago/found-docker/found-robot-stack.sh').read_text()
    functions = '\n'.join(re.search(r'(?ms)^' + name + r'\(\) \{.*?^\}', source)[0]
                          for name in ('register_startup', 'cancel_startup', 'cleanup_stack'))
    op = 'test-' + uuid.uuid4().hex
    ready = tmp_path / 'ready'
    script = 'set -euo pipefail\nGRAPH_API_RUN_ID=$1\n' + functions + '''
trap cleanup_stack EXIT
register_startup
sleep 30 &
printf '%s' "$!" > "$2"
wait
'''
    unrelated = subprocess.Popen(['sleep', '30'])
    process = subprocess.Popen(['bash', '-c', script, 'test', op, str(ready)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    try:
        deadline = time.monotonic() + 3
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(.02)
        assert ready.exists(), 'startup did not register'
        cancel = 'set -euo pipefail\nGRAPHAPI_STOP_OPERATION_ID=$1\n' + functions + '\ncancel_startup\n'
        result = subprocess.run(['bash', '-c', cancel, 'test', op], capture_output=True, text=True, timeout=10)
        assert result.returncode == 0, result.stderr
        assert process.wait(timeout=3) == 130
        assert unrelated.poll() is None
        assert not Path('/tmp/graphapi-tiago-start-' + op).exists()
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=3)
        unrelated.terminate()
        unrelated.wait(timeout=3)
