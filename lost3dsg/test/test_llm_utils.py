#!/usr/bin/env python3
# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: llm_utils.llm_call streaming: the text is assembled from the chunks, `timeout` is a wall-clock
#         budget (a slow stream is cut), a stream that breaks after a complete JSON reply keeps it, and the
#         non-streamed path is unchanged. A fake client stands in for the OpenAI SDK.
# *****
import os
import sys
import time
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "perception_module"))

import llm_utils  # noqa: E402

CFG = {"llm": {"base_url": "http://fake/v1", "model": "fake-model", "api_key_env": None, "timeout": 5,
               "retries": 0, "stream": True}, "vlm": {}}


def _chunk(text=None, usage=None):
    return NS(choices=[NS(delta=NS(content=text))] if text is not None else [], usage=usage)


class _Client:
    def __init__(self, pieces=(), delay=0.0, break_after=None, full=None):
        self.pieces, self.delay, self.break_after, self.full = list(pieces), delay, break_after, full
        self.calls = []
        self.chat = NS(completions=NS(create=self.create))

    def with_options(self, **kw):
        return self

    def create(self, **kw):
        self.calls.append(kw)
        if not kw.get("stream"):
            return NS(choices=[NS(message=NS(content=self.full))])
        return self._gen()

    def _gen(self):
        for i, p in enumerate(self.pieces):
            if self.break_after is not None and i == self.break_after:
                raise RuntimeError("An error occurred while processing your request")
            time.sleep(self.delay)
            yield _chunk(p)
        yield _chunk(usage=NS(completion_tokens=7, prompt_tokens=11))


@pytest.fixture
def client(monkeypatch):
    holder = {}

    def use(c):
        holder["c"] = c
        monkeypatch.setattr(llm_utils, "_client", lambda s: c)
        return c
    return use


def test_streamed_text_and_meta(client):
    c = client(_Client(['{"a":', ' 1}']))
    text, meta = llm_utils.llm_call("sys", "user", cfg=CFG)
    assert text == '{"a": 1}' and meta["stream"] and meta["completion_tokens"] == 7
    assert meta["ttft_s"] is not None and c.calls[0]["stream"] and c.calls[0]["response_format"]


def test_wall_clock_budget_cuts_a_slow_stream(client):
    client(_Client(["x"] * 50, delay=0.05))
    t0 = time.perf_counter()
    with pytest.raises(RuntimeError, match="LLMDeadline"):
        llm_utils.llm_call("sys", "user", cfg=CFG, timeout=0.3)
    assert time.perf_counter() - t0 < 1.5


def test_broken_stream_keeps_a_complete_reply_only(client):
    client(_Client(['{"a":', ' 1}', "tail"], break_after=2))
    logs = []
    text, meta = llm_utils.llm_call("sys", "user", cfg=CFG, log=logs.append)
    assert text == '{"a": 1}' and "stream_error" in meta and logs
    client(_Client(['{"a":', ' 1}'], break_after=1))
    with pytest.raises(RuntimeError, match="LLM call failed"):
        llm_utils.llm_call("sys", "user", cfg=CFG)


def test_not_streamed_when_switched_off(client):
    c = client(_Client(full='{"b": 2}'))
    text, meta = llm_utils.llm_call("sys", "user", cfg=dict(CFG, llm=dict(CFG["llm"], stream=False)))
    assert text == '{"b": 2}' and "stream" not in c.calls[0] and "ttft_s" not in meta
    text, _ = llm_utils.llm_call("sys", "user", cfg=CFG, stream=False)
    assert text == '{"b": 2}'


# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: A fast server-side error (5xx) gets llm.server_retries more attempts even with retries 0; a client
#         error (4xx) does not.
# *****
class _StatusError(Exception):
    def __init__(self, code):
        super().__init__(f"Error code: {code}")
        self.status_code = code


class _Flaky(_Client):
    def __init__(self, codes, pieces):
        super().__init__(pieces)
        self.codes = list(codes)

    def create(self, **kw):
        self.calls.append(kw)
        if self.codes:
            raise _StatusError(self.codes.pop(0))
        return self._gen()


def test_server_error_gets_one_more_attempt_client_error_does_not(client):
    c = client(_Flaky([502], ['{"a": 1}']))
    logs = []
    text, meta = llm_utils.llm_call("sys", "user", cfg=CFG, log=logs.append)
    assert text == '{"a": 1}' and meta["attempts"] == 2 and len(c.calls) == 2
    assert any("server-side error" in m for m in logs)
    c = client(_Flaky([502, 502], ['{"a": 1}']))
    with pytest.raises(RuntimeError, match="after 2 attempts"):        # only one extra attempt
        llm_utils.llm_call("sys", "user", cfg=CFG)
    c = client(_Flaky([401], ['{"a": 1}']))
    with pytest.raises(RuntimeError, match="after 1 attempts"):
        llm_utils.llm_call("sys", "user", cfg=CFG)
    assert len(c.calls) == 1
    c = client(_Flaky([502], ['{"a": 1}']))
    with pytest.raises(RuntimeError):                                   # switched off
        llm_utils.llm_call("sys", "user", cfg=dict(CFG, llm=dict(CFG["llm"], server_retries=0)))
