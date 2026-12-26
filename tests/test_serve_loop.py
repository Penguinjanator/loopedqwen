"""`scripts/serve_loop.py --enable-mtp` over real HTTP with a tiny random model.

`main()` builds the server; only `mlx_lm.load` and the endless serve call are
replaced. The tokenizer is made here, so nothing is downloaded.
"""
from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path

import mlx.core as mx
import pytest
from mlx_lm.server import ResponseGenerator
from mlx_lm.tokenizer_utils import TokenizerWrapper
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from looped_qwen38 import LoopedQwen38
from scripts import serve_loop
from speculative import attach_mtp
from test_loop_invariants import perturb
from test_v2_coding_and_speculative import make_loop_cfg, make_mini_qwen38
from train_drafter import _warmstart_mtp_from_last_fa_layer, export_merged_mtp_safetensors

EOS = 511
# mlx-lm 0.31 fails on chat prompts of less than 11 tokens, which no real template gives.
CHAT = " ".join(f"t{i}" for i in range(12, 156, 12))
THINKING, PLAIN = "qwen38-t3-xhigh", "qwen38-t3-off"


def _tokenizer() -> TokenizerWrapper:
    """Token i is the word "t<i>", but for the think tags and the end-of-turn token."""
    vocab = {f"t{i}": i for i in range(512)}
    for i, name in ((508, "<think>"), (509, "</think>"), (EOS, "<|im_end|>")):
        vocab[name] = vocab.pop(f"t{i}")
    raw = Tokenizer(models.WordLevel(vocab, unk_token="t0"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    raw.add_special_tokens([AddedToken("<|im_end|>", special=True)])
    raw.add_tokens([AddedToken("<think>"), AddedToken("</think>")])
    hf = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<|im_end|>")
    hf.chat_template = (
        "{% for m in messages %}{{ m.content }} {% endfor %}"
        "{% if enable_thinking %}<think>{% endif %}"
    )
    return TokenizerWrapper(hf)


class Server:
    def __init__(self, generator, handler_class):
        self.generator = generator
        self.provider = generator.model_provider
        self.httpd = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            lambda *a, **kw: handler_class(generator, *a, system_fingerprint="test", **kw),
        )
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def post(self, path: str = "/v1/chat/completions", **body) -> tuple[int, dict]:
        if path.endswith("chat/completions"):
            body.setdefault("messages", [{"role": "user", "content": CHAT}])
        body.setdefault("model", PLAIN)
        body.setdefault("max_tokens", 12)
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.httpd.server_port}{path}", json.dumps(body).encode()
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def close(self):
        if self.generator._stop:
            return
        self.httpd.shutdown()
        self.httpd.server_close()
        self.generator.stop_and_join()


@pytest.fixture(scope="module")
def pack(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("pack")
    model = LoopedQwen38(make_mini_qwen38(quantize_8bit=False, seed=21), make_loop_cfg(num_passes=3))
    perturb(model, scale=1e-2, seed=8)
    model.save_adapters(str(d / "ckpt.safetensors"))
    mtp = attach_mtp(model, freeze_pretrained=False)
    _warmstart_mtp_from_last_fa_layer(mtp, model)
    export_merged_mtp_safetensors(mtp, d / "model-mtp.safetensors")
    (d / "config.json").write_text(json.dumps({"max_position_embeddings": 4096}))
    return d


@pytest.fixture
def serve(pack, monkeypatch):
    servers = []

    def _serve(*extra: str) -> Server:
        monkeypatch.setattr(
            serve_loop, "load",
            lambda path: (make_mini_qwen38(quantize_8bit=False, seed=21), _tokenizer()),
        )
        monkeypatch.setattr(
            serve_loop, "_run_http_server",
            lambda host, port, generator, handler_class: servers.append(Server(generator, handler_class)),
        )
        monkeypatch.setattr(
            sys, "argv",
            ["serve_loop.py", "--model", str(pack), "--checkpoint", str(pack / "ckpt.safetensors"),
             "--depth", "3", "--enable-mtp", *extra],
        )
        serve_loop.main()
        return servers[-1]

    yield _serve
    for s in servers:
        s.close()


def test_normal_path_works_with_the_installed_mlx_lm(serve):
    # Requests with tools never use MTP; they go through mlx_lm.server's own code.
    s = serve()
    tools = [{"type": "function", "function": {"name": "x"}}]
    status, body = s.post(tools=tools)
    assert status == 200
    assert body["usage"]["completion_tokens"] == 12
    assert body["choices"][0]["message"]["content"].startswith("t")
    s.close()
    assert not s.generator._generation_thread.is_alive()
    assert getattr(s.generator, "_generation_failed", False) is False  # no exception while stopping


def test_mtp_and_normal_requests_share_the_generation_thread(serve):
    # A forward pass keeps its state on the shared LoRA layers: two at once mix them up.
    s = serve()
    model = s.provider.model
    forward, threads = model.forward, set()

    def spy(*args, **kwargs):
        threads.add(threading.current_thread().name)
        return forward(*args, **kwargs)

    model.forward = spy
    requests = [
        {"messages": [{"role": "user", "content": f"t{10 + i} t{20 + i} {CHAT}"}], **kw}
        for i in range(3)
        for kw in ({}, {"tools": [{"type": "function", "function": {"name": "x"}}]})
    ]

    def answer(body):
        status, reply = s.post(**body)
        assert status == 200, reply
        return reply["choices"][0]["message"]["content"]

    alone = [answer(r) for r in requests]
    with ThreadPoolExecutor(len(requests)) as pool:
        together = list(pool.map(answer, requests))
    assert together == alone
    assert threads == {s.generator._generation_thread.name}


def test_mtp_failure_is_answered_and_the_server_goes_on(serve, monkeypatch):
    s = serve()

    def broken(*args, **kwargs):
        raise RuntimeError("no memory")
        yield

    with monkeypatch.context() as m:
        m.setattr(serve_loop, "mtp_speculative_stream", broken)
        assert s.post() == (500, {"error": "no memory"})
    assert s.post()[0] == 200


def test_mtp_reply_has_no_end_of_turn_token(serve):
    s = serve()
    words = s.post()[1]["choices"][0]["message"]["content"].split()
    s.provider.tokenizer.add_eos_token(words[5])
    kept = words[: words.index(words[5])]
    _, reply = s.post(return_token_ids=True)
    choice = reply["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert choice["message"]["content"] == " ".join(kept)
    # The token itself still counts.
    assert len(choice["token_ids"]) == reply["usage"]["completion_tokens"] == len(kept) + 1


def _content(reply: dict) -> str:
    return reply["choices"][0]["message"]["content"]


def test_mtp_path_takes_only_requests_it_can_serve(serve):
    s = serve()
    _, greedy = s.post()
    assert greedy["speculative"]["method"] == "mtp"
    words = _content(greedy).split()
    # At temperature 0 these change nothing.
    _, same = s.post(temperature=0, seed=3, top_p=0.5, repetition_penalty=1.0, stop=[])
    assert "speculative" in same and _content(same) == _content(greedy)

    _, stopped = s.post(stop=[words[4]])
    assert _content(stopped).split() == words[:4]
    assert stopped["choices"][0]["finish_reason"] == "stop"

    _, forced = s.post(logit_bias={"77": 1000.0})
    assert _content(forced).split() == ["t77"] * 12

    _, scored = s.post(logprobs=True)
    assert len(scored["choices"][0]["logprobs"]["content"]) == 12

    for body in (
        {"temperature": 0.7, "seed": 3},
        {"repetition_penalty": 1.3},
        {"presence_penalty": 0.5},
        {"frequency_penalty": 0.5},
        {"top_logprobs": 2},
    ):
        status, reply = s.post(**body)
        assert status == 200 and "speculative" not in reply, body


def test_mtp_path_reads_the_same_prompt_as_the_normal_path(serve):
    s = serve()
    # A stop word that never appears sends the same request through the normal path.
    for body in (
        {"path": "/v1/completions", "prompt": "t12 t24 t36"},
        {"messages": [{"role": "user", "content": [{"type": "text", "text": CHAT}]}]},
        {"model": THINKING, "chat_template_kwargs": {"enable_thinking": False}},
        {"model": PLAIN, "chat_template_kwargs": {"enable_thinking": True}},
    ):
        status, reply = s.post(**json.loads(json.dumps(body)))
        normal_status, normal = s.post(**json.loads(json.dumps(body)), stop=["never"])
        assert status == normal_status == 200, body
        assert reply["usage"]["prompt_tokens"] == normal["usage"]["prompt_tokens"], body
        assert reply["choices"][0].get("text") == normal["choices"][0].get("text"), body

    status, reply = s.post(messages=[{"role": "user", "content": "t5 " * 5000}])
    assert status == 400 and "exceeds the served context" in reply["error"]


def test_unusable_prompt_is_answered_with_an_error(serve):
    s = serve()
    for messages in (None, "hi", ["hi"], []):  # clients repeat a request after a 500
        status, reply = s.post(messages=messages)
        assert status == 400 and reply["error"], messages
    status, reply = s.post("/v1/completions", prompt="")
    assert status in (400, 404) and "empty" in reply["error"]
    assert s.post()[0] == 200


def test_thinking_leaves_room_for_an_answer(serve):
    # --think-cap defaults to 12000 and --max-tokens to 4096: the cap has to follow the limit.
    s = serve()
    for max_tokens in (5, 16, 40):
        _, reply = s.post(model=THINKING, max_tokens=max_tokens)
        choice = reply["choices"][0]
        assert reply["speculative"]["think_capped"] is True
        assert choice["message"]["reasoning_content"]
        assert "</think>" not in choice["message"]["content"]
        answer = choice["message"]["content"].split()
        assert len(answer) >= max(1, max_tokens // 4 - 3), max_tokens
        assert reply["usage"]["completion_tokens"] == max_tokens


@pytest.mark.parametrize("newer_mlx_lm", [False, True])
def test_unfinished_thinking_is_not_the_answer(serve, monkeypatch, newer_mlx_lm):
    if newer_mlx_lm:  # 0.32.1 added the images of the prompt after the initial state
        tokenize = ResponseGenerator._tokenize
        monkeypatch.setattr(ResponseGenerator, "_tokenize", lambda *a: (*tokenize(*a)[:4], None))
    s = serve("--think-cap", "0")
    assert s.provider.processor is None  # read by 0.32.1 and newer for every chat request
    status, reply = s.post(model=THINKING)
    assert status == 200, reply
    choice = reply["choices"][0]
    assert choice["finish_reason"] == "length"
    assert choice["message"]["content"] == ""
    assert len(choice["message"]["reasoning_content"].split()) == 12


def test_effective_think_cap():
    cap = serve_loop.effective_think_cap
    assert cap(12000, 4096, 4) == 3072  # the defaults
    assert cap(12000, 32768, 4) == 12000  # enough room: as set
    assert cap(12000, 4, 4) == 0
    assert cap(0, 4096, 4) == 0
