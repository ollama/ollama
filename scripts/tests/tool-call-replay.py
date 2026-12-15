#!/usr/bin/env python3
r"""Replay bounded tool calls against a local Ollama server.

Run against each already-built arm with OLLAMA_DEBUG=1 and pass its server log:

    python3 scripts/tests/tool-call-replay.py --host http://127.0.0.1:53277 \
        --model qwen3.5:2b-nvfp4 --policy format --server-log server.log

Build the main arm from the PR merge base and the format arm from the PR
checkout. Use the same model digest and native libraries in both arms.

Use --performance to measure a long text reply with tools offered, time to
first text, and cold, warm and changed-schema calls. Start a fresh server before
each performance run. Add --cold-prefill to make the long prompt the first
tools-enabled request. Repeat with --rep 0, 1, 2 (and 3 for E2B), rotating arm
order. Compare decode rows only when prompt, cached, tokens and digest match.
Use --mimo-ordered --model mimo-v2.6:9b-q4_K_M to replay the five
GGUF nested-array cases on each build.
Use agent-clients.py for whole-workflow success with the actual Codex CLI.
Run catalog-audit and catalog-notes separately with --clients codex and
--catalog-seed 8192, 8193, 8194, or 8195 so each case runs after a failure.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import signal
import sys
import time
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request

sys.dont_write_bytecode = True
from agent_catalog import audit_fixture, catalog_upstream, fixture_settings, notes_fixture, object_schema


LOCAL_HTTP = build_opener(ProxyHandler({}))
XML_PROMPT = (
    "Write a large XML document directly in your response. Start with <root> on its own line. "
    "Then write 10000 consecutive lines of <node>n</node>, starting at n=1 and counting up by 1 "
    "on every line. Keep writing rows until the output limit interrupts you. Do not abbreviate "
    "with an ellipsis and do not use a tool or code fences."
)
COUNT = [("record_count", {"count": 37})]
COUNT_PROMPT = "Use record_count once to record exactly 37. Return no explanatory text."


def tool(name, description, parameters):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


def history(prompt, phases=()):
    messages = [{"role": "user", "content": prompt}]
    for phase in phases:
        messages.append({"role": "assistant", "tool_calls": [
            {"function": {"name": name, "arguments": args}} for name, args, _ in phase
        ]})
        messages.extend({"role": "tool", "tool_name": name, "content": json.dumps(result, ensure_ascii=False)}
                        for name, _, result in phase)
    return messages


def cards(seed):
    ids = ("L2", "L1") if seed < 1030 else (f"K{seed % 13}", f"M{seed % 23}")
    prompt = f"Call save_cards with two cards: first id {ids[0]} and quantity 0, then id {ids[1]} and quantity 4."
    item = object_schema({"id": {"type": "string"}, "quantity": {"type": "integer"}})
    schema = object_schema({"cards": {"type": "array", "minItems": 2, "maxItems": 2, "items": item}})
    expected = [{"id": ids[0], "quantity": 0}, {"id": ids[1], "quantity": 4}]
    return history(prompt), [tool("save_cards", "Perform the synthetic fixture action save_cards.", schema)], [
        ("save_cards", {"cards": expected})
    ]


def catalog(case, seed):
    data = fixture_settings(seed)
    if case == "notes":
        tools, phases, prompt = notes_fixture(data)
        step = 1
    else:
        tools, phases, prompt = audit_fixture(data)
        step = 3 if case == "nested-plan" else 5
    return history(prompt, phases[:step]), [tool(t["name"], t["description"], t["inputSchema"]) for t in tools], [
        (name, args) for name, args, _ in phases[step]
    ]


def request(host, payload, stream=True):
    started = time.perf_counter()
    req = Request(host + "/api/chat", json.dumps(payload).encode(), {"Content-Type": "application/json"})
    digest = hashlib.sha256()
    calls = []
    ttft = tool_ms = final = None
    signal.alarm(150)
    try:
        with LOCAL_HTTP.open(req, timeout=90) as response:
            if not stream:
                return json.load(response)
            for line in response:
                chunk = json.loads(line)
                if "error" in chunk:
                    raise RuntimeError(chunk["error"])
                message = chunk.get("message", {})
                now = (time.perf_counter() - started) * 1000
                if text := message.get("content"):
                    ttft = now if ttft is None else ttft
                    digest.update(text.encode())
                if items := message.get("tool_calls"):
                    tool_ms = now if tool_ms is None else tool_ms
                    calls.extend((item["function"]["name"], item["function"]["arguments"]) for item in items)
                if chunk.get("done"):
                    final = chunk
    finally:
        signal.alarm(0)
    if final is None:
        raise RuntimeError("missing terminal response")
    tokens = final.get("eval_count", 0)
    seconds = final.get("eval_duration", 0) / 1e9
    return {
        "calls": calls, "digest": digest.hexdigest(), "tokens": tokens, "tool_ms": tool_ms, "ttft_ms": ttft,
        "decode_tps": tokens / seconds if seconds else None, "stop": final.get("done_reason"),
        "prompt": final.get("prompt_eval_count", 0), "cached": final.get("prompt_eval_cached_count", 0),
    }


def measure(args, case, messages, tools, expected=None, *, count=128, temperature=0, seed=None):
    options = {"num_predict": count, "num_ctx": 12288, "temperature": temperature}
    if seed is None:
        options["repeat_penalty"] = 1
    else:
        options["seed"] = seed
        if case == "ordered-array-original":
            options["num_ctx"] = 4096
    body = {"model": args.model, "runner": "mlx", "messages": messages, "tools": tools, "stream": True,
            "think": False, "keep_alive": "5m", "options": options}

    error = None
    with args.server_log.open("rb") as log:
        log.seek(0, 2)
        try:
            row = request(args.host, body)
        except HTTPError as exc:
            error = f"HTTP {exc.code}: {exc.read().decode(errors='replace')}"
        except RuntimeError as exc:
            error = str(exc)
        lines = log.read().decode(errors="replace").splitlines()

    if error:
        if args.performance or not any("tool call parsing failed" in line for line in lines):
            raise RuntimeError(f"{case}: {error}")
        row = {"calls": [], "parser_error": error}

    active = any('msg="tool call format grammar"' in line for line in lines)
    if active != (args.policy == "format"):
        raise RuntimeError(f"{case}: server log disagrees with --policy {args.policy}")
    draft_stats = "\n".join(line for line in lines if 'msg="speculative decode stats"' in line)
    drafted = sum(map(int, re.findall(r"\bdrafted=(\d+)", draft_stats)))

    if expected is None:
        correct = not row["calls"] and row["tokens"] == count
    else:
        correct = json.dumps(row["calls"], sort_keys=True) == json.dumps(expected, sort_keys=True)
    print(json.dumps({**row, "case": case, "seed": seed, "rep": args.rep, "model": args.model,
                      "policy": args.policy, "correct": correct, "drafted": drafted}), flush=True)


def quality(args):
    for case in ("ordered-array", "nested-plan", "audit-close", "notes"):
        for offset in range(8):
            seed = 1030 + args.rep * 8 + offset
            fixture = cards(seed) if case == "ordered-array" else catalog(case, seed)
            measure(args, case, *fixture, count=320, seed=seed, temperature=0.4)
    if args.model == "qwen3.5:2b-nvfp4":
        original = [(1021, 0), (1022, 0.4)] * 3 + [(seed, 0.4) for seed in range(1023, 1029)]
        for seed, temperature in original:
            measure(args, "ordered-array-original", *cards(seed), count=160,
                                seed=seed, temperature=temperature)


def mimo_ordered(args):
    integer, string = {"type": "integer"}, {"type": "string"}
    card = object_schema({"id": string, "quantity": integer})
    tools = [
        tool("record_count", "Records a numeric count.", object_schema({"count": integer})),
        tool("lookup_code", "Looks up the current status for a code.", object_schema({"code": string})),
        tool("save_cards", "Saves an ordered list of card records.",
             object_schema({"cards": {"type": "array", "items": card}})),
    ]
    first = "Call save_cards only. Save two cards in order, L2 with quantity 0 and L1 with quantity 4."
    cases = [
        (first, [("L2", 0), ("L1", 4)], False),
        (first, [("L2", 0), ("L1", 4)], True),
        ("Call save_cards only. Save two cards in order, A9 with quantity 2 and B6 with quantity 0.",
         [("A9", 2), ("B6", 0)], True),
        ("Use save_cards and retain order. The first card ID is stock-12 with quantity 0. "
         "The second card ID is stock-3 with quantity 5.", [("stock-12", 0), ("stock-3", 5)], False),
        ("Save three cards with save_cards. Record C3 with quantity 1, then C2 with quantity 0, then C1 with quantity 8.",
         [("C3", 1), ("C2", 0), ("C1", 8)], True),
    ]
    for i, (prompt, values, stream) in enumerate(cases):
        payload = {"model": args.model, "messages": history(prompt), "tools": tools,
                   "stream": stream, "think": False, "keep_alive": "90s",
                   "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 384}}
        row = request(args.host, payload, stream=stream)
        if stream:
            calls = row["calls"]
        else:
            if not row.get("done"):
                raise RuntimeError("missing terminal response")
            calls = [(item["function"]["name"], item["function"]["arguments"])
                     for item in row["message"].get("tool_calls", [])]
        expected = [("save_cards", {"cards": [{"id": key, "quantity": qty} for key, qty in values]})]
        print(json.dumps({"case": f"ordered_{i}", "model": args.model, "policy": args.policy,
                          "calls": calls, "correct": calls == expected}), flush=True)


def performance(args):
    scalar = tool("record_count", "Record an integer when the user explicitly asks you to.",
                  object_schema({"count": {"type": "integer"}}))
    nonce = hashlib.sha256(f"{args.rep}/True".encode()).hexdigest()[:16]
    source = "\n".join(f"const int record_{i:03d} = quota[{i % 11}] + {i % 17}; // reserved registry value"
                       for i in range(107))
    prefill = f"Record batch: {nonce}\nThis is reference source.\n```c\n{source}\n```\n{XML_PROMPT}"
    first, second = ("prefill", "warmup") if args.cold_prefill else ("warmup", "prefill")
    prompts = {"warmup": (XML_PROMPT, 32), "prefill": (prefill, 128)}
    for case in (first, second):
        prompt, count = prompts[case]
        measure(args, case, history(prompt), [scalar], count=count)
    count = args.tokens or (8192 if args.model == "gemma4:e2b-nvfp4" else 2048)
    measure(args, "long-decode", history(XML_PROMPT), [scalar], count=count)
    measure(args, "first-tool", history(COUNT_PROMPT), [scalar], COUNT)
    for _ in range(6):
        measure(args, "warm-tool", history(COUNT_PROMPT), [scalar], COUNT)
    for index in range(4):
        changed = deepcopy(scalar)
        changed["function"]["parameters"]["properties"][f"optional_slot_{args.rep}_{index}"] = {"type": "integer"}
        measure(args, "changed-catalog", history(COUNT_PROMPT), [changed], COUNT)


def timeout(*_):
    raise TimeoutError("replay exceeded 150 seconds")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", help="loopback URL of an already-running Ollama server")
    parser.add_argument("--model")
    parser.add_argument("--policy", choices=("main", "format"))
    parser.add_argument("--server-log", type=Path)
    parser.add_argument("--rep", type=int, default=0)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--performance", action="store_true")
    modes.add_argument("--mimo-ordered", action="store_true")
    parser.add_argument("--cold-prefill", action="store_true", help="start with the long prompt in a performance run")
    parser.add_argument("--tokens", type=int, help="cap long decode in the performance run")
    args = parser.parse_args()
    if not all((args.host, args.model, args.policy)):
        parser.error("--host, --model and --policy are required for a replay")
    if not args.mimo_ordered and args.server_log is None:
        parser.error("--server-log is required for MLX replays")
    if args.cold_prefill and not args.performance:
        parser.error("--cold-prefill requires --performance")
    if args.rep < 0 or (args.tokens is not None and args.tokens < 1):
        parser.error("--rep must be nonnegative and --tokens must be positive")
    try:
        catalog_upstream(args.host)
    except ValueError as error:
        parser.error(str(error))

    signal.signal(signal.SIGALRM, timeout)
    if args.mimo_ordered:
        mimo_ordered(args)
        return
    request(args.host, {"model": args.model, "runner": "mlx", "messages": [], "stream": False,
                        "keep_alive": "5m", "options": {"num_ctx": 12288}}, stream=False)
    if args.performance:
        performance(args)
    else:
        quality(args)


if __name__ == "__main__":
    main()
