#!/usr/bin/env python3
"""Standardized G3 (Accuracy & Prefix-Cache Consistency) + G4 (E2E Serving Latency/Throughput) suite
for GLM-5.3-Flash TP4 on Ascend 950 (Baseline vs third-party operator PR).

Uses only Python standard library so it runs anywhere with zero external deps and bypasses proxies.
"""
import argparse
import asyncio
import json
import os
import re
import statistics
import subprocess
import time
import urllib.request
from typing import Any, Dict, List

# 20 deterministic math/reasoning prompts with verifiable exact numeric answers (GSM8K-style)
MATH_TASKS = [
    ("A store sells apples for $3 each and oranges for $2 each. Maria buys 7 apples and 5 oranges. How much does she pay in total? End your answer with #### <number>.", 31),
    ("A train travels at 85 km/h for 4 hours, then at 60 km/h for 3 hours. What is the total distance traveled in km? End your answer with #### <number>.", 520),
    ("John has 144 marbles. He gives 1/4 of them to Alice and 1/3 of the remaining marbles to Bob. How many marbles does John have left? End your answer with #### <number>.", 72),
    ("A rectangular garden is 18 meters long and 12 meters wide. If fencing costs $7 per meter, how much does it cost to fence the entire perimeter? End your answer with #### <number>.", 420),
    ("A factory produces 240 widgets per hour. After an upgrade, production increases by 25%. How many widgets does it produce in an 8-hour shift? End your answer with #### <number>.", 2400),
    ("Sarah saves $45 every week. How many weeks will it take her to save at least $720? End your answer with #### <number>.", 16),
    ("There are 36 students in a class. 5/9 of them are girls. How many boys are in the class? End your answer with #### <number>.", 16),
    ("A bookstore had 520 books. On Monday it sold 135 books, on Tuesday it sold 88 books, and on Wednesday it received a shipment of 210 books. How many books does it have now? End your answer with #### <number>.", 507),
    ("A baker bakes 15 trays of cookies with 24 cookies per tray. He packs them into boxes of 12 cookies each. How many boxes does he fill? End your answer with #### <number>.", 30),
    ("If 5 notebooks cost $35, how much do 13 notebooks cost at the same rate? End your answer with #### <number>.", 91),
    ("A car uses 8 liters of fuel to travel 100 km. How many liters of fuel are needed to travel 650 km? End your answer with #### <number>.", 52),
    ("In a tournament, a team earns 3 points for a win, 1 point for a draw, and 0 for a loss. A team played 18 games, won 11, and drew 4. How many points did it earn? End your answer with #### <number>.", 37),
    ("A laptop originally costs $1200. It is discounted by 15%, and then a 10% sales tax is applied to the discounted price. What is the final price in dollars? End your answer with #### <number>.", 1122),
    ("Three siblings share $540 in the ratio 2:3:4. How much money does the sibling with the largest share receive? End your answer with #### <number>.", 240),
    ("A tank holds 900 liters of water. A pipe fills it at 30 liters per minute while a drain empties it at 12 liters per minute. Starting from empty, how many minutes to fill the tank? End your answer with #### <number>.", 50),
    ("A conference room has 14 rows of chairs with 16 chairs in each row. If 185 people attend, how many chairs are empty? End your answer with #### <number>.", 39),
    ("The average of 5 numbers is 28. Four of the numbers are 20, 25, 30, and 33. What is the fifth number? End your answer with #### <number>.", 32),
    ("Compute 17 * 23 + 19 * 11 carefully step by step. End your answer with #### <number>.", 600),
    ("A printer prints 48 pages per minute. How many seconds does it take to print 360 pages? End your answer with #### <number>.", 450),
    ("A box weighs 2 kg when empty. When filled with 18 identical bricks, it weighs 56 kg. How much does each brick weigh in kg? End your answer with #### <number>.", 3),
]

SHARED_LONG_PREFIX = (
    "You are an expert systems architect reviewing the Ascend 950 inference engine specification. "
    + " ".join(
        f"Section {i}: Module M{i} uses hybrid KDA linear attention layers with head dimension 128, "
        f"chunk size 32, recurrent state tensor [H, K, V], and sparse DSA layers with page size 64 "
        f"and key indexer topk 2048 for efficient long-context serving on NPU cluster node {i % 8}."
        for i in range(1, 55)
    )
    + "\nBased strictly on the specification above, answer concisely: "
)

PREFIX_QUESTIONS = [
    "What is the head dimension of the KDA linear attention layers?",
    "What is the chunk size specified for KDA layers?",
    "What is the page size used by the sparse DSA layers?",
    "What is the topk value of the key indexer?",
    "What is the recurrent state tensor shape notation?",
]


def get_npu_hbm_mb(cards: List[int]) -> Dict[str, Any]:
    """Query per-card HBM usage rapidly without probing unhealthy/critical cards."""
    res: Dict[str, Any] = {}
    for c in cards:
        try:
            out = subprocess.check_output(
                ["npu-smi", "info", "-t", "usages", "-i", str(c)],
                text=True,
                timeout=10,
            )
            m_cap = re.search(r"HBM Capacity\(MB\)\s*:\s*(\d+)", out)
            m_pct = re.search(r"HBM Usage Rate\(%\)\s*:\s*(\d+)", out)
            if m_cap and m_pct:
                cap = int(m_cap.group(1))
                pct_val = int(m_pct.group(1))
                res[f"npu_{c}"] = {"capacity_mb": cap, "usage_pct": pct_val, "approx_used_mb": int(cap * pct_val / 100)}
        except Exception:
            continue
    return res


def http_post_json(url: str, payload: dict, timeout: int = 300) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


async def stream_completion(host: str, port: int, model: str, prompt: str, max_tokens: int) -> Dict[str, Any]:
    """Raw asyncio HTTP/1.1 SSE streaming client (zero external deps, ignores proxies)."""
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")

    t0 = time.perf_counter()
    reader, writer = await asyncio.open_connection(host, port)
    req = (
        f"POST /v1/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("utf-8") + payload
    writer.write(req)
    await writer.drain()

    status_line = (await reader.readline()).decode("utf-8", errors="replace").strip()
    is_chunked = False
    while True:
        hline = (await reader.readline()).decode("utf-8", errors="replace")
        if hline in ("\r\n", "\n", ""):
            break
        if "transfer-encoding" in hline.lower() and "chunked" in hline.lower():
            is_chunked = True

    first_token_t = None
    usage = {}
    output_chunks = 0

    async def iter_lines():
        if not is_chunked:
            while True:
                line = await reader.readline()
                if not line:
                    break
                yield line.decode("utf-8", errors="replace")
        else:
            buf = b""
            while True:
                size_line = await reader.readline()
                if not size_line:
                    break
                s = size_line.strip().split(b";")[0]
                if not s:
                    continue
                n = int(s, 16)
                if n == 0:
                    await reader.readline()
                    break
                chunk = await reader.readexactly(n)
                await reader.readline()
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    yield line.decode("utf-8", errors="replace")
            if buf:
                yield buf.decode("utf-8", errors="replace")

    async for line in iter_lines():
        line = line.strip()
        if not line.startswith("data: "):
            continue
        data_str = line[6:].strip()
        if data_str == "[DONE]":
            break
        try:
            obj = json.loads(data_str)
        except Exception:
            continue
        if obj.get("usage"):
            usage = obj["usage"]
        choices = obj.get("choices") or []
        if choices and choices[0].get("text"):
            now = time.perf_counter()
            if first_token_t is None:
                first_token_t = now
            output_chunks += 1

    t_end = time.perf_counter()
    writer.close()
    try:
        await writer.wait_closed()
    except Exception:
        pass

    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", output_chunks)
    ttft_ms = (first_token_t - t0) * 1000.0 if first_token_t else (t_end - t0) * 1000.0
    e2e_ms = (t_end - t0) * 1000.0
    decode_tokens = max(completion_tokens - 1, 1)
    tpot_ms = ((t_end - first_token_t) * 1000.0 / decode_tokens) if first_token_t else 0.0
    return {
        "status": status_line,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2e_ms": e2e_ms,
    }


def make_prompt_of_approx_tokens(target_tokens: int, salt: str) -> str:
    # Unique per-request prefix salt prevents RadixCache from bypassing prefill in G4
    base_unit = f"Trace {salt} Ascend 950 KDA hybrid transformer serving benchmark segment "
    reps = max(1, target_tokens // 13)
    return " ".join(f"{base_unit}idx{i}." for i in range(reps)) + " Summarize the numeric pattern in detail:"


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def extract_number(text: str):
    m = re.search(r"####\s*(-?\d+(?:\.\d+)?)", text)
    if m:
        return float(m.group(1))
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    return float(nums[-1]) if nums else None


async def run_g4_case(host: str, port: int, model: str, isl: int, osl: int, conc: int, tag: str) -> Dict[str, Any]:
    num_req = max(conc, 4) if conc <= 8 else conc
    ts = int(time.time())
    prompts = [make_prompt_of_approx_tokens(isl, f"R{conc:02d}_{i:02d}_{ts % 100000:05d}") for i in range(num_req)]
    sem = asyncio.Semaphore(conc)

    async def worker(p: str):
        async with sem:
            return await stream_completion(host, port, model, p, osl)

    t0 = time.perf_counter()
    results = await asyncio.gather(*(worker(p) for p in prompts))
    wall_s = time.perf_counter() - t0

    ttfts = [r["ttft_ms"] for r in results]
    tpots = [r["tpot_ms"] for r in results]
    e2es = [r["e2e_ms"] for r in results]
    tot_in = sum(r["prompt_tokens"] for r in results)
    tot_out = sum(r["completion_tokens"] for r in results)

    return {
        "isl_target": isl,
        "osl_target": osl,
        "concurrency": conc,
        "num_requests": num_req,
        "avg_prompt_tokens": round(tot_in / len(results), 1),
        "avg_completion_tokens": round(tot_out / len(results), 1),
        "wall_s": round(wall_s, 3),
        "ttft_p50_ms": round(pct(ttfts, 50), 2),
        "ttft_p95_ms": round(pct(ttfts, 95), 2),
        "ttft_mean_ms": round(statistics.mean(ttfts), 2),
        "tpot_p50_ms": round(pct(tpots, 50), 2),
        "tpot_p95_ms": round(pct(tpots, 95), 2),
        "tpot_mean_ms": round(statistics.mean(tpots), 2),
        "e2e_p50_ms": round(pct(e2es, 50), 2),
        "output_tok_per_s": round(tot_out / wall_s, 2),
        "total_tok_per_s": round((tot_in + tot_out) / wall_s, 2),
    }


def run_g3(host: str, port: int, model: str) -> Dict[str, Any]:
    url = f"http://{host}:{port}/v1/completions"
    math_results = []
    correct = 0
    for idx, (prompt, expected) in enumerate(MATH_TASKS):
        resp = http_post_json(url, {
            "model": model,
            "prompt": f"Solve step by step and end with #### <number>.\nQuestion: {prompt}\nAnswer:",
            "max_tokens": 256,
            "temperature": 0.0,
            "logprobs": 5,
        })
        ch = resp["choices"][0]
        text = ch["text"]
        pred = extract_number(text)
        ok = pred is not None and abs(pred - expected) < 1e-3
        if ok:
            correct += 1
        lp = ch.get("logprobs") or {}
        math_results.append({
            "id": idx,
            "expected": expected,
            "predicted": pred,
            "correct": ok,
            "text": text,
            "tokens": lp.get("tokens", [])[:64],
            "token_logprobs": lp.get("token_logprobs", [])[:64],
        })

    # Prefix-cache cold vs hit consistency check (critical for stateful KDA RadixCache)
    prefix_cold = []
    prefix_hit = []
    for bucket in (prefix_cold, prefix_hit):
        for q_idx, q in enumerate(PREFIX_QUESTIONS):
            resp = http_post_json(url, {
                "model": model,
                "prompt": SHARED_LONG_PREFIX + q + "\nAnswer:",
                "max_tokens": 64,
                "temperature": 0.0,
                "logprobs": 5,
            })
            ch = resp["choices"][0]
            lp = ch.get("logprobs") or {}
            bucket.append({
                "q_idx": q_idx,
                "text": ch["text"],
                "tokens": lp.get("tokens", []),
                "token_logprobs": lp.get("token_logprobs", []),
                "usage": resp.get("usage", {}),
            })

    cache_exact_matches = sum(
        1 for a, b in zip(prefix_cold, prefix_hit) if a["text"] == b["text"]
    )
    return {
        "math_total": len(MATH_TASKS),
        "math_correct": correct,
        "math_accuracy": round(correct / len(MATH_TASKS), 4),
        "math_samples": math_results,
        "prefix_cache_total": len(PREFIX_QUESTIONS),
        "prefix_cache_cold_vs_hit_exact_match": cache_exact_matches,
        "prefix_cold": prefix_cold,
        "prefix_hit": prefix_hit,
    }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--model", default="GLM-5.3-Flash")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30010)
    ap.add_argument("--cards", default="0,1,5,7")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cards = [int(x) for x in args.cards.split(",") if x.strip()]

    print(f"[{args.mode}] Running warmup...")
    for i in range(2):
        r = await stream_completion(args.host, args.port, args.model, f"Warmup request {i}: count from 1 to 10.", 32)
        print(f"  warmup {i}: ttft={r['ttft_ms']:.1f}ms tpot={r['tpot_ms']:.2f}ms out_tok={r['completion_tokens']}")

    print(f"[{args.mode}] Running G3 Accuracy (20 math) + Prefix-Cache Consistency (5x2 long-prefix)...")
    t_g3 = time.perf_counter()
    g3 = run_g3(args.host, args.port, args.model)
    print(
        f"  G3 done in {time.perf_counter() - t_g3:.1f}s: "
        f"math={g3['math_correct']}/{g3['math_total']} ({g3['math_accuracy']*100:.1f}%), "
        f"prefix_cache_exact={g3['prefix_cache_cold_vs_hit_exact_match']}/{g3['prefix_cache_total']}"
    )

    g4_matrix = [
        (512, 128, 1),
        (512, 128, 4),
        (512, 128, 8),
        (512, 128, 16),
        (2048, 128, 1),
        (2048, 128, 4),
        (2048, 128, 8),
        (4096, 128, 1),
        (4096, 128, 4),
    ]
    g4_results = []
    print(f"[{args.mode}] Running G4 Serving Matrix ({len(g4_matrix)} configs)...")
    for isl, osl, conc in g4_matrix:
        res = await run_g4_case(args.host, args.port, args.model, isl, osl, conc, args.mode)
        g4_results.append(res)
        print(
            f"  ISL={isl:4d} OSL={osl:3d} C={conc:2d} (in={res['avg_prompt_tokens']:.0f}, out={res['avg_completion_tokens']:.0f}) | "
            f"TTFT_P50={res['ttft_p50_ms']:7.1f}ms | "
            f"TPOT_P50={res['tpot_p50_ms']:6.2f}ms | "
            f"OutTok/s={res['output_tok_per_s']:7.1f} | "
            f"TotTok/s={res['total_tok_per_s']:8.1f}"
        )

    print(f"[{args.mode}] Sampling NPU HBM usage once...")
    hbm_after = get_npu_hbm_mb(cards)
    print(f"  HBM (MB): {hbm_after}")

    out_obj = {
        "mode": args.mode,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": "Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8",
        "tp_size": len(cards),
        "cards": cards,
        "cann": "9.2.1",
        "hbm_after_mb": hbm_after,
        "g3": g3,
        "g4": g4_results,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)
    print(f"[{args.mode}] Saved full results to {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
