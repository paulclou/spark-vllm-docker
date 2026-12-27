#!/usr/bin/env python3
"""Prepare one DeepSeek 1214 image test. Only --send contacts the server."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import http.client
import json
import os
import struct
import time
import zlib

MODEL = "mrfakename/DeepSeek-V4.1-Flash-1214-abliterated"
LIMIT = 64


def image_url(index, series):
    """Generate distinct 1080p PNGs. Appending images preserves the earlier pixels."""
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))

    # Vary separate channels so the three series stay disjoint at larger counts.
    shade = 255 - index
    green = series * 8
    pixel = bytes((shade, green, 0) if (series + index) % 2 == 0 else (0, green, shade))
    header = struct.pack(">IIBBBBB", 1920, 1080, 8, 2, 0, 0, 0)
    pixels = (b"\0" + pixel * 1920) * 1080
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
           + chunk(b"IDAT", zlib.compress(pixels, 1)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def prepare(count, series):
    content = [{"type": "text", "text": (
        "Name the colors of the first and last images in order. "
        "Answer with just two words separated by a space, each red or blue."
    )}]
    for i in range(count):
        content.append({"type": "image_url", "image_url": {"url": image_url(i, series)}})
    return json.dumps({
        "model": MODEL, "messages": [{"role": "user", "content": content}],
        "temperature": 0, "max_tokens": 64, "chat_template_kwargs": {"thinking": False},
    }).encode()


def send(case, *, host=None):
    count, series, body = case
    if host:
        connection = http.client.HTTPSConnection(host, 8000, timeout=180)
    else:
        connection = http.client.HTTPConnection("127.0.0.1", 8000, timeout=180)
    start = time.monotonic()
    try:
        connection.request("POST", "/v1/chat/completions", body, {
            "Authorization": "Bearer " + os.environ["VLLM_API_KEY"],
            "Content-Type": "application/json",
        })
        response = connection.getresponse()
        data = response.read()
    finally:
        connection.close()
    print(f"series={series} HTTP {response.status} elapsed={time.monotonic()-start:.2f}s")
    if count > LIMIT:
        return response.status == 400 and f"At most {LIMIT} image(s)".encode() in data
    if response.status != 200:
        return False
    result = json.loads(data)
    answer = result["choices"][0]["message"]["content"] or ""
    usage = result["usage"]
    details = usage.get("prompt_tokens_details") or {}
    print(f"series={series} prompt_tokens={usage['prompt_tokens']} "
          f"cached_tokens={details.get('cached_tokens', 'unreported')}")
    colors = ("red", "blue")
    expected = [colors[(series + i) % 2] for i in (0, count - 1)]
    return answer.lower().strip(" \n.").replace(",", " ").split() == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=int, choices=(5, 6, 8, 16, 17, 32, 48, LIMIT, LIMIT + 1))
    parser.add_argument("--pair", action="store_true", help="two concurrent, disjoint sets")
    parser.add_argument("--send", action="store_true", help="run the test on port 8000")
    parser.add_argument("--host", help="verified HTTPS hostname (default is local loopback HTTP)")
    args = parser.parse_args()
    if args.pair and args.images > LIMIT:
        parser.error("run the rejection check once, without --pair")
    cases = [(args.images, i, prepare(args.images, i)) for i in ((1, 2) if args.pair else (0,))]
    print(f"{len(cases)} request(s), {args.images} images each, "
          f"expect HTTP {400 if args.images > LIMIT else 200}", flush=True)
    if not args.send:
        print("Offline preview. No requests sent.")
        return
    if not os.environ.get("VLLM_API_KEY"):
        parser.error("export VLLM_API_KEY before using --send")
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        passed = list(pool.map(partial(send, host=args.host), cases))
    if not all(passed):
        raise SystemExit("FAIL (unexpected status, image limit or color response)")
    print("PASS")


if __name__ == "__main__":
    main()
