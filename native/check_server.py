"""End-to-end check of the native server: same answers as the MLX server, then memory.

    python3 native/check_server.py                 # starts both servers itself
"""

from __future__ import annotations

import json
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "exports/tinyllm-v9-jarvis2"
sys.path.insert(0, str(ROOT / "scripts"))
from bench_cases import CASES  # noqa: E402

TOOL_PROMPTS = [
    "Combien font 45+12 ?", "Calcule (12+8)*3.", "Quel jour sommes-nous ?",
    "Combien font 7*8 ?", "Combien font 100/4 ?", "Quelle est la date d'aujourd'hui ?",
]


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start(command):
    port = free_port()
    process = subprocess.Popen(
        [*command, "--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(200):
        try:
            urllib.request.urlopen(url + "/health", timeout=1).read()
            return process, url
        except OSError:
            if process.poll() is not None:
                raise SystemExit(process.stderr.read().decode()[-2000:])
            time.sleep(0.1)
    raise SystemExit("server did not start")


def post(url, body):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    request = urllib.request.Request(
        url + "/v1/chat/completions", data, {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def answer(url, messages, stream=False, **params):
    status, body = post(url, {"messages": messages, "stream": stream, **params})
    if status != 200:
        raise AssertionError(f"http {status}: {body[:200]}")
    if not stream:
        data = json.loads(body)
        return data["choices"][0]["message"]["content"], data["usage"]
    chunks = [json.loads(l[6:]) for l in body.splitlines() if l.startswith("data: {")]
    assert body.rstrip().endswith("data: [DONE]")
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if "choices" in c)
    return text.strip(), chunks[-1]["usage"]


def conversations():
    for case in CASES:
        yield [{"role": r, "content": c} for r, c in case.context] + [
            {"role": "user", "content": case.prompt}
        ]
    for prompt in TOOL_PROMPTS:
        yield [{"role": "user", "content": prompt}]


def long_history():
    messages = []
    for i in range(30):
        messages.append({"role": "user", "content": f"Question {i} : parle-moi de la mer et des bateaux."})
        messages.append({"role": "assistant", "content": "La mer est vaste et les bateaux la traversent."})
    return messages + [{"role": "user", "content": "Raconte-moi une longue histoire."}]


def footprint(pid) -> str:
    out = subprocess.run(["footprint", str(pid)], capture_output=True, text=True).stdout
    return "  ".join(m.strip() for m in re.findall(r"phys_footprint(?:_peak)?: [^\n]+", out))


def main() -> None:
    old, old_url = start([str(BUNDLE / ".venv/bin/python"), "-B", str(BUNDLE / "server.py")])
    new, new_url = start([sys.executable, "-B", str(ROOT / "native/server.py")])
    try:
        total, differences, broken = 0, [], 0
        # Penalties off: the two servers apply them to different histories.
        greedy = {"temperature": 0, "max_tokens": 100, "repetition_penalty": 1.0, "no_repeat_ngram_size": 0}
        for messages in conversations():
            total += 1
            expected = answer(old_url, messages, **greedy)
            got = answer(new_url, messages, **greedy)
            streamed = answer(new_url, messages, stream=True, **greedy)
            assert got[0] == streamed[0], ("stream differs", got[0], streamed[0])
            old_streamed = answer(old_url, messages, stream=True, **greedy)[0]
            broken += old_streamed != expected[0]
            if expected != got:
                differences.append((messages[-1]["content"], expected[0], got[0]))
        print(f"greedy answers identical to MLX server: {total - len(differences)}/{total}")
        for prompt, expected, got in differences[:5]:
            print(f"  {prompt!r}\n    mlx    {expected[:150]!r}\n    native {got[:150]!r}")

        print(f"MLX server answers altered by its own streaming: {broken}/{total}")

        for body in (b"not json", {"messages": []}, {"messages": [{"role": "assistant", "content": "x"}]}):
            a, b = post(old_url, body)[0], post(new_url, body)[0]
            assert a == b, (body, a, b)
        print("error status codes: identical")

        old.terminate()
        print("memory, just started + test above:", footprint(new.pid))
        requests = [*conversations()]
        for i in range(200):
            if i % 10 == 0:
                messages, params = long_history(), {"max_tokens": 256}
            else:
                messages, params = requests[i % len(requests)], {"max_tokens": 100}
            answer(new_url, messages, stream=i % 2 == 0, temperature=0.5, seed=i, **params)
        answer(new_url, [{"role": "user", "content": "bateau " * 2000}], max_tokens=256)
        print("memory after 200 mixed requests:  ", footprint(new.pid))
        health = json.loads(urllib.request.urlopen(new_url + "/health").read())
        rss = subprocess.check_output(["ps", "-o", "rss=", "-p", str(new.pid)], text=True)
        print(f"/health memory_bytes {health['memory_bytes'] / 2**20:.1f} MiB | RSS {int(rss) / 1024:.1f} MiB")
    finally:
        old.terminate()
        new.terminate()


if __name__ == "__main__":
    main()
