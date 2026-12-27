"""Local smoke test with synthetic data. No corpus, API keys or remote requests."""

import argparse
import json
import subprocess
import time

import httpx
import psutil

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="qwen3.5:4b-q4_K_M")
args = parser.parse_args()
client = httpx.Client(base_url="http://127.0.0.1:11434/api/", trust_env=False, timeout=180)
print(client.get("version").raise_for_status().json(), flush=True)
model = client.post("show", json={"model": args.model}).raise_for_status().json()
print(model["details"], model.get("capabilities"))


def gpu():
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
        text=True,
    ).strip()


print("idle", gpu(), psutil.virtual_memory().available)
for task, question in [
    ("instruction", "Reply with exactly READY"),
    (
        "summary",
        "Summarize in one sentence: Mira took the blue key from Halen and used it to open the tower.",
    ),
    ("entities", "Extract both personal names in order into names: Mira took a key from Halen."),
]:
    body = dict(
        model=args.model,
        stream=True,
        think=False,
        messages=[dict(role="user", content=question)],
        options=dict(num_ctx=4096, num_predict=128, temperature=0, seed=42),
    )
    if task == "entities":
        body["format"] = dict(
            type="object",
            properties=dict(names=dict(type="array", items=dict(type="string"))),
            required=["names"],
        )
    start = time.perf_counter()
    first = None
    answer = ""
    with client.stream("POST", "chat", json=body) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            packet = json.loads(line)
            piece = packet["message"]["content"]
            if piece and first is None:
                first = time.perf_counter() - start
            answer += piece
    elapsed = time.perf_counter() - start
    assert packet["done"] and answer
    print(
        json.dumps(
            dict(
                task=task,
                answer=answer,
                seconds=elapsed,
                first=first,
                tokens=packet["eval_count"],
                tokens_per_s=1e9 * packet["eval_count"] / packet["eval_duration"],
                gpu=gpu(),
            )
        ),
        flush=True,
    )
    if task == "instruction":
        subprocess.run(["ollama", "ps"], check=True)
        assert answer.strip() == "READY"
    if task == "entities":
        assert json.loads(answer)["names"] == ["Mira", "Halen"]
client.close()
