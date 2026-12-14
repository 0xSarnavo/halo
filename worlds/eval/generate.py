"""What every offline eval shares: batched transformers generation and the bootstrap interval of a mean.

Generation runs in one process (no server, no API key); torch and transformers load only when it is called, so
grading and summaries stay pure Python.
"""

import random
import statistics
import sys
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BOOTSTRAP_SAMPLES = 2000


def request_vllm(url: str, body: dict) -> tuple[str, int]:
    """Ask the served model once, retrying transient HTTP and connection failures."""
    from worlds.gen.teach import _text, _thinking

    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("VLLM_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    endpoint = url.rstrip("/") + "/v1/chat/completions"
    for attempt in range(3):
        try:
            request = urllib.request.Request(endpoint, data=json.dumps(body).encode(), headers=headers)
            with urllib.request.urlopen(request, timeout=180) as response:
                data = json.load(response)
            message = data["choices"][0]["message"]
            output = "\n".join(part for part in (_thinking(message), _text(message.get("content"))) if part)
            return output, int((data.get("usage") or {}).get("completion_tokens") or 0)
        except urllib.error.HTTPError as err:
            if err.code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"vLLM returned HTTP {err.code}") from err
        except (urllib.error.URLError, TimeoutError, ConnectionError, KeyError, IndexError, ValueError) as err:
            pass
        if attempt < 2:
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("vLLM request failed after 3 tries")


def generate_vllm(url: str, model: str, chats: list[list[dict]], max_tokens: int,
                  temperature: float, seed: int, concurrency: int,
                  reasoning_effort: str | None = None) -> tuple[list[tuple[str, int]], int]:
    """Generate in prompt order; failed requests become empty answers and count as errors."""
    def one(index_chat: tuple[int, list[dict]]) -> tuple[str, int, bool]:
        index, chat = index_chat
        body = {"model": model, "messages": chat, "max_tokens": max_tokens,
                "temperature": temperature, "seed": seed * 100000 + index}
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
        try:
            output, tokens = request_vllm(url, body)
            return output, tokens, False
        except RuntimeError as err:
            sys.stderr.write(f"prompt {index}: {err}\n")
            return "", 0, True

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(one, enumerate(chats)))
    return [(output, tokens) for output, tokens, _ in results], sum(error for _, _, error in results)


def bootstrap_ci(values: list[float], seed: int) -> tuple[float, float]:
    """95% bootstrap interval of the mean."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(BOOTSTRAP_SAMPLES))
    return (means[int(0.025 * BOOTSTRAP_SAMPLES)], means[int(0.975 * BOOTSTRAP_SAMPLES)])


def generate_transformers(model_id: str, adapter: str | None, chats: list[list[dict]], max_new_tokens: int,
                          batch_size: int, temperature: float, seed: int) -> list[tuple[str, int]]:  # fmt: skip
    """Generates one output per chat with transformers; returns (text, generated token count) pairs."""
    import torch  # noqa: PLC0415  (only the generation path needs torch; grading stays pure Python)
    from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    if adapter:
        from peft import PeftModel  # noqa: PLC0415

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    outputs: list[tuple[str, int]] = []
    for start in range(0, len(chats), batch_size):
        inputs = tokenizer.apply_chat_template(
            chats[start : start + batch_size], add_generation_prompt=True, return_tensors="pt", padding=True,
            return_dict=True,
        ).to("cuda")  # fmt: skip
        with torch.no_grad():
            generated = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=temperature > 0, temperature=temperature or None,
                pad_token_id=tokenizer.pad_token_id,
            )  # fmt: skip
        new_tokens = generated[:, inputs["input_ids"].shape[1] :]
        for row in new_tokens:
            count = int((row != tokenizer.pad_token_id).sum())
            outputs.append((tokenizer.decode(row, skip_special_tokens=True), count))
        sys.stdout.write(f"generated {min(start + batch_size, len(chats))}/{len(chats)}\n")
        sys.stdout.flush()
    return outputs
