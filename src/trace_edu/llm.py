"""Cached, logged LLM calls with retries for malformed output."""
import hashlib
import json
import os
import time
from pathlib import Path

from pydantic import BaseModel, ValidationError

from trace_edu.state import LogEntry


class Malformed(Exception):
    def __init__(self, message, entries):
        super().__init__(message)
        self.entries = entries


def write_atomic(path: Path, text: str):
    """A stop part-way through never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def ollama_backend(model: str, think: bool):
    """Returns (digest, call). call(prompt, schema, options) -> (text, prompt_tokens, output_tokens)."""
    import ollama
    digest = next((m.digest for m in ollama.list().models if m.model == model), None)
    if digest is None:
        raise RuntimeError(f"{model} is not pulled: run `ollama pull {model}`")

    def call(prompt, schema, options):
        r = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}],
                        think=think, format=schema, options=options)
        return r.message.content, r.prompt_eval_count or 0, r.eval_count or 0

    return digest, call


class LLM:
    def __init__(self, model, digest, call, cache_dir: Path, log_file: Path, options: dict, retries=2):
        self.model, self.digest, self.call = model, digest, call
        self.cache_dir, self.log_file = cache_dir, log_file
        self.options, self.retries = options, retries

    def _once(self, agent, prompt, schema, seed):
        options = {**self.options, "seed": seed}
        key = hashlib.sha256(json.dumps([self.digest, prompt, schema, options],
                                        sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / f"{key}.json"
        cached = path.exists()
        if cached:
            rec = json.loads(path.read_text(encoding="utf-8"))
        else:
            start = time.perf_counter()
            text, n_in, n_out = self.call(prompt, schema, options)
            rec = {"text": text, "prompt_tokens": n_in, "output_tokens": n_out,
                   "latency": time.perf_counter() - start}
            write_atomic(path, json.dumps(rec))
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps({"agent": agent, "model": self.model, "digest": self.digest,
                                    "key": key, "seed": seed, "prompt": prompt, **rec}) + "\n")
        entry = LogEntry(agent=agent, model=self.model, prompt_hash=key[:16], cached=cached,
                         tokens=rec["prompt_tokens"] + rec["output_tokens"], latency=rec["latency"])
        return rec["text"], entry

    def ask(self, agent: str, prompt: str, out: type[BaseModel], schema: dict, seed: int, check=None):
        """Returns (parsed object, log entries). Each retry uses a new seed."""
        entries = []
        for attempt in range(self.retries + 1):
            text, entry = self._once(agent, prompt, schema, seed + 1000 * attempt)
            entries.append(entry)
            try:
                value = out.model_validate_json(text)
                if check:
                    check(value)
                return value, entries
            except (ValidationError, ValueError) as e:
                entry.note = f"malformed: {type(e).__name__}"
        raise Malformed(f"{agent}: malformed output {self.retries + 1} times", entries)
