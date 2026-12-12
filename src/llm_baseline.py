"""LLM baselines: zero-shot and retrieval-augmented few-shot (RAG) transcript classification.

* The class definitions in the prompt restate the labelling rules of ``src/labels.py`` (written before
  any model was trained); they were not adjusted after looking at model errors.
* RAG retrieves labelled examples **only from the training split** of the split being evaluated:
  the k/2 most similar transcripts of each class (cosine similarity of the cached RoBERTa transcript
  embeddings), presented in a seeded random order.
* Score = P("A") renormalised over {"A", "B"} from the first-token log-probabilities. Models that do not
  return log-probabilities are asked for a JSON label + confidence instead ("verbalized" scoring).
* Every request/response is cached (JSONL keyed by a hash of model + messages), so results are
  reproducible offline and re-running never re-bills.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

SYSTEM = (
    "You classify transcripts of robocalls. Every call in this collection was cited by the U.S. Federal "
    "Trade Commission as an illegal robocall; none is legitimate. Decide which of two categories the call "
    "belongs to.\n\n"
    "A = impersonation scam: the caller poses as a government agency, a law-enforcement or legal body, or "
    "a named company or brand (including fake order, charge or account alerts).\n"
    "B = other illegal robocall: unsolicited telemarketing offers (for example warranties, credit-card "
    "rates, debt or student-loan relief, solar, discounts, travel, insurance) and informational or test "
    "calls; illegal, but not impersonation.\n\n"
    "Transcripts are automatic speech recognition output and may contain errors."
)
ANSWER_LOGPROB = "Answer with exactly one letter: A or B."
ANSWER_VERBAL = ('Answer only with JSON: {"label": "A" or "B", "confidence": integer 0-100 that the '
                 'label is A}.')
MAX_CHARS, EX_CHARS = 4000, 600


def _key(model: str, messages: list) -> str:
    return hashlib.sha256(json.dumps([model, messages], sort_keys=True).encode()).hexdigest()


class LLMClassifier:
    def __init__(self, model: str, cache_path: Path, scoring: str = "auto", workers: int = 8,
                 api_key: str | None = None):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self.model, self.scoring, self.workers = model, scoring, workers
        self.cache_path = cache_path
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = {}
        if cache_path.exists():
            for line in open(cache_path, encoding="utf-8"):
                r = json.loads(line)
                self.cache[r["key"]] = r
        self.lock = threading.Lock()

    # ------------------------------------------------------------------
    def messages(self, transcript: str, examples: list[tuple[str, int]] | None, verbal: bool) -> list:
        parts = []
        if examples:
            parts.append("Labelled examples from previously traced robocall campaigns:")
            for k, (t, lab) in enumerate(examples, 1):
                parts.append(f"Example {k} (category {'A' if lab == 1 else 'B'}):\n\"{t[:EX_CHARS]}\"")
            parts.append("")
        parts.append(f"Transcript to classify:\n\"{transcript[:MAX_CHARS]}\"")
        parts.append(ANSWER_VERBAL if verbal else ANSWER_LOGPROB)
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(parts)}]

    def _call(self, msgs: list, verbal: bool) -> dict:
        kw = dict(model=self.model, messages=msgs, seed=0)
        if verbal:
            kw.update(response_format={"type": "json_object"})
        else:
            kw.update(max_completion_tokens=1, logprobs=True, top_logprobs=20, temperature=0)
        for attempt in range(6):
            try:
                t0 = time.time()
                r = self.client.chat.completions.create(**kw)
                return {"raw": r.model_dump(), "latency_s": time.time() - t0}
            except Exception as e:
                msg = str(e)
                status = getattr(e, "status_code", None)
                if status is not None and status != 429 and status < 500:
                    raise  # bad request / no access: retrying cannot help
                time.sleep(min(60, 2 ** attempt + random.random()))  # rate limit or transient
        raise RuntimeError(f"OpenAI request failed repeatedly: {msg}")

    @staticmethod
    def _score(rec: dict, verbal: bool) -> tuple[float, str]:
        ch = rec["raw"]["choices"][0]
        if verbal:
            try:
                d = json.loads(ch["message"]["content"])
                return float(d["confidence"]) / 100.0, str(d["label"]).strip().upper()[:1]
            except Exception:
                return float("nan"), "?"
        top = ch["logprobs"]["content"][0]["top_logprobs"]
        lp = {"A": -math.inf, "B": -math.inf}
        for t in top:
            tok = t["token"].strip().upper()
            if tok in lp:
                lp[tok] = max(lp[tok], t["logprob"])
        a, b = lp["A"], lp["B"]
        if a == -math.inf and b == -math.inf:
            return float("nan"), ch["message"]["content"]
        m = max(a, b)
        pa = math.exp(a - m) / (math.exp(a - m) + math.exp(b - m))
        return pa, "A" if pa >= 0.5 else "B"

    def classify(self, items: list[tuple[str, str, list | None]]) -> dict[str, dict]:
        """items: (item_id, transcript, examples or None) -> {item_id: {prob, label, ...}}"""
        verbal = self.scoring == "verbalized"
        out, todo = {}, []
        for iid, text, ex in items:
            msgs = self.messages(text, ex, verbal)
            k = _key(self.model, msgs)
            if k in self.cache:
                out[iid] = self.cache[k]
            else:
                todo.append((iid, k, msgs))

        def work(job):
            iid, k, msgs = job
            res = self._call(msgs, verbal)
            p, lab = self._score(res, verbal)
            u = res["raw"].get("usage") or {}
            rec = {"key": k, "item": iid, "prob": p, "label": lab, "latency_s": res["latency_s"],
                   "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                   "model_returned": res["raw"].get("model"), "scoring": "verbalized" if verbal else "logprob"}
            with self.lock:
                with open(self.cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                self.cache[k] = rec
            return iid, rec

        with ThreadPoolExecutor(self.workers) as ex:
            futs = [ex.submit(work, j) for j in todo]
            for n, fu in enumerate(as_completed(futs), 1):
                iid, rec = fu.result()
                out[iid] = rec
                if n % 100 == 0:
                    print(f"    {self.model}: {n}/{len(todo)} new requests", flush=True)
        return out


def retrieve_examples(emb: np.ndarray, texts: list[str], y: np.ndarray, train_idx: np.ndarray,
                      query_idx: np.ndarray, k_per_class: int = 4, seed: int = 0) -> dict[int, list]:
    """Class-balanced nearest neighbours from the training split (cosine on L2-normalised embeddings)."""
    E = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    out = {}
    for q in query_idx:
        sims = E[train_idx] @ E[q]
        ex = []
        for c in (0, 1):
            cand = train_idx[y[train_idx] == c]
            s = sims[y[train_idx] == c]
            ex += [(texts[i], c) for i in cand[np.argsort(-s)[:k_per_class]]]
        random.Random(seed * 100003 + int(q)).shuffle(ex)
        out[int(q)] = ex
    return out
