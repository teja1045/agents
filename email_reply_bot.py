from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import re
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

DEFAULT_INDEX_PATH = Path("data/index.pkl")
OLLAMA_URL = "http://localhost:11434/api/generate"
TOKEN_RE = re.compile(r"[a-zA-Z0-9']+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


@dataclass
class EmailReplyIndex:
    incoming: list[str]
    replies: list[str]
    doc_vectors: list[dict[str, float]]
    idf: dict[str, float]

    @classmethod
    def from_dataset(cls, dataset_path: Path) -> "EmailReplyIndex":
        incoming: list[str] = []
        replies: list[str] = []

        with dataset_path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                raise ValueError("Dataset must include a header row.")
            required = {"incoming", "reply"}
            missing = required - set(reader.fieldnames)
            if missing:
                raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

            for row in reader:
                inc = (row.get("incoming") or "").strip()
                rep = (row.get("reply") or "").strip()
                if inc and rep:
                    incoming.append(inc)
                    replies.append(rep)

        if not incoming:
            raise ValueError("Dataset has no usable rows.")

        idf = cls._compute_idf(incoming)
        doc_vectors = [cls._to_tfidf_vector(text, idf) for text in incoming]
        return cls(incoming=incoming, replies=replies, doc_vectors=doc_vectors, idf=idf)

    @staticmethod
    def _compute_idf(documents: list[str]) -> dict[str, float]:
        n_docs = len(documents)
        df_counter: Counter[str] = Counter()
        for text in documents:
            df_counter.update(set(tokenize(text)))
        return {token: math.log((1 + n_docs) / (1 + freq)) + 1.0 for token, freq in df_counter.items()}

    @staticmethod
    def _to_tfidf_vector(text: str, idf: dict[str, float]) -> dict[str, float]:
        tokens = tokenize(text)
        if not tokens:
            return {}
        tf_counts = Counter(tokens)
        max_tf = max(tf_counts.values())
        vec: dict[str, float] = {}
        for token, count in tf_counts.items():
            if token in idf:
                tf = count / max_tf
                vec[token] = tf * idf[token]
        return vec

    @staticmethod
    def _cosine_similarity(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        common = set(a).intersection(b)
        dot = sum(a[t] * b[t] for t in common)
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def find_similar(self, email_text: str, top_k: int) -> list[tuple[str, str, float]]:
        query = self._to_tfidf_vector(email_text, self.idf)
        scored = []
        for i, vec in enumerate(self.doc_vectors):
            scored.append((i, self._cosine_similarity(query, vec)))
        scored.sort(key=lambda x: x[1], reverse=True)
        result = []
        for idx, score in scored[: max(1, top_k)]:
            result.append((self.incoming[idx], self.replies[idx], float(score)))
        return result

    def save(self, index_path: Path) -> None:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        with index_path.open("wb") as fh:
            pickle.dump(self, fh)

    @classmethod
    def load(cls, index_path: Path) -> "EmailReplyIndex":
        with index_path.open("rb") as fh:
            return pickle.load(fh)


def build_prompt(incoming_email: str, examples: Iterable[tuple[str, str, float]]) -> str:
    chunks = []
    for i, (incoming, reply, score) in enumerate(examples, start=1):
        chunks.append(
            f"Example {i} (similarity={score:.3f}):\nIncoming:\n{incoming}\n\nReply:\n{reply}\n"
        )
    return (
        "You are an assistant that writes clear, professional email replies.\n"
        "Match the tone/style of the examples. Keep it concise and actionable.\n"
        "Return only the final email body, no extra commentary.\n\n"
        "Reference examples:\n"
        + "\n".join(chunks)
        + "\nDraft a reply for this incoming email:\n"
        + incoming_email
    )


def generate_with_ollama(prompt: str, model: str) -> str:
    payload = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
    request = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not connect to Ollama at {OLLAMA_URL}: {exc}") from exc
    return (data.get("response") or "").strip()


def cmd_build_index(args: argparse.Namespace) -> None:
    index = EmailReplyIndex.from_dataset(args.dataset)
    index.save(args.index)
    print(f"Index built with {len(index.incoming)} examples at {args.index}")


def cmd_draft(args: argparse.Namespace) -> None:
    index = EmailReplyIndex.load(args.index)
    examples = index.find_similar(args.email, args.top_k)
    prompt = build_prompt(args.email, examples)
    try:
        reply = generate_with_ollama(prompt, args.model)
    except RuntimeError as exc:
        print(exc)
        return
    print("\n--- Draft Reply ---\n")
    print(reply)


def cmd_chat(args: argparse.Namespace) -> None:
    index = EmailReplyIndex.load(args.index)
    print("Email Reply Chatbot. Type 'exit' to quit.\n")
    while True:
        incoming = input("Incoming email\n> ").strip()
        if incoming.lower() in {"exit", "quit"}:
            print("Bye.")
            return
        examples = index.find_similar(incoming, args.top_k)
        prompt = build_prompt(incoming, examples)
        try:
            reply = generate_with_ollama(prompt, args.model)
        except RuntimeError as exc:
            print(exc)
            continue
        print("\n--- Draft Reply ---\n")
        print(reply)
        print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local email reply assistant (retrieval + Ollama)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-index", help="Build retrieval index from CSV dataset")
    p_build.add_argument("--dataset", type=Path, required=True, help="CSV with incoming,reply columns")
    p_build.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH, help="Index output path")
    p_build.set_defaults(func=cmd_build_index)

    p_draft = sub.add_parser("draft", help="Draft one reply")
    p_draft.add_argument("--email", required=True, help="Incoming email text")
    p_draft.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH, help="Index file path")
    p_draft.add_argument("--model", default="llama3.1:8b", help="Ollama model name")
    p_draft.add_argument("--top-k", type=int, default=3, help="Similar examples to retrieve")
    p_draft.set_defaults(func=cmd_draft)

    p_chat = sub.add_parser("chat", help="Interactive drafting session")
    p_chat.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH, help="Index file path")
    p_chat.add_argument("--model", default="llama3.1:8b", help="Ollama model name")
    p_chat.add_argument("--top-k", type=int, default=3, help="Similar examples to retrieve")
    p_chat.set_defaults(func=cmd_chat)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
