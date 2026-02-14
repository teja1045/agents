# Local Email Reply Assistant

A local-first chatbot that drafts email replies using your historical email/reply examples.

## How it works

1. Load your old emails from a CSV (`incoming`, `reply`).
2. Retrieve the most similar examples with built-in TF-IDF + cosine similarity.
3. Send context + new email to a local LLM running in Ollama.

No external Python packages are required.

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com/) installed locally

## Local install

```bash
git clone <your-repo-url>
cd agents
python -m venv .venv
source .venv/bin/activate
```

Pull and run a local model in Ollama:

```bash
ollama pull llama3.1:8b
ollama serve
```

## Prepare training data

Create `data/email_pairs.csv` with:

- `incoming`: email you received
- `reply`: your response

Example:

```csv
incoming,reply
"Can we move tomorrow's meeting to 3 PM?","Yes, 3 PM works for me. Thanks for the heads-up."
"Please share the latest invoice.","Sure — attached is the latest invoice. Let me know if you need anything else."
```

## Usage

Build the retrieval index:

```bash
python email_reply_bot.py build-index --dataset data/email_pairs.csv
```

Draft one reply:

```bash
python email_reply_bot.py draft \
  --email "Hi, can we move the demo to Friday morning?" \
  --model llama3.1:8b
```

Interactive mode:

```bash
python email_reply_bot.py chat --model llama3.1:8b
```

Type `exit` to quit.

## Notes

- The bot calls only `http://localhost:11434`.
- Better historical examples => better reply quality.
- Tune retrieved examples with `--top-k`.
