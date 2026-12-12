# Spam Check

A Streamlit app that screens messages with a Multinomial Naive Bayes classifier
(`CountVectorizer` + `MultinomialNB`) and shows *why* each message got its score.

## What it does

- **Check a message.** Spam probability, a verdict (spam, borderline, not spam), the message with every
  word shaded by the evidence it added, a ranked chart of the words that moved the score, and common spam
  patterns (links, phone numbers, money, urgency).
- **Check a file.** Upload a CSV, TSV or TXT, or paste messages. Get a summary, a probability histogram, a
  filterable table and a CSV download. If the file has a label column (for example `spam.csv`'s `v1`),
  it also reports accuracy, precision, recall, F1 and a confusion matrix at your chosen threshold.
- **About the model.** Vocabulary size, training balance, strongest spam / not-spam words, known limits.
- **Adjustable threshold** in the sidebar. The explanation is the model's real arithmetic: the word
  evidence plus the prior adds up exactly to the reported log-odds (this is covered by a test).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

With Docker:

```bash
docker build -t spam-check .
docker run -p 8501:8501 spam-check
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `SPAM_MODEL_DIR` | `./models` | Folder holding the model files |
| `SPAM_VECTORIZER_PATH` / `SPAM_MODEL_PATH` | inside `SPAM_MODEL_DIR` | Override one file |
| `SPAM_CHECKSUM_FILE` | `models/SHA256SUMS` | SHA-256 list checked before loading |
| `SPAM_MAX_CHARS` | `2000` | Longest single message |
| `SPAM_MAX_BATCH_ROWS` | `50000` | Most rows per file |
| `SPAM_MAX_UPLOAD_MB` | `10` | Largest upload (also set `server.maxUploadSize`) |
| `SPAM_DEFAULT_THRESHOLD` | `0.5` | Starting threshold, 0.05 to 0.95 |
| `SPAM_HISTORY_SIZE` | `50` | Recent checks kept per session |
| `SPAM_LOG_LEVEL` | `INFO` | Python log level |

## Production notes

- **Pinned scikit-learn.** The `.pkl` files were saved with scikit-learn 1.7.2, so `requirements.txt`
  pins it. Loading them with another version can give wrong results.
- **Model integrity.** Unpickling runs code, so the app refuses to load a model whose SHA-256 doesn't match
  `models/SHA256SUMS`. After retraining, regenerate it: `cd models && sha256sum *.pkl > SHA256SUMS`.
- **Privacy.** Messages are processed in memory. Logs record message length and score, never the text.
  Recent checks live only in the browser session.
- **Safe output.** All user text is HTML-escaped before display, and CSV downloads neutralise cells that
  start with `=`, `+`, `-` or `@` so spreadsheets can't run them as formulas.
- **Container.** Runs as a non-root user and has a health check on `/_stcore/health`.
- **Not included.** Authentication and rate limiting. Put the app behind your reverse proxy or SSO
  (nginx, Traefik, Cloudflare Access) before exposing it publicly.
- **Fonts.** The page loads Google Fonts. Offline, it falls back to system fonts with no loss of function.
