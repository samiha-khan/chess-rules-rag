# chess-rules-rag

Ask a plain-English question about the official rules of chess, get an
answer grounded in the actual FIDE Laws of Chess, with the exact
article it came from shown alongside it. It only answers from what's
actually retrieved from the real rules text, and says "I don't know"
rather than guessing when the rules don't cover something.

**Why chess rules, specifically**: official rulebooks are exactly the
kind of long, precise, easy-to-misremember document this pattern is
built for, and unlike a lot of possible domains, getting a chess rules
question wrong costs nothing worse than a rules dispute. That combination,
real stakes for accuracy, zero stakes for harm, is why this was chosen
over higher-consequence domains (like immigration or legal guidance)
that would need a lot more than a portfolio project's worth of care.

**Why this beats just asking ChatGPT**: chess rules have real edge
cases (en passant timing, when castling rights are actually lost vs.
temporarily blocked, threefold vs. fivefold repetition, the 50-move vs.
75-move rule) that are easy for a general model to blend together or
misstate confidently. This only answers from the actual rules text, and
cites the specific article, so you can check it in five seconds instead
of trusting a black box.

## How it works, in order

1. **Ingest**: pull the real FIDE Laws of Chess and split them into
   searchable chunks, two different ways, so the two methods can be
   compared instead of just picking one and hoping.
2. **Store**: save those chunks in Postgres with pgvector, alongside a
   vector representation of their meaning (an embedding).
3. **Retrieve**: given a question, find the chunks whose meaning is
   closest to it.
4. **Generate**: hand those chunks (and only those chunks) to an LLM,
   ask it to answer strictly from them, with citations, or say it
   doesn't know.
5. **(Next) Show the trace**: display what got retrieved and why,
   alongside the answer, so it's not a black box.

## Status

10/10 tests passing. Steps 1-4 above are built and tested against the
real FIDE Laws of Chess (2023), 20 real article/appendix/glossary
sections. Step 5 (the actual interface) isn't built yet, right now
this is a backend and an API, not something you could open in a
browser.

- `app/ingest.py` - cleans and chunks the real rules text two ways:
  fixed-size and structural/header-based (one chunk per Article),
  verified against the real FIDE document.
- `app/db.py` - pgvector schema, tested against a real Postgres 16 +
  pgvector 0.6.0 instance.
- `app/retrieve.py` - cosine similarity retrieval, tested end-to-end.
  Fixed a real N+1 query bug (6 queries -> 1 for top_k=5) found during
  review.
- `app/generate.py` - grounds answers strictly in retrieved chunks,
  refuses when they don't cover the question rather than guessing, 5
  passing tests covering citation parsing and refusal behavior.
- `app/main.py` - the `/ask` API wiring retrieval + generation together
  and returning the full trace (not just the final answer). 5 passing
  tests confirm the endpoint's request/response shape and routing are
  correct.

Sanity-check retrieval against the real rules text (using a TF-IDF
stand-in, see below) already surfaces the right article for real
questions, e.g. "can I capture a pawn that just moved two squares"
correctly retrieves Article 3 (en passant is defined there), and "how
many times does a position need to repeat for a draw" correctly
retrieves both the Glossary and Article 9.

## What's stubbed, and why

This was built in a sandbox that couldn't reach huggingface.co (needed
to download the real embedding model) or make live LLM API calls. So:

- Storage/retrieval was verified end-to-end using TF-IDF vectors as a
  stand-in for real embeddings (`scripts/verify_pipeline_sandbox_only.py`)
- The API's tests substitute a fixed vector instead of a real embedding
- Answer generation falls back to a template (no LLM call) when no API
  key is present, that's the path actually exercised here

None of this is guesswork about whether the real thing works, it's an
honest boundary: the plumbing is proven, the real model's actual output
quality isn't, yet.

## What to do first, on a machine with normal internet access

```bash
cd backend
pip install -r requirements.txt
python3 -c "from app.embed import get_model; get_model()"  # downloads the real model, ~130MB
export ANTHROPIC_API_KEY=...  # for real answer generation instead of the template fallback
python3 scripts/fetch_fide_laws.py  # downloads the rules text, see "About the rules text" below
python3 scripts/build_index.py
```

## About the rules text

The FIDE Laws of Chess text itself isn't bundled in this repo, FIDE holds
copyright on it, and redistributing the full text isn't something this
project has clear rights to do. `data/chess-rules/*.md` and
`data/chess-rules/*.txt` are gitignored.

Run `scripts/fetch_fide_laws.py` to download your own local copy from
FIDE's official site (https://rcc.fide.com/wp-content/uploads/2022/12/20230101Laws-of-Chess.pdf)
and convert it to the markdown this project ingests. That script has to
run once before ingestion, retrieval, or the API will have anything to
work with.

## Still to build

1. **Real embedding + indexing script** (swap TF-IDF stub for `app/embed.py`)
2. **Retrieval evaluation harness** - hand-written chess-rules questions
   with known-correct article citations, precision/recall/MRR comparing
   fixed vs. structural chunking with real semantic embeddings
3. **Formal refusal test suite** - deliberately unanswerable questions
   (rules for a variant not covered, hypothetical scenarios the Laws
   don't address) run against the real model, verify it actually says
   "I don't know"
4. **Faithfulness check** - verify each cited claim is actually
   supported by the article it cites, not just that a citation exists
5. **Retrieval trace UI** - the actual interface
6. **Deployment**

## Local setup

```bash
sudo apt install postgresql postgresql-contrib postgresql-16-pgvector
sudo service postgresql start
sudo -u postgres psql -c "CREATE USER devdocs WITH PASSWORD 'devdocs' SUPERUSER;"
sudo -u postgres createdb -O devdocs devdocs_ai
PGPASSWORD=devdocs psql -h localhost -U devdocs -d devdocs_ai -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

## Running the API locally

```bash
cd backend
uvicorn app.main:app --reload
curl -X POST localhost:8000/ask -H "Content-Type: application/json" -d '{"question": "can en passant be played more than one move after the pawn advanced?"}'
```
