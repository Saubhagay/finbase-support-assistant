# FinBase Support Assistant

A customer support assistant that answers questions from six FinBase policy PDFs. Every answer
shows the section and page it came from. If the documents don't cover a question, it says so.

Built for the ARTH AI/ML engineering assignment.

- **Live app:** _to be added after deployment_
- **API docs:** `/docs` on the same host
- **Video:** _to be added_

## What the documents are really like

Most of the design follows from reading the PDFs before writing any code.

| Problem in the PDFs | What it breaks | What I did |
|---|---|---|
| Each PDF lists 100 FAQs, but only 10 are different | Copies of one FAQ fill the top results and push out the policy text | Merged 600 FAQs into 60 |
| Loan FAQs cite Section 4.2 for foreclosure; the rule is in 6.2 (4.2 is processing fees) | A citation that sends the customer to the wrong rule | Checked each quoted section against its text. Four were wrong and are corrected, with a note shown to the user |
| ₹ is drawn in a symbol font and extracts as the letter `I` | `₹1,000` becomes `I1,000`, or loses its symbol | Mapped the glyph back using the font name |
| 14 to 17 near-identical "Standards" sections in each PDF | They mention every topic, so they match every query | Kept only lines that add something new, and ranked them lower |
| `₹1,00,0` and `₹5,00,0` are misprinted in the source | The true amount is unknown | Kept as printed and flagged, not guessed |
| Stamp duty is ₹150–400 in Section 4.2 but ₹150–350 in Section 21 | Either figure alone is misleading | The prompt asks for both versions |

ARTH's own example answer cites "Section 4.2" for foreclosure. This app cites 6.2, because that is
where the clause is.

## Architecture

```mermaid
flowchart LR
  subgraph Ingestion [Ingestion, only when the PDFs or settings change]
    PDF[6 PDFs] --> Load[pdf_loader<br>headings, text, tables]
    Load --> Chunk[chunker<br>split, merge repeats, fix references]
    Chunk --> Embed[bge-small embeddings]
    Embed --> DB[(ChromaDB)]
  end
  subgraph Query [Each question]
    UI[React chat] --> API[FastAPI]
    API --> Rewrite[Rewrite follow-up]
    Rewrite --> Search[Vector + BM25<br>rank fusion]
    Search --> Gate{Similar enough?}
    Gate -- no --> Refuse[Not found]
    Gate -- yes --> LLM[Groq LLM<br>answers from passages]
    LLM --> Check{Figures and citations valid?}
    Check -- yes --> Answer[Answer + sources]
    Check -- no --> Retry[Retry once, then<br>show passages only]
  end
  DB --> Search
```

| File in `backend/app` | Job |
|---|---|
| `pdf_loader.py` | PDF to headings, paragraphs and tables, using font sizes |
| `chunker.py` | Section-aware chunks, de-duplication, FAQ reference check |
| `index.py` | Embeddings and ChromaDB, rebuilt when a fingerprint of the inputs changes |
| `retriever.py` | Hybrid search |
| `llm.py` | Prompts and Groq calls. The only provider-specific file |
| `checks.py` | Compares every figure in an answer with the passages |
| `assistant.py` | Runs the steps above in order |
| `main.py` | HTTP API, PDFs and the built frontend |

## Design decisions

**Chunking.** Chunks follow the document's sections and are filled to about 700 characters. A bullet
or table row is never cut in half. Table rows are written as `Fee Category: Foreclosure Charge
(< 24 Months); Standard Charge: 3.0% ...`, so a figure always travels with its label. There is no
overlap, because chunks break between complete statements and each one is embedded with its document
and section name.

**Embeddings.** `BAAI/bge-small-en-v1.5` runs locally through ONNX: no API cost, and no PyTorch to
deploy. `all-MiniLM-L6-v2` scored about the same here, so this choice matters less than the clean-up.

**Hybrid search.** Embeddings handle paraphrases ("pay off my loan early"). BM25 handles exact terms
("U69", "Form 15G", "Luxe"). Reciprocal rank fusion combines them without having to put cosine and
BM25 scores on one scale.

**LLM.** `openai/gpt-oss-120b` on Groq, with a strict JSON schema and temperature 0. A smaller model,
`gpt-oss-20b`, rewrites follow-ups.

**No LangChain.** The pipeline is a handful of steps, and plain functions are easier to test and
debug.

**ChromaDB.** With 129 chunks a NumPy array would also work. Chroma adds persistence and metadata
without running a server.

### Preventing made-up answers

1. **Similarity gate.** If nothing scores 0.60 or more, the app refuses without calling the LLM. The
   weakest real question in the evaluation set scores 0.63; "Who won the cricket world cup" scores 0.44.
2. **Prompt.** The model must set `answerable: false` when the passages don't cover the question. The
   gate can't do this alone: "30 year home loan" scores 0.78 against the personal loan text.
3. **Figure check.** Every number in the answer must be in the passages or the question. If not, the
   draft goes back once with the reason. If it fails again, the user sees the passages instead.
4. **Citations from metadata.** The model returns passage numbers only. File, section and page come
   from the index.
5. **History is not evidence.** Earlier turns are used only to rewrite the follow-up. The answering
   prompt never sees them.

## Evaluation

`backend/evaluation/questions.json` has 45 questions written from the PDFs: direct, table lookup, conditional,
paraphrased, multi-part, conflicting, follow-up, explicitly excluded, unanswerable and one prompt
injection. Each lists the sections that answer it and the facts an answer must contain.

### Retrieval

37 answerable questions, scored by section ([full table](backend/evaluation/results/retrieval.md)):

| Configuration | Recall | Precision | MRR |
|---|---|---|---|
| **Chosen: hybrid, 700 characters, k=5** | **0.96** | **0.60** | **0.96** |
| Vector only | 0.91 | 0.58 | 0.96 |
| Keyword only | 0.92 | 0.55 | 0.92 |
| k=3 | 0.87 | 0.76 | 0.96 |
| k=8 | 0.97 | 0.42 | 0.96 |
| Chunk size 350 | 0.93 | 0.69 | 1.00 |
| Repeated FAQs left in | 0.78 | 0.88 | 0.95 |

- De-duplication made the biggest difference: recall rises from 0.78 to 0.96. Precision looks better
  with the copies left in only because five copies of one correct FAQ count as five correct results.
- k=8 finds slightly more but sends 60% more text to the LLM, which matters on a free token quota.
- 350-character chunks rank the first hit better but find fewer of the needed sections.

### Answers

<!-- ANSWER_RESULTS -->
_Not measured yet._
<!-- /ANSWER_RESULTS -->

## Run it locally

Needs Python 3.12, Node 22 and a free [Groq API key](https://console.groq.com/keys).

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
copy .env.example .env          # macOS/Linux: cp. Then add your key
python -m app.index             # first run downloads a 70 MB model
uvicorn app.main:app --reload
```

```bash
cd frontend
npm install
npm run dev                     # http://localhost:5173
```

Or everything in one container, on http://localhost:8000:

```bash
docker build -t finbase-support .
docker run -p 8000:8000 -e GROQ_API_KEY=your_key finbase-support
```

### Tests and evaluation

Run from `backend/`:

```bash
pytest
python evaluation/eval_retrieval.py    # no API key needed
python evaluation/eval_answers.py      # uses Groq, can be interrupted and resumed
```

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | none | Without it, the app shows matching passages but writes no answers |
| `ANSWER_MODEL` | `openai/gpt-oss-120b` | Writes answers |
| `REWRITE_MODEL` | `openai/gpt-oss-20b` | Rewrites follow-ups |
| `MIN_SIMILARITY` | `0.60` | Below this, refuse without calling the LLM |
| `TOP_K` | `5` | Passages sent to the LLM |
| `ALLOWED_ORIGINS` | `http://localhost:5173` | Only needed if the frontend is on another host |
| `VITE_API_URL` | empty | Frontend build setting, for the same case |

## API

`POST /api/chat`

```json
{
  "question": "And if I close it after 2 years?",
  "history": [
    { "role": "user", "content": "What is the foreclosure charge at 18 months?" },
    { "role": "assistant", "content": "3% of the outstanding principal plus 18% GST." }
  ]
}
```

The response has `answer`, `sources` (document, section, page, excerpt, similarity), `search_query`
(the question after rewriting) and `status`:

| Status | Meaning |
|---|---|
| `answered` | Answer passed the figure and citation checks |
| `not_found` | The documents don't cover it |
| `passages_only` | The LLM was unavailable or its answer failed the checks |

The client sends the history, so the server keeps no sessions and a restart loses nothing.
`GET /api/health` reports the index size and whether a key is set.

## Limitations

- The figure check covers numbers, not wording. An answer could use a correct figure in the wrong
  condition and pass.
- A number the customer types is accepted in the answer, since repeating it is often legitimate.
- The evaluation questions were written from the documents, so real customers will phrase things
  in ways the set doesn't cover.
- The loader relies on these PDFs' font sizes. A different template would need new rules.
- There is no login or rate limit, so a public deployment shares one Groq quota.

## With more time

- Add a cross-encoder reranker and measure whether it helps on a larger question set.
- Collect real questions and add the failures to the evaluation.
- Stream answers. The figure check needs the full text first, so this needs some design.
