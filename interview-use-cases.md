# GraphSearch — interview use cases

A short sheet for explaining this project: what it is, how a chatbot uses it, and copy-paste samples.

---

## One sentence

FastAPI hosts a Strawberry GraphQL API. Resolvers call a single `RagService` (chunk → embed → SQLite → search → LLM) so a chatbot can ask questions against your documents without standing up a vector-DB cluster.

---

## Architecture

```
Chat UI / curl / TypeScript client
        │  POST /graphql
        ▼
   FastAPI     /  /health  /graphql
        │  GraphQLRouter + context
        ▼
   schema.py   Query + Mutation
        │  info.context["rag_service"]
        ▼
   RagService  ingest | search | answer
        ├── Chunker
        ├── Embedder     hash | local | OpenAI
        ├── SQLite + numpy cosine search
        └── LLM          extractive | OpenAI | Anthropic
```

| Point | Detail |
|--------|--------|
| Lifetime | One `RagService` per process, injected via GraphQL context |
| Document vectors | Computed at **ingest**, stored in SQLite |
| Question vectors | Computed on **every** `search` / `answer` |
| Blocking I/O | `asyncio.to_thread` so SQLite / provider APIs do not stall FastAPI |
| Fit | Prototypes, internal FAQ bots — not multi-tenant scale |

---

## Use case 1 — Internal FAQ chatbot

**Story:** A support bot answers “How do I get a refund?” from policy docs.

**Run**

```bash
pip install "graphsearch-rag[openai]"
export GRAPHSEARCH_EMBEDDINGS=openai    # or local
export GRAPHSEARCH_LLM=openai
export OPENAI_API_KEY=sk-...

graphsearch-ingest ./company_docs
graphsearch                             # http://localhost:8000
```

**Query the bot sends**

```graphql
query {
  answer(question: "How do I get a refund?", topK: 4) {
    text
    sources { documentTitle text score }
  }
}
```

Citations `[1]`, `[2]` in `text` match `sources` in order. GraphSearch does **not** store chat history — send a standalone question, or rewrite the thread in your bot first.

---

## Use case 2 — JavaScript BFF (REST in front of GraphQL)

Frontend only knows `POST /chat`. Your server talks to GraphSearch.

```js
const GRAPHQL = "http://localhost:8000/graphql";

async function askKnowledgeBase(question) {
  const res = await fetch(GRAPHQL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query: `
        query Answer($q: String!, $topK: Int) {
          answer(question: $q, topK: $topK) {
            text
            sources { documentTitle text score }
          }
        }
      `,
      variables: { q: question, topK: 4 },
    }),
  });
  const json = await res.json();
  if (json.errors) throw new Error(json.errors[0].message);
  return json.data.answer;
}

app.post("/chat", async (req, res) => {
  const answer = await askKnowledgeBase(req.body.message);
  res.json({ reply: answer.text, sources: answer.sources });
});
```

GraphSearch stays the RAG API. `/chat` is the product API.

---

## Use case 3 — Python REST wrapper

```python
import httpx
from fastapi import FastAPI
from pydantic import BaseModel

GRAPHQL = "http://localhost:8000/graphql"
ANSWER = """
query Answer($q: String!, $topK: Int) {
  answer(question: $q, topK: $topK) {
    text
    sources { documentTitle text score }
  }
}
"""

app = FastAPI()

class ChatIn(BaseModel):
    message: str

@app.post("/chat")
def chat(body: ChatIn):
    r = httpx.post(
        GRAPHQL,
        json={"query": ANSWER, "variables": {"q": body.message, "topK": 4}},
        timeout=60.0,
    )
    r.raise_for_status()
    payload = r.json()
    if payload.get("errors"):
        raise RuntimeError(payload["errors"])
    a = payload["data"]["answer"]
    return {"reply": a["text"], "sources": a["sources"]}
```

```bash
curl -X POST http://localhost:8001/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"When is support available?"}'
```

---

## Use case 4 — Library in-process (no GraphQL hop)

Same pipeline as the resolvers; GraphQL is only one way to host it.

```python
from fastapi import FastAPI
from pydantic import BaseModel
from graphsearch.config import get_settings
from graphsearch.rag import RagService

rag = RagService(get_settings())
app = FastAPI()

class ChatIn(BaseModel):
    message: str

class IngestIn(BaseModel):
    content: str
    title: str | None = None

@app.post("/chat")
def chat(body: ChatIn):
    result = rag.answer(body.message)
    return {
        "reply": result.text,
        "sources": [
            {"title": h.document_title, "text": h.text, "score": h.score}
            for h in result.sources
        ],
    }

@app.post("/ingest")
def ingest(body: IngestIn):
    rec = rag.ingest(body.content, title=body.title)
    return {"id": rec.id, "chunkCount": rec.chunk_count}
```

---

## Use case 5 — Ingest, then search (no LLM)

Useful for debugging retrieval and for cheaper “show passages” UIs.

```graphql
mutation {
  uploadDocument(
    content: "Support hours are 9am-5pm PST, Monday through Friday."
    title: "support-hours"
  ) { id chunkCount }
}

query {
  search(query: "When is support available?", topK: 3) {
    documentTitle
    text
    score
  }
}
```

| Field | Meaning |
|--------|---------|
| `search` | Embed query + cosine similarity |
| `answer` | `search` + LLM |
| Extractive LLM | Returns passages |
| OpenAI / Anthropic | Writes a sentence with `[1]` citations |

---

## Use case 6 — TypeScript client

```ts
import { createGraphSearchClient } from "@graphsearch/client";

const client = createGraphSearchClient("http://localhost:8000/graphql");

const { answer } = await client.Answer({
  question: "How do I get my money back?",
});

console.log(answer.text);
answer.sources.forEach((s, i) => {
  console.log(`[${i + 1}] ${s.documentTitle} (${s.score})`);
});
```

Generated from the schema; CI fails if it drifts. `uploadFile` is not in the SDK (multipart).

---

## Use case 7 — Live demo (curl)

```bash
curl http://localhost:8000/health

curl http://localhost:8000/graphql \
  -H "Content-Type: application/json" \
  -d "{\"query\":\"query { answer(question: \\\"How do I get a refund?\\\") { text } }\"}"
```

| URL | What |
|-----|------|
| `http://localhost:8000/` | Playground |
| `http://localhost:8000/graphql` | GraphiQL |

---

## Multi-turn chat

GraphSearch does not store conversations. In the chatbot:

1. Send only the latest user message (enough for many FAQs).
2. Rewrite history + “what about shipping?” into “What is the shipping policy?” then call `answer`.
3. Prefix a **short** history into `question` (long threads hurt retrieval).

---

## Why FastAPI + router + context

| Piece | Role |
|--------|------|
| FastAPI | HTTP: playground, health, host GraphQL |
| GraphQL | One typed endpoint, GraphiQL, codegen |
| `GraphQLRouter` | JSON operations + multipart `uploadFile` |
| `context_getter` | Same `RagService` on every resolver |
| Not `RagService()` per field | Would reload embedder / DB every question |
| Not a global singleton | Tests pass a fake service into `create_app` |

---

## Limits (say these unprompted)

- SQLite + full embedding matrix in RAM — tens of thousands of chunks, not millions.
- No auth, tenants, or chat memory.
- Image-only PDFs need OCR first.
- Changing the embedder requires **re-ingest**.
- To scale: swap `VectorStore` (Qdrant / pgvector), Postgres for documents, stateless API replicas.

---

## 60-second demo script

1. `graphsearch-ingest data/example_docs` then `graphsearch`.
2. Playground: ask “How do I get my money back?”
3. Show GraphiQL: `answer { text sources { score } }`.
4. Whiteboard: ingest embeds documents; each question only embeds the query.
5. Close: a production chatbot would expose REST `/chat` and keep GraphSearch as the knowledge service.
