import logging
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from .assistant import Assistant
from .config import BACKEND_DIR, settings
from .index import open_index
from .llm import GroqLLM
from .retriever import Hit, Retriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("finbase.api")

FRONTEND_BUILD = BACKEND_DIR.parent / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.assistant = Assistant(Retriever(open_index()), GroqLLM())
    if not settings.groq_api_key:
        log.warning("GROQ_API_KEY is not set: replies will show policy passages only")
    yield


app = FastAPI(
    title="FinBase Support Assistant",
    description="Answers customer questions from the six FinBase policy documents.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.allowed_origins.split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=2, max_length=500)
    ]
    history: list[Turn] = Field(
        default=[], max_length=50, description="Earlier turns, oldest first. Used for follow-ups."
    )


class Source(BaseModel):
    document: str
    file: str
    section: str
    page: int
    faq: str
    clause: str
    note: str
    excerpt: str
    similarity: float

    @classmethod
    def from_hit(cls, hit: Hit) -> "Source":
        c = hit.chunk
        return cls(
            document=c.document,
            file=c.source,
            section=c.section,
            page=c.page,
            faq=c.faq,
            clause=c.clause,
            note=c.note,
            excerpt=c.text,
            similarity=round(hit.similarity, 3),
        )


class ChatResponse(BaseModel):
    status: Literal["answered", "not_found", "passages_only"]
    answer: str
    sources: list[Source]
    search_query: str = Field(description="The question as searched, after follow-up rewriting.")


@app.post("/api/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request) -> ChatResponse:
    history = [(turn.role, turn.content) for turn in body.history]
    try:
        result = request.app.state.assistant.ask(body.question, history)
    except Exception:
        log.exception("chat failed")
        raise HTTPException(500, "Something went wrong while searching the policy documents.")
    return ChatResponse(
        status=result.status,
        answer=result.answer,
        sources=[Source.from_hit(h) for h in result.sources],
        search_query=result.search_query,
    )


@app.get("/api/health")
def health(request: Request) -> dict:
    return {
        "status": "ok",
        "chunks": len(request.app.state.assistant.retriever.chunks),
        "llm_configured": bool(settings.groq_api_key),
    }


# Citations link to /documents/sample_5.pdf#page=3.
app.mount("/documents", StaticFiles(directory=settings.data_dir), name="documents")
if FRONTEND_BUILD.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_BUILD, html=True), name="frontend")
