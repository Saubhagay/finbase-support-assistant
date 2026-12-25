from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    groq_api_key: str = ""
    answer_model: str = "openai/gpt-oss-120b"
    # Follow-up rewriting is easy, so it uses a smaller model with its own quota.
    rewrite_model: str = "openai/gpt-oss-20b"
    llm_timeout_s: float = 30.0

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    data_dir: Path = BACKEND_DIR / "data"
    index_dir: Path = BACKEND_DIR / "index"

    chunk_size: int = 700
    top_k: int = 5
    # Cosine similarity below which we refuse without calling the LLM.
    # The weakest answerable question in the evaluation set scores 0.63.
    min_similarity: float = 0.60

    allowed_origins: str = "http://localhost:5173"


settings = Settings()
