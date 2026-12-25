"""End to end over the real index, with the model call replaced."""

import pytest
from fastapi.testclient import TestClient

from app import main
from app.llm import Draft, GroqLLM


class EchoLLM(GroqLLM):
    def answer(self, question, hits, correction=""):
        return Draft(True, "See the policy.", [1])


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as client:
        client.app.state.assistant.llm = EchoLLM(api_key="")
        yield client


@pytest.mark.parametrize(
    ("question", "file"),
    [
        ("What is the minimum FD deposit?", "sample_1.pdf"),
        ("How long does UPI auto-reversal take?", "sample_2.pdf"),
        ("What is the Neo credit card cashback?", "sample_3.pdf"),
        ("Is the FinBase savings account zero balance?", "sample_4.pdf"),
        ("What is the loan foreclosure charge?", "sample_5.pdf"),
        ("Which documents are accepted for KYC?", "sample_6.pdf"),
    ],
)
def test_each_topic_cites_its_own_document(client, question, file):
    body = client.post("/api/chat", json={"question": question}).json()
    assert body["status"] == "answered"
    assert body["sources"][0]["file"] == file


def test_off_topic_question_is_refused(client):
    body = client.post("/api/chat", json={"question": "Who won the cricket world cup?"}).json()
    assert body["status"] == "not_found" and body["sources"] == []


@pytest.mark.parametrize("question", ["", "   ", "x" * 501])
def test_invalid_question_is_rejected(client, question):
    assert client.post("/api/chat", json={"question": question}).status_code == 422


def test_cited_pdf_can_be_opened(client):
    response = client.get("/documents/sample_5.pdf")
    assert response.headers["content-type"] == "application/pdf"


def test_health(client):
    assert client.get("/api/health").json()["chunks"] > 100
