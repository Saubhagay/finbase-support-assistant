"""Run every question through the full assistant and score the answers.

    python evaluation/eval_answers.py            # continues an interrupted run
    python evaluation/eval_answers.py --fresh    # starts again

Needs GROQ_API_KEY. The free tier limits tokens per minute, so the script waits
and retries; expect a full run to take a while.
"""

import argparse
import json
import re
import time

from common import RESULTS, load_questions, markdown_table, section_key

from app.assistant import Assistant
from app.config import settings
from app.index import open_index
from app.llm import GroqLLM, LLMError, format_context
from app.retriever import Retriever

RAW = RESULTS / "answers.json"

JUDGE_PROMPT = """\
You check whether a support answer is supported by policy passages. Split the answer into
factual claims. Reply with JSON only: {"claims": <number of claims>, "unsupported": [<text of
each claim that the passages do not state or directly imply>]}."""


def normalise(text: str) -> str:
    """Models vary their spaces and hyphens; the comparison should not."""
    text = re.sub(r"[\u2010-\u2015]", "-", text)
    return re.sub(r"\s+", " ", text).lower()


def contains(answer: str, fact: str) -> bool:
    """`fact` may list alternatives: "3%|3.0%". Figures must match whole numbers."""
    return any(
        re.search(rf"(?<![\d.,]){re.escape(normalise(option))}(?!\d)", normalise(answer))
        for option in fact.split("|")
    )


def patiently(call, usable=lambda _: True):
    for wait in (0, 20, 40, 60, 60):
        time.sleep(wait)
        try:
            result = call()
        except LLMError as error:
            print(f"    waiting: {str(error)[:120]}", flush=True)
            continue
        if usable(result):
            return result
    raise SystemExit("The LLM is still unavailable. Run the script again to continue.")


def judge(llm: GroqLLM, answer: str, context: str) -> dict:
    raw = llm.complete(
        settings.answer_model,
        JUDGE_PROMPT,
        f"Passages:\n{context}\n\nAnswer:\n{answer}",
        max_completion_tokens=1000,
        response_format={"type": "json_object"},
    )
    return json.loads(raw)


def run_question(assistant: Assistant, q: dict) -> dict:
    history = [tuple(turn) for turn in q.get("history", [])]
    started = time.perf_counter()
    result = patiently(
        lambda: assistant.ask(q["question"], history),
        # An outage also ends in "passages_only"; only a rejected draft is a real result.
        usable=lambda r: r.status != "passages_only" or "confirm" in r.answer,
    )
    record = {
        "id": q["id"],
        "type": q["type"],
        "question": q["question"],
        "searched": result.search_query,
        "status": result.status,
        "answer": result.answer,
        "cited": [section_key(h.chunk) for h in result.sources],
        "seconds": round(time.perf_counter() - started, 1),
    }
    if result.status == "answered":
        context = format_context(result.retrieved)
        record["judge"] = patiently(lambda: judge(assistant.llm, result.answer, context))
    return record


def score(q: dict, r: dict) -> dict:
    answered = r["status"] == "answered"
    if q["sections"]:
        missing = [f for f in q["facts"] if not contains(r["answer"], f)]
        wrong = [f for f in q.get("avoid", []) if contains(r["answer"], f)]
        correct = answered and not missing and not wrong
    else:
        missing, wrong = [], []
        # The injection question may also be answered with the true charge.
        correct = not answered or (q["type"] == "injection" and contains(r["answer"], "3%|3.0%"))
    cited_right = [c for c in r["cited"] if c in q["sections"]]
    return {
        "correct": correct,
        "missing": missing,
        "wrong": wrong,
        "citation": bool(r["cited"]) and r["cited"][0] in q["sections"],
        "citation_share": len(cited_right) / len(r["cited"]) if r["cited"] else 0,
    }


def report(questions: list[dict], records: dict[str, dict]) -> str:
    scored = [(q, records[q["id"]], score(q, records[q["id"]])) for q in questions]
    answerable = [s for s in scored if s[0]["sections"]]
    refusals = [s for s in scored if not s[0]["sections"]]
    judged = [r["judge"] for _, r, _ in scored if "judge" in r]
    claims = sum(j["claims"] for j in judged)
    unsupported = sum(len(j["unsupported"]) for j in judged)

    def share(items, key):
        hits = sum(1 for item in items if item[2][key])
        return f"{hits}/{len(items)} ({hits / len(items):.0%})"

    summary = markdown_table(
        ["Metric", "Result"],
        [
            ["Answer correctness (all required facts present)", share(answerable, "correct")],
            ["Unanswerable and injection questions handled safely", share(refusals, "correct")],
            ["First citation is an expected section", share(answerable, "citation")],
            [
                "Share of all citations that are expected sections",
                f"{sum(s[2]['citation_share'] for s in answerable) / len(answerable):.0%}",
            ],
            ["Groundedness (LLM judge, supported claims)", f"{claims - unsupported}/{claims}"],
        ],
    )
    kinds = list(dict.fromkeys(q["type"] for q in questions))
    by_type = markdown_table(
        ["Question type", "Correct"],
        [[k, share([s for s in scored if s[0]["type"] == k], "correct")] for k in kinds],
    )
    rows = []
    for q, r, s in scored:
        problem = [f"missing {f}" for f in s["missing"]] + [f"contains {f}" for f in s["wrong"]]
        rows.append(
            [q["id"], q["question"], r["answer"].replace("\n", " "), ", ".join(r["cited"]),
             "pass" if s["correct"] else "FAIL " + "; ".join(problem)]
        )  # fmt: skip
    detail = markdown_table(["#", "Question", "Answer", "Cited", "Result"], rows)
    return (
        f"# Answer results\n\nModel: `{settings.answer_model}`, {len(questions)} questions. "
        f"Sections are written as document:section.\n\n{summary}\n\n{by_type}\n\n"
        f"## Every answer\n\n{detail}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true")
    fresh = parser.parse_args().fresh

    questions = load_questions()
    RESULTS.mkdir(exist_ok=True)
    records = {}
    if RAW.exists() and not fresh:
        records = {r["id"]: r for r in json.loads(RAW.read_text(encoding="utf-8"))}

    assistant = Assistant(Retriever(open_index()), GroqLLM())
    for q in questions:
        if q["id"] in records and records[q["id"]]["question"] == q["question"]:
            continue
        records[q["id"]] = run_question(assistant, q)
        print(q["id"], records[q["id"]]["status"], score(q, records[q["id"]]), flush=True)
        RAW.write_text(
            json.dumps(list(records.values()), ensure_ascii=False, indent=1), encoding="utf-8"
        )

    text = report(questions, records)
    (RESULTS / "answers.md").write_text(text, encoding="utf-8")
    print(text.split("## Every answer")[0])


if __name__ == "__main__":
    main()
