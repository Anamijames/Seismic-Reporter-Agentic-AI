"""Evaluation metric tests: deterministic, no model or API calls."""
from src import evaluate


def test_faithfulness_detects_unsupported_sentence():
    context = "Magnitude: 7.4\nDepth: 10.0 km\nTsunami flag: yes"
    answer = "The magnitude was 7.4. The depth was 10.0 km. It triggered tsunamis across the Pacific."

    score = evaluate.faithfulness(answer, context)
    assert 0.0 < score < 1.0


def test_faithfulness_is_zero_for_unrelated_answer():
    assert evaluate.faithfulness("Sourdough needs a warm kitchen and patience.", "Magnitude: 4.2") == 0.0


def test_context_recall_counts_ids_and_evidence():
    retrieved = ["us1", "nc2"]
    relevant = ["us1"]
    evidence = ["Magnitude: 7.4", "not present"]

    score = evaluate.context_recall(retrieved, relevant, evidence, "us1 Magnitude: 7.4")
    assert score == 0.75


def test_answer_relevance_falls_back_to_overlap(monkeypatch):
    monkeypatch.setattr(evaluate, "answer_relevance", evaluate.answer_relevance)
    import src.retrieval as retrieval

    monkeypatch.setattr(retrieval, "embed_texts", lambda texts: (_ for _ in ()).throw(RuntimeError("offline")))

    assert evaluate.answer_relevance("largest earthquake in Alaska", "The largest earthquake was in Alaska") > 0.5
    assert evaluate.answer_relevance("largest earthquake in Alaska", "") == 0.0


def test_extractive_eval_does_not_call_the_llm(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from src import rag, retrieval

    pair = {
        "id": "qa-001",
        "type": "depth_lookup",
        "question": "How deep was the Alaska earthquake?",
        "ground_truth": "10 km",
        "evidence": ["10 km"],
        "relevant_ids": ["us1"],
    }
    llm_flags = []
    monkeypatch.setattr(evaluate, "load_qa_pairs", lambda: [pair])
    monkeypatch.setattr(retrieval, "load_index", lambda: SimpleNamespace(docs=[]))
    monkeypatch.setattr(
        rag,
        "query_rag",
        lambda *args, use_llm=True, **kwargs: (
            llm_flags.append(use_llm)
            or {"answer": "", "sources": [], "diagnostics": {"latency_ms": 1}}
        ),
    )
    monkeypatch.setattr(evaluate, "_extractive_answer", lambda *args: "The depth was 10 km.")
    monkeypatch.setattr(evaluate, "answer_relevance", lambda *args: 1.0)

    report = evaluate.run_eval(generator="extractive", report_path=str(tmp_path / "report.json"))

    assert llm_flags == [False]
    assert report["results"][0]["answer"] == "The depth was 10 km."
