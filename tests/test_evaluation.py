from documind.evaluation import EvalQuestion, EvalReport, QuestionResult, load_questions


def report(ranks: list[int | None]) -> EvalReport:
    q = EvalQuestion(id="x", question="?", source="a.pdf", page=1)
    return EvalReport(
        k=5, results=[QuestionResult(question=q, rank=r, retrieved=[]) for r in ranks], seconds=0
    )


def test_metrics():
    r = report([1, 2, 4, None])
    assert r.hit_at(1) == 0.25
    assert r.hit_at(3) == 0.5
    assert r.hit_at(5) == 0.75
    assert r.mrr == (1 + 0.5 + 0.25 + 0) / 4


def test_question_set_is_valid():
    qs = load_questions()
    assert len(qs) >= 20
    assert len({q.id for q in qs}) == len(qs)  # id'ler benzersiz
    assert {q.page for q in qs} == {1, 2, 3, 4, 5}  # her sayfa için soru var


def test_save_and_load_runs(tmp_path, monkeypatch):
    import documind.evaluation as ev

    monkeypatch.setattr(ev, "RUNS_DIR", tmp_path)
    path = ev.save_run(report([1, None]), "Baseline Deney!")
    assert path.name.endswith("_baseline-deney-.json")

    runs = ev.load_runs(tmp_path)
    assert runs[0].label == "Baseline Deney!"
    assert runs[0].summary["hit@1"] == 0.5
    assert runs[0].ranks == {"x": None} or len(runs[0].ranks) == 1
    assert "embed_model" in runs[0].settings


def test_broken_jsonl_gives_line_number(tmp_path):
    import pytest

    f = tmp_path / "q.jsonl"
    f.write_text('{"id": "a", "question": "?", "source": "x", "page": 1}\n{\n')
    with pytest.raises(ValueError, match="satır 2"):
        load_questions(f)
