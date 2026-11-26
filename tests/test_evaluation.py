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
