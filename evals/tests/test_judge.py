import json

import httpx
import pytest

from llm_evals.judge import (PAIRWISE_SQL, SQL_EQUIVALENCE, SQL_EXPLANATION_QUALITY, OpenAICompatibleBackend,
                             PairwiseJudge, PointwiseJudge, ScriptedBackend, parse_json_verdict)

FIELDS = dict(schema="CREATE TABLE t (a INT);", question="q?", gold_sql="SELECT a FROM t", pred_sql="SELECT t.a FROM t")


def test_parse_json_verdict_tolerates_chatter():
    assert parse_json_verdict('Let me think.\n```json\n{"verdict": "equivalent"}\n```') == {"verdict": "equivalent"}
    assert parse_json_verdict('{"a": 1} then finally {"verdict": "no"}') == {"verdict": "no"}
    assert parse_json_verdict("no json here") is None


def test_pointwise_binary():
    j = PointwiseJudge(ScriptedBackend(['Both select a.\n{"reasoning": "same", "verdict": "equivalent"}']), SQL_EQUIVALENCE)
    r = j.judge(**FIELDS)
    assert r.parsed and r.score == 1.0 and r.label == "equivalent" and r.reasoning == "same"


def test_pointwise_unparseable_is_flagged_not_guessed():
    r = PointwiseJudge(ScriptedBackend(["I think it's fine"]), SQL_EQUIVALENCE).judge(**FIELDS)
    assert not r.parsed and r.score is None


def test_likert_range_is_enforced():
    rub = SQL_EXPLANATION_QUALITY
    ok = PointwiseJudge(ScriptedBackend(['{"score": 4}']), rub).judge(question="q", pred_sql="s", explanation="e")
    bad = PointwiseJudge(ScriptedBackend(['{"score": 9}']), rub).judge(question="q", pred_sql="s", explanation="e")
    assert ok.score == 4.0 and bad.score is None


def test_rubric_requires_all_fields():
    with pytest.raises(KeyError):
        SQL_EQUIVALENCE.render(question="q")


def test_pairwise_consistent_judge():
    # Always prefers the answer containing "good", wherever it appears
    def responder(messages):
        text = messages[-1]["content"]
        a = text.split("Answer A:")[1].split("Answer B:")[0]
        return '{"winner": "A"}' if "good" in a else '{"winner": "B"}'

    r = PairwiseJudge(ScriptedBackend(responder), PAIRWISE_SQL).compare("good sql", "bad sql", schema="s", question="q")
    assert r.winner == "A" and r.position_consistent


def test_pairwise_position_biased_judge_becomes_tie():
    r = PairwiseJudge(ScriptedBackend(['{"winner": "A"}']), PAIRWISE_SQL).compare("x", "y", schema="s", question="q")
    assert r.winner == "tie" and not r.position_consistent


def test_openai_compatible_backend_with_mock_transport(monkeypatch):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"verdict": "equivalent"}'}}]})

    b = OpenAICompatibleBackend("judge-model", base_url="http://test/v1")
    b.client = httpx.Client(transport=httpx.MockTransport(handler))
    out = PointwiseJudge(b, SQL_EQUIVALENCE).judge(**FIELDS)
    assert out.score == 1.0 and seen["body"]["model"] == "judge-model" and seen["body"]["temperature"] == 0.0
