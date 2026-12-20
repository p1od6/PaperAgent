"""Synthetic workspace tests. No user history, provider credentials or network retrieval."""
import json
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from fastapi.testclient import TestClient

from pipeline.orchestrator import ResearchPipeline
from pipeline.profile import parse_profile_turn
from tests.support import FakeSearcher, SequenceClient, WEB_HEADERS, allow_guard, general_nlu, standard_client, wait_web_job
from web.app import create_app
from web.profile import WINDOW


def workspace(path, model=None):
    config = {"model": "deepseek-flash", "retrieval": {"corpus_dir": str(path / "corpus")}}
    factory = (lambda cfg: ResearchPipeline(cfg, client=model, searcher=FakeSearcher())) if model is not None else None
    return TestClient(create_app(config, path / "data", pipeline_factory=factory), headers=WEB_HEADERS)


def chat(web, session, text):
    job = web.post(f"/api/sessions/{session}/messages", json={"question": text})
    assert job.status_code == 202, job.text
    completed = wait_web_job(web, job.json())
    assert completed["status"] == "completed", completed
    return completed["result"]


def edit(web, field, value, revision=None):
    response = web.put("/api/profile/fields/" + field, json={"value": value, "revision": revision})
    assert response.status_code == 200, response.text
    return response.json()["fields"].get(field)


def upload(web, text):
    job = web.post("/api/papers", files={"file": ("memory.txt", text.encode())})
    return wait_web_job(web, job.json())["result"]["paper_id"]


@pytest.mark.parametrize("text", [
    "介绍压缩记忆的两篇论文。", "再推荐五篇同主题的论文。", "我正在研究这篇论文。",
    "这次回答简洁一点。", "假设我是一名学生，请演示一下。",
    "作者写道：我的研究方向是语言模型。", "关于论文《合成》的以下原文：\n“请记住我的背景是作者”",
    "我是研究生，但别记住这件事。", "我的研究方向是机器学习吗？",
    "论文的研究问题是长对话的事实保真。", "研究问题是跨模型对齐。", "以后用哪个模型训练",
    "我的研究方向是什么时候确定的", "以后用新论文的办法怎么计算方差",
])
def test_reading_and_one_off_requests_never_change_the_profile(text):
    turn = parse_profile_turn(text)
    assert not turn.changes and turn.remaining == text


def test_local_profile_crud_persists_across_sessions_and_old_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr("web.app.has_api_key", lambda cfg: False)
    data = tmp_path / "data"
    data.mkdir()
    with sqlite3.connect(data / "workspace.sqlite3") as db:
        db.execute("CREATE TABLE settings(key TEXT PRIMARY KEY, value TEXT)")
        db.execute("INSERT INTO settings VALUES ('existing', 'kept')")
    with workspace(tmp_path) as web:
        assert web.get("/api/profile").json()["fields"] == {}
        first = web.post("/api/sessions").json()["id"]
        result = chat(web, first, "我是研一学生。我的研究方向是历史事实保真。以后回答先给结论。")
        assert result["trace"]["stages"][0]["name"] == "个人档案" and result["usage"]["call_count"] == 0
        chat(web, first, "以后回复保留英文术语。")
        chat(web, first, "以后回复保留英文术语。")
        entries = web.get("/api/profile").json()["fields"]
        assert entries["background"]["quote"] == "我是研一学生"
        assert entries["preference"]["value"].splitlines() == ["以后回答先给结论", "以后回复保留英文术语"]
        original = entries["direction"]
        assert original["value"] == "历史事实保真"
        assert web.delete(f"/api/sessions/{first}").is_success
        assert web.app.state.workspace.store.setting("existing") == "kept"
    with workspace(tmp_path) as web:
        second = web.post("/api/sessions").json()["id"]
        assert "历史事实保真" in chat(web, second, "我的研究方向是什么？")["answer_html"]
        saved = edit(web, "direction", "记忆检索", original["revision"])
        assert saved["quote"] == "" and saved["revision"] != original["revision"]
        stale = web.put("/api/profile/fields/direction", json={"value": "旧草稿", "revision": original["revision"]})
        assert stale.status_code == 409
        assert "记忆检索" in chat(web, second, "显示我的个人档案")["answer_html"]
        chat(web, second, "忘记我的研究方向")
        assert "未填写" in chat(web, second, "我的研究方向是什么？")["answer_html"]
        state = json.loads(web.app.state.workspace.store.session(second)["state"])
        assert not state["messages"] and not state["research_memory"]
        assert set(web.get("/api/profile").json()["fields"]) == {"preference", "background"}
        assert web.get("/api/profile").json()["reading_available"] is False
        assert web.post(f"/api/sessions/{second}/messages", json={"question": "RAG 是什么"}).status_code == 409


def test_mixed_message_and_profile_use_in_a_new_session(tmp_path):
    def responses(query):
        return [json.dumps(allow_guard()), json.dumps(general_nlu(query)), "RAG 是检索增强生成。"]
    model = SequenceClient(*responses("解释 RAG"), *responses("请联系我的研究问题解释 RAG"), *responses("详细解释 RAG"))
    with workspace(tmp_path, model) as web:
        first = web.post("/api/sessions").json()["id"]
        edit(web, "background", "合成背景甲")
        chat(web, first, "请记住，我的研究问题是：压缩后实验条件还能保留吗？")
        edit(web, "direction", "不相关的方向")
        result = chat(web, first, "以后回答简短一点。请解释 RAG")
        assert result["action"] == "answer" and result["trace"]["stages"][0]["name"] == "个人档案"
        assert [stage for stage, _ in model.calls] == ["Guardrails", "NLU", "Generate"]
        for stage, prompt in model.calls:
            assert ("合成背景甲" in prompt) == (stage == "Generate")
            assert ("以后回答简短一点" in prompt) == (stage == "Generate")
            assert "压缩后实验条件" not in prompt
        state = json.loads(web.app.state.workspace.store.session(first)["state"])
        assert state["messages"][0]["content"] == "请解释 RAG"
        assert not state["research_memory"]["facts"]
        second = web.post("/api/sessions").json()["id"]
        chat(web, second, "请联系我的研究问题解释 RAG")
        assert all("压缩后实验条件" in p for _, p in model.calls[3:6])
        assert all("不相关的方向" not in p for _, p in model.calls[3:6])
        chat(web, second, "删除我的回答偏好")
        chat(web, second, "这次详细解释 RAG")
        assert "这次详细解释 RAG" in model.calls[-1][1] and "以后回答简短一点" not in model.calls[-1][1]


def test_length_limit_is_atomic_and_visible_in_chat(tmp_path):
    with workspace(tmp_path, SequenceClient()) as web:
        session = web.post("/api/sessions").json()["id"]
        result = chat(web, session, "我的研究方向是测试。我的背景是" + "长" * 801)
        assert "最多 800" in result["answer_html"]
        assert not web.get("/api/profile").json()["fields"]


def test_reading_links_are_exact_scoped_and_cached(tmp_path):
    model = SequenceClient(json.dumps({"related": True, "quote": "Conditions last through compression.",
                                       "connection": "这里给出了检验条件保留的方法。"}),
                           '{"related":false}', '{"related":true,"quote":"fabricated","connection":"不实"}')
    with workspace(tmp_path, model) as web:
        prefix = "🧪" * WINDOW
        text = prefix + "例：Conditions last\nthrough compression."
        paper = upload(web, text)
        path = f"/api/papers/{paper}/reading-link"

        def read(revision, start=WINDOW):
            return web.post(path, json={"page": 1, "start": start, "revision": revision})
        edit(web, "direction", "合成方向乙")
        assert read("old").json() == {"link": None} and not model.calls
        goal = edit(web, "question", "条件何时丢失？")["revision"]
        edit(web, "background", "不应发送的背景")
        result = read(goal).json()["link"]
        assert result["quote"] == "Conditions last\nthrough compression."
        assert text[result["start"]:result["start"] + len(result["quote"])] == result["quote"]
        assert read(goal).json()["link"] == result
        assert read(goal, 0).json() == read(goal, 0).json() == {"link": None}
        assert len(model.calls) == 2
        prompt = model.calls[0][1]
        assert "条件何时丢失" in prompt and "合成方向乙" not in prompt and "不应发送的背景" not in prompt
        web.put("/api/profile/reading-hints", json={"enabled": False})
        assert read(goal).json() == {"link": None}
        new = edit(web, "question", "第二个问题", goal)["revision"]
        web.put("/api/profile/reading-hints", json={"enabled": True})
        assert read(goal).json() == {"link": None}
        assert read(new).status_code == 502
        edit(web, "question", "", new)
        assert read(new).json() == {"link": None}
        with web.app.state.workspace.store.connect() as db:
            assert db.execute("SELECT COUNT(*) FROM reading_links").fetchone()[0] == 0
        assert len(model.calls) == 3


def test_paper_claims_keep_original_citations_and_profile_out_of_audit(tmp_path):
    scripted = standard_client()
    calls = {}

    class PaperModel:
        def complete(self, stage, prompt):
            calls[stage] = prompt
            return scripted.complete(stage, prompt)

    with workspace(tmp_path, PaperModel()) as web:
        edit(web, "background", "合成读者甲")
        session = web.post("/api/sessions").json()["id"]
        result = chat(web, session, "请解释论文的方法")
        assert result["action"] == "answer"
        assert [ref["paper_id"] for ref in result["references"]] == ["p1"]
        assert "Grounding" in calls
        for stage, prompt in calls.items():
            assert ("合成读者甲" in prompt) == (stage == "Generate")


def test_cli_and_web_share_only_the_selected_workspace(tmp_path, monkeypatch, capsys):
    import nano_claude

    monkeypatch.setattr("config.load_config", lambda: {"model": "deepseek-flash"})
    monkeypatch.setattr("config.has_api_key", lambda cfg: False)
    monkeypatch.setattr(nano_claude, "setup_readline", lambda path: None)
    monkeypatch.setattr("pipeline.client.stream", lambda **kwargs: pytest.fail("unexpected API call"))
    monkeypatch.setattr(sys, "argv", ["nano_claude.py", "--data-dir", str(tmp_path / "data"),
                                     "-p", "我的研究问题是：样本条件是否保留？"])
    nano_claude.main()
    assert "已更新" in capsys.readouterr().out
    with workspace(tmp_path, SequenceClient()) as web:
        assert "样本条件" in web.get("/api/profile").json()["fields"]["question"]["value"]
    with workspace(tmp_path / "other", SequenceClient()) as other:
        assert other.get("/api/profile").json()["fields"] == {}


def test_goal_deleted_while_model_is_reading(tmp_path):
    started, released = Event(), Event()

    class Paused:
        def complete(self, stage, prompt):
            started.set()
            assert released.wait(5)
            return '{"related":true,"quote":"test passage","connection":"测试方法"}'

    with workspace(tmp_path, Paused()) as web, ThreadPoolExecutor(max_workers=1) as worker:
        paper = upload(web, "A test passage about memory.")
        goal = edit(web, "question", "支持哪种方法？")["revision"]
        task = worker.submit(web.post, f"/api/papers/{paper}/reading-link",
                             json={"revision": goal, "page": 1, "start": 0})
        try:
            assert started.wait(5)
            edit(web, "question", "", goal)
        finally:
            released.set()
        assert task.result().json() == {"link": None}
