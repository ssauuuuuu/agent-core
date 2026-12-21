"""阶段 18.4 兼容与安装验证测试：旧会话迁移、状态/事件版本约定、/v1 与 /v2 共存、依赖与启动核验。"""
from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

import agent
from agent.audit import (
    AUDIT_BUNDLE_VERSION,
    AuditBundle,
    AuditRecordCorruptedError,
)
from agent.client import (
    SDK_CONTRACT_VERSION,
    SDK_VERSION,
    AgentClient,
)
from agent.config import Config
from agent.engine.events import EVENT_PROTOCOL_VERSION
from agent.evaluation_record import (
    EVALUATION_RECORD_VERSION,
    EvaluationRecordCorruptedError,
    ReplyEvaluationRecord,
)
from agent.factory import build_agent
from agent.memory.store import JsonFileSessionStore, load_legacy_messages
from agent.run_state import RUN_RECORD_VERSION
from agent.run_store import JsonFileRunStore, UnsupportedRunVersionError
from agent.state import SESSION_STATE_VERSION, RunStatus, SessionState
from app.main import app as default_app
from app.main import create_app
from tests.conftest import ScriptedLLM

ROOT = Path(__file__).resolve().parent.parent


def test_legacy_v01_memory_json_migration(tmp_path: Path):
    """早期 v0.1 memory.json 迁移：过滤 system 消息，完整保留历史轮次。"""
    legacy_path = tmp_path / "memory.json"
    legacy_path.write_text(
        json.dumps(
            [
                {"role": "system", "content": "旧系统提示"},
                {"role": "user", "content": "2号冷库温度是多少？"},
                {"role": "assistant", "content": "当前实测 -18℃。"},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    msgs = load_legacy_messages(legacy_path)
    assert len(msgs) == 2
    assert msgs[0].role == "user" and "2号冷库" in msgs[0].content
    assert msgs[1].role == "assistant" and "-18℃" in msgs[1].content


def test_session_state_version_compat_and_future_guard():
    """SessionState 兼容缺失/v1/v2 存档，并对未知未来高版本或非法版本显式报错。"""
    # 1. 无 version 字段的早期存档
    no_ver = SessionState.from_record(
        {
            "session_id": "s_old_0",
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    assert no_ver.session_id == "s_old_0"
    assert no_ver.status is RunStatus.IDLE
    assert len(no_ver.messages) == 1

    # 2. v1 存档兼容
    v1 = SessionState.from_record(
        {
            "version": 1,
            "session_id": "s_old_1",
            "user_id": "op1",
            "status": "IDLE",
            "messages": [{"role": "user", "content": "检查冷库"}],
        }
    )
    assert v1.user_id == "op1"
    assert v1.to_record()["version"] == SESSION_STATE_VERSION

    # 3. 未来未知高版本与非法类型拒绝
    for bad_ver in (SESSION_STATE_VERSION + 1, 99, 0, -1, True, "2"):
        with pytest.raises(ValueError, match="不支持的会话存档版本"):
            SessionState.from_record(
                {
                    "version": bad_ver,
                    "session_id": "s_future",
                    "messages": [],
                }
            )


@pytest.mark.asyncio
async def test_v2_record_versions_reject_unknown_future(tmp_path: Path):
    """V2.0 持久记录族统一遵循：未来高版本显式拒绝，避免静默丢字段。"""
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    (runs_dir / "run_future.json").write_text(
        json.dumps(
            {
                "version": RUN_RECORD_VERSION + 10,
                "run_id": "run_future",
                "session_id": "s1",
                "phase": "CREATED",
                "created_at": 1.0,
                "updated_at": 1.0,
            }
        ),
        encoding="utf-8",
    )
    run_store = JsonFileRunStore(runs_dir)
    with pytest.raises(UnsupportedRunVersionError):
        await run_store.load("run_future")

    with pytest.raises(EvaluationRecordCorruptedError):
        ReplyEvaluationRecord.from_record(
            {
                "schema_version": EVALUATION_RECORD_VERSION + 10,
                "evaluation_id": "eval_future",
                "reply_id": "reply_1",
                "run_id": "run_1",
                "session_id": "s1",
                "status": "PASSED",
                "evaluator": {
                    "evaluator_id": "r1",
                    "version": "1.0.0",
                    "kind": "rule",
                },
                "dimensions": [],
                "created_at": 1.0,
            }
        )

    with pytest.raises(AuditRecordCorruptedError):
        AuditBundle.from_record(
            {
                "schema_version": AUDIT_BUNDLE_VERSION + 10,
                "audit_id": "audit_future",
                "run_id": "run_1",
                "session_id": "s1",
                "created_at": 1.0,
            }
        )


@pytest.mark.asyncio
async def test_legacy_v1_session_file_continued_by_v2_api(tmp_path: Path):
    """磁盘上既有 V1.0 会话文件可直接被 V2.0 HTTP 与 AgentClient 无缝续聊。"""
    cfg = Config(
        api_key="test",
        base_url="http://test",
        model="m",
        data_dir=tmp_path,
    )
    sessions_dir = cfg.sessions_dir
    sessions_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    (sessions_dir / "legacy_cold.json").write_text(
        json.dumps(
            {
                "version": 1,
                "session_id": "legacy_cold",
                "user_id": "op_legacy",
                "status": "IDLE",
                "summary": "历史记录：冷库A设定 -18℃",
                "summarized_upto": 0,
                "messages": [
                    {"role": "user", "content": "之前我们聊过冷库A"},
                    {"role": "assistant", "content": "是的，冷库A已设定为 -18℃。"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    store = JsonFileSessionStore(sessions_dir)
    loaded = await store.load("legacy_cold")
    assert loaded is not None and len(loaded.messages) == 2

    llm = ScriptedLLM(["已衔接历史上下文，冷库A当前维持 -18℃。"])
    ag = build_agent(
        cfg,
        llm=llm,
    )
    sdk = AgentClient(ag)
    app = create_app(
        agent=ag,
        config=cfg,
        client=sdk,
    )
    tc = TestClient(app)

    r_v2 = tc.post(
        "/v2/runs",
        json={
            "session_id": "legacy_cold",
            "user_id": "op_legacy",
            "text": "继续确认状态",
        },
    )
    assert r_v2.status_code == 200
    body = r_v2.json()
    assert body["phase"] == "COMPLETED"
    assert body["result"]["outcome"] == "SUCCEEDED"

    # 历史 2 条 + 新轮 2 条均保留在原会话中
    r_sess = tc.get("/v1/sessions/legacy_cold")
    assert r_sess.status_code == 200
    assert len(r_sess.json()["messages"]) == 4


def test_v1_v2_api_coexistence_and_version_headers(make_agent):
    """/healthz 与 SSE 明确透出版本契约，/v1/* 与 /v2/* 路由并存互不破坏。"""
    ag = make_agent(["V1回复", "V2流式回复"])
    tc = TestClient(create_app(ag))

    hz = tc.get("/healthz")
    assert hz.status_code == 200
    hz_json = hz.json()
    assert hz_json["version"] == agent.__version__
    assert hz_json["sdk_version"] == SDK_VERSION
    assert hz_json["contract_version"] == SDK_CONTRACT_VERSION
    assert hz_json["event_protocol_version"] == EVENT_PROTOCOL_VERSION

    r1 = tc.post(
        "/v1/chat",
        json={
            "session_id": "coexist_s",
            "message": "老接口测试",
        },
    )
    assert r1.status_code == 200 and r1.json()["content"] == "V1回复"

    r2 = tc.post(
        "/v2/runs",
        json={
            "session_id": "coexist_s",
            "text": "新流式接口测试",
            "stream": True,
        },
    )
    assert r2.status_code == 200
    assert r2.headers.get("x-sdk-version") == SDK_VERSION
    assert r2.headers.get("x-contract-version") == str(SDK_CONTRACT_VERSION)
    assert r2.headers.get("x-event-protocol-version") == str(EVENT_PROTOCOL_VERSION)
    assert "event: run_start" in r2.text and "event: done" in r2.text


def test_packaging_requirements_env_template_and_check_env():
    """核对 pyproject.toml、requirements.txt、.env.example 与 check_env.py 一致可执行。"""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == agent.__version__
    assert "build-system" in pyproject
    assert "setuptools" in pyproject["tool"]

    core_deps = pyproject["project"]["dependencies"]
    dev_deps = pyproject["project"]["optional-dependencies"]["dev"]
    assert any(d.startswith("httpx") for d in dev_deps)

    req_lines = [
        ln.strip()
        for ln in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    req_names = {ln.split(">=")[0].split("==")[0].strip().lower() for ln in req_lines}
    for dep in core_deps:
        pkg_name = dep.split(">=")[0].split("==")[0].strip().lower()
        assert pkg_name in req_names, f"requirements.txt 缺少核心依赖: {pkg_name}"
    assert "openai==3.49.0" not in req_lines

    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    for key in (
        "DEEPSEEK_API_KEY=",
        "DEEPSEEK_BASE_URL=",
        "DEEPSEEK_MODEL=",
        "DEEPSEEK_FALLBACK_MODEL=",
        "APP_API_KEYS=",
    ):
        assert key in env_example

    proc = subprocess.run(
        [sys.executable, str(ROOT / "check_env.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "环境自检通过" in proc.stdout


def test_cli_and_web_entrypoints_import_cleanly():
    """验证默认 ASGI 应用与 CLI 入口均可直接导入并注册了核心路由。"""
    import main as cli_main

    assert isinstance(default_app, FastAPI)
    paths = {getattr(r, "path", "") for r in default_app.routes}
    assert "/v1/chat/stream" in paths
    assert "/v2/runs" in paths
    assert "/v2/runs/{run_id}" in paths
    assert "/v2/runs/{run_id}/input" in paths
    assert "/v2/runs/{run_id}/signal" in paths
    assert "/v2/runs/{run_id}/cancel" in paths
    assert callable(cli_main.main_async)
    assert callable(cli_main.consume_events)
    assert callable(cli_main.handle_command)
