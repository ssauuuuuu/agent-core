"""V2.5 环境与安装自检脚本：校验 Python 版本、核心依赖、V2.0/V2.5 模块零可选依赖导入与契约版本。"""
from __future__ import annotations

import importlib
import importlib.metadata as metadata
import sys
from pathlib import Path

REQUIRED_PACKAGES = (
    "openai",
    "python-dotenv",
    "pydantic",
    "fastapi",
    "uvicorn",
)
OPTIONAL_PACKAGES = (
    "httpx",
    "pytest",
    "pytest-asyncio",
    "tiktoken",
    "mcp",
    "numpy",
    "croniter",
    "psycopg",
    "redis",
    "opentelemetry-api",
)

V2_5_MODULES = (
    "agent.tools.mcp",
    "agent.tools.sandbox",
    "agent.artifacts",
    "agent.planning",
    "agent.skills",
    "agent.collab",
    "agent.triggers",
    "agent.storage",
    "agent.runtime",
    "agent.governance",
    "agent.observability.otel",
)


def check_environment() -> int:
    print("=" * 60)
    print("agent-core V2.5 环境与兼容自检")
    print("=" * 60)
    py_ok = sys.version_info >= (3, 11)
    print(f"Python 版本   : {sys.version.split()[0]} ({'OK' if py_ok else '需要 >= 3.11'})")
    print(f"解释器路径    : {sys.executable}")
    print(f"当前工作目录  : {Path.cwd()}")
    print(f"是否在 venv   : {sys.prefix != sys.base_prefix}")

    missing_required: list[str] = []
    print("\n[核心运行依赖]")
    for pkg in REQUIRED_PACKAGES:
        try:
            ver = metadata.version(pkg)
            print(f"  ✓ {pkg:<16} {ver}")
        except metadata.PackageNotFoundError:
            missing_required.append(pkg)
            print(f"  ✗ {pkg:<16} 未安装")

    print("\n[开发与可选依赖]")
    for pkg in OPTIONAL_PACKAGES:
        try:
            ver = metadata.version(pkg)
            print(f"  ✓ {pkg:<16} {ver}")
        except metadata.PackageNotFoundError:
            print(f"  - {pkg:<16} 未安装（可选）")

    import_errors: list[str] = []
    print("\n[入口模块与版本契约]")
    for mod_name in ("agent", "agent.client", "app.main", "main", *V2_5_MODULES):
        try:
            importlib.import_module(mod_name)
            print(f"  ✓ import {mod_name}")
        except Exception as exc:
            import_errors.append(f"{mod_name}: {exc}")
            print(f"  ✗ import {mod_name} -> {exc}")

    if not import_errors:
        import agent
        from agent.client import SDK_CONTRACT_VERSION, SDK_VERSION
        from agent.engine.events import EVENT_PROTOCOL_VERSION
        from agent.run_state import RUN_RECORD_VERSION
        from agent.state import SESSION_STATE_VERSION

        print(
            f"  契约版本: package={agent.__version__} | sdk={SDK_VERSION} | "
            f"contract=v{SDK_CONTRACT_VERSION} | event=v{EVENT_PROTOCOL_VERSION} | "
            f"session=v{SESSION_STATE_VERSION} | run=v{RUN_RECORD_VERSION}"
        )

    env_exists = Path(".env").exists()
    print(f"\n[.env 配置文件] {'已存在' if env_exists else '未找到（离线测试可用，连真模型前请从 .env.example 复制）'}")
    print("=" * 60)

    if not py_ok or missing_required or import_errors:
        print("自检未通过，请先按 README.md 安装缺失依赖。")
        return 1

    print("环境自检通过：可运行 py -m pytest -q、py -m eval.run_eval 或启动 CLI/Web。")
    return 0


if __name__ == "__main__":
    sys.exit(check_environment())
