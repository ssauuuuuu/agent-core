"""V2.5 灾备演练脚本：共享 SQL 库在线热备、审计归档、SHA-256 完整性校验、空库恢复与只读核验。

命令行用法::

    py scripts/backup_restore.py backup --db data/shared.db --out backups/snap_01
    py scripts/backup_restore.py restore --backup backups/snap_01 --target-db data/restored.db
    py scripts/backup_restore.py verify --backup backups/snap_01 --target-db data/restored.db
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any


class BackupIntegrityError(RuntimeError):
    """备份归档损坏、缺失清单或 SHA-256 校验不通过时抛出。"""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sqlite_table_counts(db_path: Path, *, readonly: bool = False) -> dict[str, int]:
    if readonly:
        uri = f"file:{db_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
    else:
        conn = sqlite3.connect(str(db_path))
    try:
        tables = [
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        counts: dict[str, int] = {}
        for tbl in tables:
            row = conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()
            counts[tbl] = int(row[0]) if row is not None else 0
        return counts
    finally:
        conn.close()


def create_backup(
    *,
    output_dir: str | Path,
    sqlite_db: str | Path | None = None,
    data_dirs: dict[str, str | Path] | None = None,
    archive_audits_jsonl: bool = True,
) -> dict[str, Any]:
    """执行一致性备份并生成带 SHA-256 指纹与表行数快照的 manifest.json。"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    files_manifest: dict[str, str] = {}
    table_counts: dict[str, int] = {}

    if sqlite_db is not None:
        src_db = Path(sqlite_db)
        if not src_db.exists():
            raise FileNotFoundError(f"源数据库不存在: {src_db}")
        dst_db = out / "database.sqlite"
        tmp_db = out / ".database.sqlite.tmp"
        src_conn = sqlite3.connect(str(src_db))
        dst_conn = sqlite3.connect(str(tmp_db))
        try:
            src_conn.backup(dst_conn)
            dst_conn.commit()
        finally:
            dst_conn.close()
            src_conn.close()
        os.replace(tmp_db, dst_db)
        files_manifest["database.sqlite"] = _sha256_file(dst_db)
        table_counts = _sqlite_table_counts(dst_db, readonly=True)

        if archive_audits_jsonl and "audits" in table_counts:
            audit_file = out / "audits_archive.jsonl"
            conn = sqlite3.connect(str(dst_db))
            try:
                rows = conn.execute(
                    "SELECT payload_json FROM audits ORDER BY created_at ASC"
                ).fetchall()
            finally:
                conn.close()
            lines = [str(r[0]) for r in rows]
            audit_file.write_text(
                ("\n".join(lines) + "\n") if lines else "",
                encoding="utf-8",
            )
            files_manifest["audits_archive.jsonl"] = _sha256_file(audit_file)

    archived_dirs: list[str] = []
    if data_dirs:
        tar_path = out / "data_dirs.tar.gz"
        tmp_tar = out / ".data_dirs.tar.gz.tmp"
        with tarfile.open(tmp_tar, "w:gz") as tar:
            for name, dir_path in sorted(data_dirs.items()):
                p = Path(dir_path)
                if p.exists():
                    tar.add(p, arcname=name)
                    archived_dirs.append(name)
        os.replace(tmp_tar, tar_path)
        files_manifest["data_dirs.tar.gz"] = _sha256_file(tar_path)

    manifest = {
        "schema_version": 1,
        "created_at": time.time(),
        "files": files_manifest,
        "table_counts": table_counts,
        "archived_dirs": archived_dirs,
    }
    manifest_path = out / "manifest.json"
    tmp_manifest = out / ".manifest.json.tmp"
    tmp_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp_manifest, manifest_path)
    return manifest


def verify_backup_integrity(backup_dir: str | Path) -> dict[str, Any]:
    """校验备份目录下所有归档文件 SHA-256 指纹完整性。"""
    bdir = Path(backup_dir)
    manifest_path = bdir / "manifest.json"
    if not manifest_path.exists():
        raise BackupIntegrityError(f"备份清单缺失: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files: dict[str, str] = manifest.get("files") or {}
    for rel_name, expected_sha in files.items():
        fp = bdir / rel_name
        if not fp.exists():
            raise BackupIntegrityError(f"备份文件缺失: {rel_name}")
        actual_sha = _sha256_file(fp)
        if actual_sha != expected_sha:
            raise BackupIntegrityError(
                f"备份文件校验失败({rel_name}): 期望 {expected_sha}，实际 {actual_sha}"
            )
    return manifest


def restore_backup(
    *,
    backup_dir: str | Path,
    target_sqlite_db: str | Path | None = None,
    target_data_root: str | Path | None = None,
) -> dict[str, Any]:
    """先验 SHA-256 完整性，再恢复至目标空库/目标目录，并自动执行只读核验。"""
    manifest = verify_backup_integrity(backup_dir)
    bdir = Path(backup_dir)
    report: dict[str, Any] = {
        "verified_files": sorted((manifest.get("files") or {}).keys()),
        "restored_db": None,
        "restored_dirs": [],
        "readonly_check": None,
    }

    if target_sqlite_db is not None and "database.sqlite" in (manifest.get("files") or {}):
        dst_db = Path(target_sqlite_db)
        dst_db.parent.mkdir(parents=True, exist_ok=True)
        for wal_suffix in ("-wal", "-shm"):
            sidecar = Path(f"{dst_db}{wal_suffix}")
            if sidecar.exists():
                sidecar.unlink()
        shutil.copy2(bdir / "database.sqlite", dst_db)
        report["restored_db"] = str(dst_db)
        report["readonly_check"] = verify_restored_sqlite(
            dst_db,
            expected_counts=manifest.get("table_counts") or {},
        )

    if target_data_root is not None and "data_dirs.tar.gz" in (manifest.get("files") or {}):
        root = Path(target_data_root)
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as stage:
            stage_root = Path(stage).resolve()
            with tarfile.open(bdir / "data_dirs.tar.gz", "r:gz") as tar:
                for member in tar.getmembers():
                    if not (member.isfile() or member.isdir()):
                        raise BackupIntegrityError(
                            f"拒绝非常规文件归档项（禁止软链接/硬链接/设备）: {member.name}"
                        )
                    member_path = Path(member.name)
                    if (
                        member.name.startswith(("/", "\\"))
                        or member_path.is_absolute()
                        or ".." in member_path.parts
                        or (member_path.parts and ":" in member_path.parts[0])
                    ):
                        raise BackupIntegrityError(f"拒绝不安全归档路径: {member.name}")
                    resolved = (stage_root / member_path).resolve()
                    if not resolved.is_relative_to(stage_root):
                        raise BackupIntegrityError(f"拒绝越界归档路径: {member.name}")
                tar.extractall(stage, filter="data")
            for item in Path(stage).iterdir():
                dest = root / item.name
                if dest.exists():
                    shutil.rmtree(dest) if dest.is_dir() else dest.unlink()
                shutil.move(str(item), str(dest))
                report["restored_dirs"].append(item.name)

    return report


def verify_restored_sqlite(
    db_path: str | Path,
    *,
    expected_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """以只读模式打开恢复后的数据库，执行 PRAGMA integrity_check 并核对全部表行数。"""
    target = Path(db_path)
    if not target.exists():
        raise BackupIntegrityError(f"恢复后的目标库不存在: {target}")
    uri = f"file:{target.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        check_row = conn.execute("PRAGMA integrity_check;").fetchone()
        integrity = str(check_row[0]) if check_row else "unknown"
        if integrity.lower() != "ok":
            raise BackupIntegrityError(f"SQLite 完整性核验失败: {integrity}")
    finally:
        conn.close()

    actual_counts = _sqlite_table_counts(target, readonly=True)
    if expected_counts is not None:
        for tbl, exp in expected_counts.items():
            act = actual_counts.get(tbl, -1)
            if act != exp:
                raise BackupIntegrityError(
                    f"表 '{tbl}' 恢复行数不匹配: 期望 {exp}，实际 {act}"
                )
    return {
        "integrity_check": "ok",
        "table_counts": actual_counts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="agent-core V2.5 备份、恢复与只读核验工具")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bak = sub.add_parser("backup", help="执行在线备份与审计归档")
    p_bak.add_argument("--db", required=True, help="源 SQLite 数据库路径")
    p_bak.add_argument("--out", required=True, help="备份输出目录")

    p_res = sub.add_parser("restore", help="校验完整性并恢复到目标库")
    p_res.add_argument("--backup", required=True, help="备份目录")
    p_res.add_argument("--target-db", required=True, help="恢复目标数据库路径")

    p_ver = sub.add_parser("verify", help="只读核验恢复后的数据库与清单")
    p_ver.add_argument("--backup", required=True, help="备份目录")
    p_ver.add_argument("--target-db", required=True, help="目标数据库路径")

    args = parser.parse_args(argv)
    if args.cmd == "backup":
        manifest = create_backup(output_dir=args.out, sqlite_db=args.db)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "restore":
        report = restore_backup(backup_dir=args.backup, target_sqlite_db=args.target_db)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    manifest = verify_backup_integrity(args.backup)
    res = verify_restored_sqlite(args.target_db, expected_counts=manifest.get("table_counts"))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
