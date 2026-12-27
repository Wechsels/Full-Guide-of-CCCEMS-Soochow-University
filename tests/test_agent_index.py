#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""静态 Agent 索引（hooks/downloads.py）与站点校验（scripts/check_site.py）测试。"""

import contextlib
import hashlib
import importlib.util
import io
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


downloads = _load("downloads", "hooks/downloads.py")
check_site = _load("check_site", "scripts/check_site.py")


def blob_sha1(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def lfs_pointer(sha, size, extra=""):
    return (
        "version https://git-lfs.github.com/spec/v1\n"
        "%soid sha256:%s\nsize %d\n" % (extra, sha, size)
    ).encode("utf-8")


class AgentRepoBase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = pathlib.Path(tmp.name)
        self.root = self.tmp / "repo"
        self.root.mkdir()
        self.docs = self.root / "docs"
        self.site = self.tmp / "site"
        for category in downloads.CATEGORY_DIRS:
            (self.docs / category).mkdir(parents=True, exist_ok=True)
        self.git("init", "-q")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "user.name", "Test")
        self.git("config", "core.autocrlf", "false")
        self.write_skill("1.0.0")

    def git(self, *args):
        return subprocess.run(
            ["git", *args], cwd=self.root,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        ).stdout.decode("utf-8", "replace").strip()

    def write_skill(self, version):
        path = self.root / "skills" / "suda-cccems-guide" / "SKILL.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("---\nname: suda-cccems-guide\nmetadata:\n  version: %s\n---\n"
                        % version, encoding="utf-8")

    def write_bytes(self, rel, data):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "init")

    def build_site_fixture(self):
        self.pc = "材化部课程/物理化学"
        self.normal = {
            self.pc + "/讲义.pdf": b"%PDF-1.4 normal",
            "材化部课程/media/普通.txt": b"media-dir-not-lfs",
            "材化部资料/申请/表格.docx": b"docx-data",
        }
        for rel, data in self.normal.items():
            self.write_bytes("docs/" + rel, data)
        self.lfs_sha = "a" * 64
        self.lfs_size = 123456
        self.lfs_rel = self.pc + "/大文件.pdf"
        self.write_bytes("docs/" + self.lfs_rel, lfs_pointer(self.lfs_sha, self.lfs_size))
        self.commit()
        # 模拟历史 autocrlf/已 smudge：工作区大小与 HEAD 不一致。
        self.write_bytes("docs/" + self.pc + "/讲义.pdf", b"working-tree-size-mismatch")
        self.write_bytes("docs/" + self.lfs_rel, b"z" * (self.lfs_size + 99))
        return downloads.build_file_records(
            self.docs, self.root, lfs=set(), owner="o", repo="r", branch="main")


class TestAgentIndex(AgentRepoBase):
    def test_head_sizes_lfs_oids_yaml_and_site_check(self):
        records = self.build_site_fixture()
        head = self.git("rev-parse", "HEAD")
        payloads, head_records = downloads.build_agent_files(records, self.root)

        self.assertEqual(payloads["version.json"],
                         {"schema": 1, "ref": head, "skill": "1.0.0"})
        by_path = {r["path"]: r for r in head_records}
        self.assertEqual(by_path[self.pc + "/讲义.pdf"]["size"],
                         len(self.normal[self.pc + "/讲义.pdf"]))
        self.assertEqual(by_path[self.lfs_rel]["size"], self.lfs_size)
        self.assertNotEqual(
            next(r["size"] for r in records if r["path"] == self.lfs_rel), self.lfs_size)

        catalog = payloads["catalog.json"]
        self.assertEqual(catalog["ref"], head)
        groups = {g["path"]: g for g in catalog["groups"]}
        self.assertEqual(groups[self.pc]["count"], 2)
        self.assertEqual(groups[self.pc]["size"],
                         len(self.normal[self.pc + "/讲义.pdf"]) + self.lfs_size)
        for group in catalog["groups"]:
            expected = hashlib.sha256(group["path"].encode()).hexdigest()[:16] + ".json"
            self.assertEqual(group["index"], expected)
            shard = payloads[group["index"]]
            self.assertEqual((shard["schema"], shard["ref"]), (1, head))
            self.assertEqual(len(shard["files"]), group["count"])
            self.assertEqual(sum(f["size"] for f in shard["files"]), group["size"])

        files = {f["path"]: f for f in payloads[groups[self.pc]["index"]]["files"]}
        self.assertEqual(files[self.lfs_rel]["oid"], "sha256:" + self.lfs_sha)
        self.assertEqual(files[self.pc + "/讲义.pdf"]["oid"],
                         "git:" + blob_sha1(self.normal[self.pc + "/讲义.pdf"]))
        media_group = groups["材化部课程/media"]
        media_file = payloads[media_group["index"]]["files"][0]
        self.assertEqual(media_file["oid"],
                         "git:" + blob_sha1(self.normal["材化部课程/media/普通.txt"]))

        stale = self.site / "agent" / "0123456789abcdef.json"
        stale.parent.mkdir(parents=True)
        stale.write_text("{}\n", encoding="utf-8")
        agent_dir, written_records = downloads.write_agent_index(
            self.site, records, self.root)
        downloads.write_downloads_json(self.site, written_records)
        self.assertEqual(pathlib.Path(agent_dir), self.site / "agent")
        self.assertFalse(stale.exists())
        self.assertEqual({p.name for p in (self.site / "agent").iterdir()}, set(payloads))
        raw = (self.site / "agent" / "catalog.json").read_text(encoding="utf-8")
        self.assertIn("材化部课程", raw)
        errors, stats = check_site.check_site(self.site, base_path="/")
        self.assertEqual(errors, [])
        self.assertEqual(stats["agent_groups"], len(catalog["groups"]))
        self.assertEqual(stats["agent_files"], len(records))

    def test_errors_pointer_validation_and_on_post_build(self):
        self.write_skill("2.3.4")
        self.assertEqual(downloads._read_skill_version(self.root), "2.3.4")
        with mock.patch.object(downloads, "_git", return_value="HEAD\n"):
            with self.assertRaises(RuntimeError):
                downloads._head_ref(self.root)
        self.write_skill("1.0.0")
        records = self.build_site_fixture()
        bad = dict(records[0], path="材化部课程/不存在/x.pdf")
        with self.assertRaises(RuntimeError) as ctx:
            downloads.build_agent_files(records + [bad], self.root)
        self.assertIn("缺少下载文件", str(ctx.exception))

        bad_rel = self.pc + "/坏指针.pdf"
        self.write_bytes("docs/" + bad_rel, lfs_pointer(
            "b" * 64, 12, extra="oid sha256:" + "c" * 64 + "\n"))
        self.commit()
        bad_records = downloads.build_file_records(
            self.docs, self.root, lfs=set(), owner="o", repo="r", branch="main")
        with self.assertRaises(RuntimeError) as ctx:
            downloads.build_agent_files(bad_records, self.root)
        self.assertIn("唯一", str(ctx.exception))

        (self.root / "skills" / "suda-cccems-guide" / "SKILL.md").unlink()
        with self.assertRaises(RuntimeError) as ctx:
            downloads._read_skill_version(self.root)
        self.assertIn("SKILL.md", str(ctx.exception))

    def test_on_post_build_writes_agent_before_downloads_with_head_sizes(self):
        self.build_site_fixture()

        class Config(dict):
            config_file_path = str(self.root / "mkdocs.yml")

        cfg = Config(docs_dir=str(self.docs), site_dir=str(self.site),
                     repo_url="https://github.com/Wechsels/Full-Guide-of-CCCEMS-Soochow-University")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertIs(downloads.on_post_build(cfg), cfg)
        old = json.loads((self.site / "downloads.json").read_text(encoding="utf-8"))
        self.assertEqual(list(old.keys()), ["files"])
        self.assertTrue(all(list(r.keys())[:4] == ["path", "size", "url", "source"]
                            and isinstance(r["lfs"], bool) and isinstance(r["kind"], str)
                            for r in old["files"]))
        sizes = {r["path"]: r["size"] for r in old["files"]}
        self.assertEqual(sizes[self.pc + "/讲义.pdf"],
                         len(self.normal[self.pc + "/讲义.pdf"]))
        self.assertEqual(sizes[self.lfs_rel], self.lfs_size)
        errors, stats = check_site.check_site(self.site, base_path="/")
        self.assertEqual(errors, [])
        self.assertEqual(stats["agent_files"], len(old["files"]))


class TestCheckSiteAgent(AgentRepoBase):
    def _site(self):
        records = self.build_site_fixture()
        _, head_records = downloads.write_agent_index(self.site, records, self.root)
        downloads.write_downloads_json(self.site, head_records)
        return (json.loads((self.site / "agent" / "catalog.json").read_text(encoding="utf-8")),
                head_records)

    def _write(self, path, data):
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def test_missing_agent_and_require_agent_modes(self):
        self._site()
        shutil.rmtree(self.site / "agent")
        errors, stats = check_site.check_site(self.site, base_path="/")
        self.assertEqual(errors, [])
        self.assertEqual(stats["agent_groups"], 0)
        errors, _ = check_site.check_site(self.site, base_path="/", require_agent=True)
        self.assertTrue(any("site/agent" in e for e in errors))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = check_site.main(["--site", str(self.site)])
        self.assertEqual(code, 1)

    def test_tampered_agent_index_errors(self):
        catalog, _ = self._site()
        version_path = self.site / "agent" / "version.json"
        version = json.loads(version_path.read_text(encoding="utf-8"))
        version.update(skill="", schema=2)
        self._write(version_path, version)
        catalog["ref"] = "0" * 40
        self._write(self.site / "agent" / "catalog.json", catalog)
        errors, _ = check_site.check_site(self.site, base_path="/")
        for needle in ("skill", "schema", "ref 与 agent/version.json 不一致"):
            self.assertTrue(any(needle in e for e in errors), needle)

        self._write(version_path, {})
        errors, _ = check_site.check_site(self.site, base_path="/")
        self.assertTrue(any("version.json schema" in e for e in errors))
        self.assertTrue(any("version.json ref" in e for e in errors))
        self.assertTrue(any("version.json skill" in e for e in errors))

        version.update(skill="1.0.0", schema=1)
        self._write(version_path, version)
        catalog["ref"] = version["ref"]
        group = next(g for g in catalog["groups"] if g["count"] >= 2)
        old_index = group["index"]
        bad_index = "0" * 16 + ".json"
        (self.site / "agent" / old_index).rename(self.site / "agent" / bad_index)
        group["index"] = bad_index
        catalog["groups"][2]["count"] += 1
        self._write(self.site / "agent" / "catalog.json", catalog)
        shard_path = self.site / "agent" / bad_index
        shard = json.loads(shard_path.read_text(encoding="utf-8"))
        shard["files"][0]["oid"] = "md5:bad"
        shard["files"].pop()
        self._write(shard_path, shard)
        (self.site / "agent" / "ffffffffffffffff.json").write_text("{}\n", encoding="utf-8")
        dl_path = self.site / "downloads.json"
        dl = json.loads(dl_path.read_text(encoding="utf-8"))
        dl["files"][0]["size"] += 1
        self._write(dl_path, dl)

        errors, _ = check_site.check_site(self.site, base_path="/")
        for needle in ("index 与 path 的 SHA-256 前缀不一致", "字段类型/取值无效",
                       "files 数量", "缺少 downloads.json 文件",
                       "未被 catalog.json 引用", "总 count", "总 size"):
            self.assertTrue(any(needle in e for e in errors), needle)

        missing_index = catalog["groups"][0]["index"]
        (self.site / "agent" / missing_index).unlink()
        errors, _ = check_site.check_site(self.site, base_path="/")
        self.assertTrue(any("缺失" in e and missing_index in e for e in errors))


if __name__ == "__main__":
    unittest.main(verbosity=2)
