#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hooks/downloads.py 的独立小测试（不依赖网络与真实仓库）。

运行：python tests/test_downloads.py
"""

import importlib.util
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock
from urllib.parse import quote

# 避免运行测试时在 hooks/ 下生成 __pycache__/.pyc 残留
sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
HOOK_PATH = REPO_ROOT / "hooks" / "downloads.py"

# 直接按文件路径加载 hook（无需 hooks/__init__.py，保证测试独立可运行）
spec = importlib.util.spec_from_file_location("downloads", HOOK_PATH)
downloads = importlib.util.module_from_spec(spec)
spec.loader.exec_module(downloads)

ENV_KEYS = (
    downloads.ENV_OWNER,
    downloads.ENV_REPO,
    downloads.ENV_BRANCH,
    downloads.ENV_GITHUB_REPOSITORY,
)


class TestEncodePath(unittest.TestCase):
    def test_chinese_space_special_encoded(self):
        p = "docs/材化部课程/无机化学/foo 答案（第1版）.pdf"
        self.assertEqual(
            downloads._encode_path(p),
            "/".join(quote(seg) for seg in p.split("/")),
        )
        self.assertNotIn(" ", downloads._encode_path(p))
        self.assertNotIn("材", downloads._encode_path(p))

    def test_keep_slash(self):
        enc = downloads._encode_path("docs/a/b.pdf")
        self.assertEqual(enc.count("/"), 2)
        self.assertNotIn("\\", enc)


class TestFileSize(unittest.TestCase):
    def test_normal_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.bin")
            with open(p, "wb") as f:
                f.write(b"x" * 12345)
            self.assertEqual(downloads._file_size(p), 12345)

    def test_lfs_pointer_parses_size(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.pdf")
            with open(p, "wb") as f:
                f.write(
                    b"version https://git-lfs.github.com/spec/v1\n"
                    b"oid sha256:4d7a214614ab2935c943f9e0ff69d22eadbb8f32b1258daaa5e2ca24d17e2393\n"
                    b"size 999001\n"
                )
            self.assertEqual(downloads._file_size(p), 999001)


class TestMakeUrls(unittest.TestCase):
    def test_normal_uses_raw(self):
        url, source = downloads._make_urls("o", "r", "main", "docs/材化部课程/a b.pdf", False)
        self.assertTrue(url.startswith("https://raw.githubusercontent.com/o/r/main/"))
        self.assertIn("%20", url)
        self.assertEqual(
            source,
            "https://github.com/o/r/blob/main/" + downloads._encode_path("docs/材化部课程/a b.pdf"),
        )

    def test_lfs_uses_media(self):
        url, _ = downloads._make_urls("o", "r", "main", "docs/a.pdf", True)
        self.assertTrue(url.startswith("https://media.githubusercontent.com/media/o/r/main/"))


class TestParseRemote(unittest.TestCase):
    def test_https_with_git(self):
        self.assertEqual(downloads._parse_remote("https://github.com/o/r.git"), ("o", "r"))

    def test_https_without_git(self):
        self.assertEqual(downloads._parse_remote("https://github.com/o/r"), ("o", "r"))

    def test_ssh(self):
        self.assertEqual(downloads._parse_remote("git@github.com:o/r.git"), ("o", "r"))

    def test_empty(self):
        self.assertEqual(downloads._parse_remote(None), (None, None))


class TestResolveRepo(unittest.TestCase):
    def _clean_env(self):
        ctx = mock.patch.dict(os.environ, {}, clear=False)
        ctx.start()
        self.addCleanup(ctx.stop)
        for k in ENV_KEYS:
            os.environ.pop(k, None)

    def test_explicit_env_has_highest_priority(self):
        self._clean_env()
        os.environ[downloads.ENV_OWNER] = "myowner"
        os.environ[downloads.ENV_REPO] = "myrepo"
        os.environ[downloads.ENV_BRANCH] = "dev"
        os.environ[downloads.ENV_GITHUB_REPOSITORY] = "ghorg/ghrepo"
        got = downloads._resolve_repo(repo_url="https://github.com/cfg/repo")
        self.assertEqual(got, ("myowner", "myrepo", "dev"))

    def test_github_repository_used(self):
        self._clean_env()
        os.environ[downloads.ENV_GITHUB_REPOSITORY] = "ghorg/ghrepo"
        got = downloads._resolve_repo(repo_url="https://github.com/cfg/repo")
        self.assertEqual(got, ("ghorg", "ghrepo", "main"))

    def test_config_repo_url_used(self):
        self._clean_env()
        got = downloads._resolve_repo(
            repo_url="https://github.com/Wechsels/Full-Guide-of-CCCEMS-Soochow-University")
        self.assertEqual(got, ("Wechsels", "Full-Guide-of-CCCEMS-Soochow-University", "main"))

    def test_branch_always_main_not_head(self):
        self._clean_env()
        with mock.patch.object(downloads, "_git", return_value="HEAD\n"):
            owner, repo, branch = downloads._resolve_repo(repo_url=None, repo_root=".")
        self.assertEqual(branch, "main")
        self.assertNotEqual(branch, "HEAD")
        self.assertTrue(owner and repo)


class TestBuildFileRecords(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        docs = pathlib.Path(self.tmp.name) / "docs"

        for cat in downloads.CATEGORY_DIRS:
            (docs / cat).mkdir(parents=True, exist_ok=True)

        course = docs / "材化部课程" / "无机化学"
        course.mkdir(parents=True)
        (course / "讲义.pdf").write_bytes(b"%PDF-1.4 fake")
        (course / "课件 ppt.pptx").write_bytes(b"pptxfake")
        (course / "校徽.png").write_bytes(b"pngfake")
        (course / "logo.ai").write_bytes(b"aifake")
        (course / "大文件.pdf").write_bytes(
            b"version https://git-lfs.github.com/spec/v1\n"
            b"oid sha256:abc\n"
            b"size 654321\n"
        )
        (course / "README.md").write_text("# x", encoding="utf-8")
        (course / "脚本.py").write_text("print(1)\n", encoding="utf-8")
        (course / "index.html").write_text("<html></html>", encoding="utf-8")
        (course / ".hidden.pdf").write_bytes(b"h")
        (course / "个人未提交.pdf").write_bytes(b"untracked")

        book = docs / "材化部书籍" / "某书"
        book.mkdir(parents=True)
        (book / "audio.mp3").write_bytes(b"mp3fake")

        (docs / "lib").mkdir()
        (docs / "lib" / "logo.png").write_bytes(b"png")
        (docs / "README.md").write_text("# home", encoding="utf-8")

        self.docs_dir = str(docs)
        self.repo_root = self.tmp.name
        self.tracked = {
            "docs/材化部课程/无机化学/讲义.pdf",
            "docs/材化部课程/无机化学/课件 ppt.pptx",
            "docs/材化部课程/无机化学/校徽.png",
            "docs/材化部课程/无机化学/logo.ai",
            "docs/材化部课程/无机化学/大文件.pdf",
            "docs/材化部课程/无机化学/README.md",
            "docs/材化部课程/无机化学/脚本.py",
            "docs/材化部课程/无机化学/index.html",
            "docs/材化部课程/无机化学/.hidden.pdf",
            "docs/材化部书籍/某书/audio.mp3",
        }
        self.lfs = {"docs/材化部课程/无机化学/大文件.pdf"}

    def _build(self, **kw):
        args = dict(tracked=self.tracked, lfs=self.lfs,
                    owner="o", repo="r", branch="main")
        args.update(kw)
        return downloads.build_file_records(self.docs_dir, self.repo_root, **args)

    def test_records(self):
        recs = self._build()
        paths = {r["path"] for r in recs}

        self.assertIn("材化部课程/无机化学/讲义.pdf", paths)
        self.assertIn("材化部课程/无机化学/课件 ppt.pptx", paths)
        self.assertIn("材化部课程/无机化学/大文件.pdf", paths)
        self.assertIn("材化部书籍/某书/audio.mp3", paths)
        self.assertIn("材化部课程/无机化学/校徽.png", paths)
        self.assertIn("材化部课程/无机化学/logo.ai", paths)

        self.assertNotIn("材化部课程/无机化学/README.md", paths)
        self.assertNotIn("材化部课程/无机化学/脚本.py", paths)
        self.assertNotIn("材化部课程/无机化学/index.html", paths)
        self.assertNotIn("材化部课程/无机化学/.hidden.pdf", paths)
        self.assertNotIn("材化部课程/无机化学/个人未提交.pdf", paths)
        self.assertNotIn("lib/logo.png", paths)
        self.assertNotIn("README.md", paths)

        by_path = {r["path"]: r for r in recs}
        normal = by_path["材化部课程/无机化学/讲义.pdf"]
        self.assertEqual(normal["size"], len(b"%PDF-1.4 fake"))
        self.assertTrue(normal["url"].startswith("https://raw.githubusercontent.com/"))

        lfs_rec = by_path["材化部课程/无机化学/大文件.pdf"]
        self.assertEqual(lfs_rec["size"], 654321)
        self.assertTrue(lfs_rec["url"].startswith("https://media.githubusercontent.com/media/"))

        self.assertTrue(all(not r["path"].startswith("docs/") for r in recs))
        self.assertTrue(all("/" in r["path"] and "\\" not in r["path"] for r in recs))
        self.assertEqual(list(recs[0].keys()), ["path", "size", "url", "source"])
        self.assertEqual([r["path"] for r in recs], sorted(r["path"] for r in recs))

    def test_lfs_pointer_detected_without_git_lfs_list(self):
        recs = self._build(lfs=set())
        by_path = {r["path"]: r for r in recs}
        lfs_rec = by_path["材化部课程/无机化学/大文件.pdf"]
        self.assertEqual(lfs_rec["size"], 654321)
        self.assertTrue(lfs_rec["url"].startswith("https://media.githubusercontent.com/media/"))

    def test_large_file_skips_head_read(self):
        course = pathlib.Path(self.docs_dir) / "材化部课程" / "无机化学"
        (course / "大附件.pdf").write_bytes(b"%PDF-1.7\n" + b"x" * 3000)
        self.tracked.add("docs/材化部课程/无机化学/大附件.pdf")
        calls = []
        orig = downloads._read_head

        def spy(p):
            calls.append(pathlib.Path(p).name)
            return orig(p)

        with mock.patch.object(downloads, "_read_head", side_effect=spy):
            recs = self._build()
        self.assertNotIn("大附件.pdf", calls)
        self.assertIn("大文件.pdf", calls)
        by_path = {r["path"]: r for r in recs}
        self.assertEqual(by_path["材化部课程/无机化学/大附件.pdf"]["size"], 3009)
        self.assertTrue(by_path["材化部课程/无机化学/大附件.pdf"]["url"].startswith(
            "https://raw.githubusercontent.com/"))

    def test_missing_git_manifest_raises(self):
        with self.assertRaises(RuntimeError):
            downloads.build_file_records(
                self.docs_dir, self.repo_root, tracked=None, lfs=set(),
                owner="o", repo="r", branch="main")

    def test_empty_tracked_allowed(self):
        recs = self._build(tracked=set())
        self.assertEqual(recs, [])

    def test_symlink_rejected(self):
        course = pathlib.Path(self.docs_dir) / "材化部课程" / "无机化学"
        link = course / "链接.pdf"
        try:
            os.symlink(course / "讲义.pdf", link)
        except (OSError, NotImplementedError):
            self.skipTest("当前环境不支持创建符号链接")
        try:
            self.tracked.add("docs/材化部课程/无机化学/链接.pdf")
            paths = {r["path"] for r in self._build()}
            self.assertNotIn("材化部课程/无机化学/链接.pdf", paths)
            self.assertIn("材化部课程/无机化学/讲义.pdf", paths)
        finally:
            try:
                link.unlink()
            except OSError:
                pass


class TestWriteJson(unittest.TestCase):
    def test_structure(self):
        with tempfile.TemporaryDirectory() as d:
            out = downloads.write_downloads_json(d, [
                {"path": "材化部课程/x.pdf", "size": 1, "url": "https://u", "source": "https://s"},
            ])
            with open(out, encoding="utf-8") as f:
                data = json.load(f)
        self.assertEqual(set(data.keys()), {"files"})
        self.assertEqual(len(data["files"]), 1)
        rec = data["files"][0]
        self.assertEqual(list(rec.keys())[:4], ["path", "size", "url", "source"])
        self.assertIsInstance(rec["lfs"], bool)
        self.assertIn(rec["kind"], ("其他", "压缩/安装包", "课件", "复习笔记", "试卷真题", "习题作业", "教材参考", "实验报告"))
        self.assertEqual(rec["sourceStatus"], "unverified")

    def test_ensure_ascii_false_and_utf8(self):
        with tempfile.TemporaryDirectory() as d:
            out = downloads.write_downloads_json(d, [
                {"path": "材化部课程/x.pdf", "size": 1, "url": "https://u", "source": "https://s"},
            ])
            raw = pathlib.Path(out).read_text(encoding="utf-8")
        self.assertIn("材化部课程", raw)


if __name__ == "__main__":
    unittest.main(verbosity=2)
