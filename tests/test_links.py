#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hooks/links.py 的独立测试（无需网络与真实仓库）。

运行方式：
    python tests/test_links.py
或：
    python -m unittest discover -s tests -p "test_*.py"
"""

import importlib.util
import pathlib
import tempfile
import unittest
from urllib.parse import unquote

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
HOOK_PATH = REPO_ROOT / "hooks" / "links.py"

# 直接按文件路径加载 hook（无需 hooks/__init__.py，保证测试独立可运行）
_spec = importlib.util.spec_from_file_location("links_hook_under_test", HOOK_PATH)
links = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(links)


class _FakeInclusion:
    def __init__(self, included=True):
        self._included = included

    def is_included(self):
        return self._included


class _FakeFile:
    def __init__(self, src_uri, url, included=True):
        self.src_uri = src_uri
        self.url = url
        self.inclusion = _FakeInclusion(included)


class _FakeFiles:
    def __init__(self, items):
        self._by_uri = {f.src_uri: f for f in items}

    def get_file_from_path(self, path):
        return self._by_uri.get(path)


class TestResolveRelativeUrl(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.docs = pathlib.Path(self._tmp.name) / "docs"
        (self.docs / "材化部课程" / "无机化学").mkdir(parents=True)
        (self.docs / "材化部学习" / "大三下学期").mkdir(parents=True)
        (self.docs / "材化部资料" / "材化部推荐免试研究生" / "相关通知文件").mkdir(parents=True)
        (self.docs / "材化部课程" / "无机化学" / "README.md").write_text("# 无机化学\n", encoding="utf-8")
        (self.docs / "材化部资料" / "材化部推荐免试研究生" / "README.md").write_text("# 推免\n", encoding="utf-8")
        (self.docs / "材化部资料" / "材化部推荐免试研究生" / "相关通知文件" / "README.md").write_text("# 通知\n", encoding="utf-8")
        (self.docs / "材化部资料" / "材化部推荐免试研究生" / "相关通知文件" / "实施办法.pdf").write_bytes(b"%PDF-1.4 fake\n")
        (self.docs / "下载中心.md").write_text("# 下载中心\n", encoding="utf-8")
        (self.docs / "README.md").write_text("# 首页\n", encoding="utf-8")

        self.files = _FakeFiles([
            _FakeFile("README.md", "./"),
            _FakeFile("下载中心.md", "%E4%B8%8B%E8%BD%BD%E4%B8%AD%E5%BF%83/"),
            _FakeFile("提交指南.md", "guide/"),
            _FakeFile("材化部课程/无机化学/README.md", "%E6%9D%90%E5%8C%96%E9%83%A8%E8%AF%BE%E7%A8%8B/%E6%97%A0%E6%9C%BA%E5%8C%96%E5%AD%A6/"),
            _FakeFile("材化部资料/材化部推荐免试研究生/README.md", "%E8%B5%84%E6%96%99/%E6%8E%A8%E5%85%8D/"),
            _FakeFile("材化部资料/材化部推荐免试研究生/相关通知文件/README.md", "%E8%B5%84%E6%96%99/%E6%8E%A8%E5%85%8D/%E9%80%9A%E7%9F%A5/"),
            _FakeFile("材化部资料/材化部推荐免试研究生/相关通知文件/实施办法.pdf", "x.pdf", included=False),
        ])
        self.config = {
            "docs_dir": str(self.docs),
            "repo_url": "https://github.com/Example/Mini",
            "edit_uri": "edit/main/docs/",
        }

    def resolve(self, url, src_uri, page_url):
        return links.resolve_relative_url(
            url, src_uri=src_uri, page_url=page_url, files=self.files, config=self.config
        )

    def test_bare_dir_from_homepage(self):
        got = self.resolve("材化部课程/无机化学", "README.md", "./")
        self.assertEqual(got, "%E6%9D%90%E5%8C%96%E9%83%A8%E8%AF%BE%E7%A8%8B/%E6%97%A0%E6%9C%BA%E5%8C%96%E5%AD%A6/")

    def test_bare_dir_from_nested_markdown_page_adds_level(self):
        # 非 README 页面渲染 URL 多一层（推荐免试攻读研究生/），必须产出 3 个 ../
        src = "材化部学习/大三下学期/推荐免试攻读研究生.md"
        page_url = (
            "%E6%9D%90%E5%8C%96%E9%83%A8%E5%AD%A6%E4%B9%A0/"
            "%E5%A4%A7%E4%B8%89%E4%B8%8B%E5%AD%A6%E6%9C%9F/"
            "%E6%8E%A8%E8%8D%90%E5%85%8D%E8%AF%95%E6%94%BB%E8%AF%BB%E7%A0%94%E7%A9%B6%E7%94%9F/"
        )
        got = self.resolve("../../材化部资料/材化部推荐免试研究生/相关通知文件", src, page_url)
        self.assertEqual(
            got,
            "../../../%E8%B5%84%E6%96%99/%E6%8E%A8%E5%85%8D/%E9%80%9A%E7%9F%A5/",
        )

    def test_return_anchor_preserved(self):
        got = self.resolve("../..#苏大材化课程", "材化部课程/无机化学/README.md",
                           "%E6%9D%90%E5%8C%96%E9%83%A8%E8%AF%BE%E7%A8%8B/%E6%97%A0%E6%9C%BA%E5%8C%96%E5%AD%A6/")
        self.assertEqual(got, "../../#苏大材化课程")

    def test_parent_dir_link(self):
        got = self.resolve("..", "材化部资料/材化部推荐免试研究生/相关通知文件/README.md",
                           "%E8%B5%84%E6%96%99/%E6%8E%A8%E5%85%8D/%E9%80%9A%E7%9F%A5/")
        self.assertEqual(got, "../")

    def test_excluded_attachment_points_to_github_blob(self):
        got = self.resolve("实施办法.pdf",
                           "材化部资料/材化部推荐免试研究生/相关通知文件/README.md",
                           "%E8%B5%84%E6%96%99/%E6%8E%A8%E5%85%8D/%E9%80%9A%E7%9F%A5/")
        self.assertIsNotNone(got)
        self.assertTrue(got.startswith(
            "https://github.com/Example/Mini/blob/main/docs/%E6%9D%90%E5%8C%96%E9%83%A8"))
        self.assertTrue(got.endswith(".pdf"))

    def test_markdown_links_left_to_mkdocs(self):
        # .md 链接（含 query 的下载中心链接）交给 MkDocs 原生解析
        self.assertIsNone(self.resolve("下载中心.md?path=材化部课程/无机化学", "README.md", "./"))
        self.assertIsNone(self.resolve("../README.md", "材化部课程/无机化学/README.md", "x/"))

    def test_raw_html_markdown_link_resolved(self):
        got = links.resolve_relative_url(
            "提交指南.md", src_uri="README.md", page_url="./",
            files=self.files, config=self.config, raw_html=True,
        )
        self.assertEqual(got, "guide/")

    def test_external_anchor_absolute_untouched(self):
        self.assertIsNone(self.resolve("https://github.com/x/y", "README.md", "./"))
        self.assertIsNone(self.resolve("mailto:a@b.c", "README.md", "./"))
        self.assertIsNone(self.resolve("#课程速查表", "README.md", "./"))
        self.assertIsNone(self.resolve("/absolute/path", "README.md", "./"))


class TestRewriteHtmlLinks(unittest.TestCase):
    def test_raw_html_bare_dir_and_untouched(self):
        with tempfile.TemporaryDirectory() as d:
            docs = pathlib.Path(d) / "docs"
            (docs / "材化部课程" / "无机化学").mkdir(parents=True)
            (docs / "材化部课程" / "无机化学" / "README.md").write_text("# x\n", encoding="utf-8")
            f = _FakeFile(
                "材化部课程/无机化学/README.md",
                "%E6%9D%90%E5%8C%96%E9%83%A8%E8%AF%BE%E7%A8%8B/%E6%97%A0%E6%9C%BA%E5%8C%96%E5%AD%A6/",
            )
            files = _FakeFiles([_FakeFile("README.md", "./"), f])
            config = {"docs_dir": str(docs)}
            html = (
                '<a class="card" href="材化部课程/无机化学">卡片</a>'
                '<a href="https://example.com/a">外链</a>'
                '<a href="#sec">锚点</a>'
                '<img src="lib/logo.png">'
            )
            out = links.rewrite_html_links(html, src_uri="README.md", page_url="./",
                                           files=files, config=config)
            dec = unquote(out)
            self.assertIn('href="材化部课程/无机化学/"', dec)
            self.assertIn('href="https://example.com/a"', out)
            self.assertIn('href="#sec"', out)
            self.assertIn('src="lib/logo.png"', out)


class TestMiniSiteBuild(unittest.TestCase):
    """用最小 docs 目录真实跑一次 MkDocs 构建，校验 Markdown 与原始 HTML 的产物链接。"""

    def test_build_resolves_links_and_attachments(self):
        from mkdocs.commands.build import build
        from mkdocs.config import load_config

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            docs = root / "docs"
            (docs / "材化部课程" / "无机化学").mkdir(parents=True)
            (docs / "材化部学习" / "大三下学期").mkdir(parents=True)
            (docs / "材化部资料" / "材化部推荐免试研究生" / "相关通知文件").mkdir(parents=True)

            (docs / "README.md").write_text(
                "# 首页\n\n## 苏大材化课程\n\n"
                "- [无机化学](材化部课程/无机化学)\n"
                "- [推免](材化部学习/大三下学期/推荐免试攻读研究生.md)\n"
                "- <a class=\"card\" href=\"材化部课程/无机化学\">卡片</a>\n"
                "- <a class=\"cta\" href=\"提交指南.md\">指南</a>\n"
                "- [按需下载](下载中心.md?path=材化部课程/无机化学)\n",
                encoding="utf-8",
            )
            (docs / "材化部课程" / "无机化学" / "README.md").write_text(
                "# 无机化学\n\n"
                "- 返回[苏大材化课程总览](../..#苏大材化课程)\n"
                "- [按需勾选下载](../../下载中心.md?path=材化部课程/无机化学)\n"
                "- [补充或纠正资料](../../提交指南.md)\n",
                encoding="utf-8",
            )
            (docs / "材化部学习" / "大三下学期" / "推荐免试攻读研究生.md").write_text(
                "# 推免\n\n- [相关通知文件](../../材化部资料/材化部推荐免试研究生/相关通知文件)\n",
                encoding="utf-8",
            )
            (docs / "材化部资料" / "材化部推荐免试研究生" / "README.md").write_text(
                "# 推免资料\n", encoding="utf-8",
            )
            (docs / "材化部资料" / "材化部推荐免试研究生" / "相关通知文件" / "README.md").write_text(
                "# 相关通知文件\n\n- [实施办法](实施办法.pdf)\n",
                encoding="utf-8",
            )
            (docs / "材化部资料" / "材化部推荐免试研究生" / "相关通知文件" / "实施办法.pdf").write_bytes(
                b"%PDF-1.4 fake\n",
            )
            (docs / "下载中心.md").write_text("# 下载中心\n", encoding="utf-8")
            (docs / "提交指南.md").write_text("# 提交指南\n", encoding="utf-8")

            cfg_text = (
                "site_name: Mini\n"
                "site_url: https://example.github.io/mini/\n"
                "repo_url: https://github.com/Example/Mini\n"
                "edit_uri: edit/main/docs/\n"
                "docs_dir: docs\n"
                "site_dir: site\n"
                "use_directory_urls: true\n"
                "exclude_docs: |\n  *.pdf\n"
                "theme:\n  name: mkdocs\n"
                "hooks:\n  - %s\n" % HOOK_PATH.as_posix()
            )
            cfg_path = root / "mkdocs.yml"
            cfg_path.write_text(cfg_text, encoding="utf-8")

            config = load_config(str(cfg_path))
            build(config)

            site = root / "site"
            home = unquote((site / "index.html").read_text(encoding="utf-8"))
            self.assertIn('href="材化部课程/无机化学/"', home)
            self.assertIn('href="下载中心/?path=材化部课程/无机化学"', home)
            # 原始 HTML 的课程卡片与 .md 按钮也被规范为页面相对 URL
            self.assertIn('class="card" href="材化部课程/无机化学/"', home)
            self.assertIn('class="cta" href="提交指南/"', home)

            course = unquote((site / "材化部课程" / "无机化学" / "index.html").read_text(encoding="utf-8"))
            self.assertIn('href="../../#苏大材化课程"', course)
            self.assertIn('href="../../提交指南/"', course)
            self.assertIn('href="../../下载中心/?path=材化部课程/无机化学"', course)

            learn = unquote(
                (site / "材化部学习" / "大三下学期" / "推荐免试攻读研究生" / "index.html")
                .read_text(encoding="utf-8")
            )
            self.assertIn('href="../../../材化部资料/材化部推荐免试研究生/相关通知文件/"', learn)
            self.assertNotIn('href="../../材化部资料', learn)

            notice = unquote(
                (site / "材化部资料" / "材化部推荐免试研究生" / "相关通知文件" / "index.html")
                .read_text(encoding="utf-8")
            )
            self.assertIn(
                "https://github.com/Example/Mini/blob/main/docs/材化部资料/"
                "材化部推荐免试研究生/相关通知文件/实施办法.pdf",
                notice,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
