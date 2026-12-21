#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scripts/check_site.py 的独立测试（基于临时小样例，不依赖真实站点构建）。"""

import contextlib
import hashlib
import importlib.util
import io
import json
import pathlib
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_site.py"
_spec = importlib.util.spec_from_file_location("check_site", SCRIPT_PATH)
check_site = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_site)


class SiteCheckBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.site = pathlib.Path(self._tmp.name) / "site"
        self.site.mkdir()
        self.write_downloads([])

    def write(self, rel, text):
        path = self.site / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def write_downloads(self, items):
        records = []
        for item in items:
            if isinstance(item, dict):
                records.append(item)
            else:
                records.append({
                    "path": item,
                    "size": 1,
                    "url": "https://example.invalid/" + item,
                    "source": "https://example.invalid/src/" + item,
                })
        (self.site / "downloads.json").write_text(
            json.dumps({"files": records}, ensure_ascii=False), encoding="utf-8")

    def write_agent(self):
        """根据当前 downloads.json 写入最小合法 agent 索引。"""
        dl = json.loads((self.site / "downloads.json").read_text(encoding="utf-8"))
        ref = "0" * 40
        groups = {}
        for rec in dl["files"]:
            if isinstance(rec, dict) and isinstance(rec.get("path"), str):
                group = "/".join(rec["path"].split("/")[:2])
                groups.setdefault(group, []).append({
                    "path": rec["path"],
                    "size": rec.get("size", 0),
                    "oid": "git:" + "0" * 40,
                })
        agent = self.site / "agent"
        agent.mkdir(exist_ok=True)
        (agent / "version.json").write_text(
            json.dumps({"schema": 1, "ref": ref, "skill": "1.0.0"},
                       ensure_ascii=False), encoding="utf-8")
        catalog_groups = []
        for path in sorted(groups):
            index = hashlib.sha256(path.encode("utf-8")).hexdigest()[:16] + ".json"
            files = groups[path]
            (agent / index).write_text(
                json.dumps({"schema": 1, "ref": ref, "files": files},
                           ensure_ascii=False), encoding="utf-8")
            catalog_groups.append({
                "path": path,
                "index": index,
                "count": len(files),
                "size": sum(f["size"] for f in files),
            })
        (agent / "catalog.json").write_text(
            json.dumps({"schema": 1, "ref": ref, "groups": catalog_groups},
                       ensure_ascii=False), encoding="utf-8")

    def run_check(self, **kwargs):
        return check_site.check_site(self.site, **kwargs)


class TestLocalLinksAndFragments(SiteCheckBase):
    def test_valid_links_assets_and_fragments_pass(self):
        self.write_downloads(["材化部课程/无机化学/讲义.pdf"])
        self.write("lib/site.css", "")
        self.write("index.html", """
            <html><head><link rel="stylesheet" href="lib/site.css"></head><body>
            <h1 id="top">首页</h1><h2 id="苏大材化课程">课程</h2>
            <a href="#top">top</a>
            <a href="#%E8%8B%8F%E5%A4%A7%E6%9D%90%E5%8C%96%E8%AF%BE%E7%A8%8B">encoded</a>
            <a href="course/">course</a>
            <a href="course/#概述">course frag</a>
            <a href="downloads/?path=材化部课程/无机化学">dl</a>
            <a href="https://example.com/x">ext</a>
            <a href="mailto:a@example.com">mail</a>
            <a href="javascript:void(0)">js</a>
            <a href="//cdn.example.com/x.js">proto</a>
            <a href="#">empty</a>
            </body></html>
        """)
        self.write("course/index.html",
                   '<h2 id="概述">概述</h2><a href="../">home</a>'
                   '<a href="../index.html#top">top</a>')
        self.write("downloads/index.html", "<h1>下载中心</h1>")
        errors, stats = self.run_check()
        self.assertEqual(errors, [])
        self.assertEqual(stats["html_pages"], 3)
        self.assertGreaterEqual(stats["fragment_links"], 4)
        self.assertEqual(stats["download_files"], 1)
        self.assertEqual(stats["download_filters"], 1)

    def test_broken_local_link_and_directory_index_reported(self):
        self.write("index.html", '<a href="missing.html">x</a><a href="emptydir/">y</a>')
        (self.site / "emptydir").mkdir()
        errors, _ = self.run_check()
        self.assertEqual(len(errors), 2)
        self.assertTrue(any("missing.html" in e for e in errors))
        self.assertTrue(any("emptydir/" in e for e in errors))

    def test_broken_fragments_reported(self):
        self.write("index.html",
                   '<h1 id="a">A</h1><a href="#missing">1</a><a href="other/#nope">2</a>')
        self.write("other/index.html", '<h1 id="ok">ok</h1>')
        errors, _ = self.run_check()
        self.assertEqual(len(errors), 2)
        self.assertTrue(any("#missing" in e for e in errors))
        self.assertTrue(any("other/#nope" in e for e in errors))

    def test_missing_assets_and_path_escape_reported(self):
        self.write("index.html",
                   '<link rel="stylesheet" href="lib/none.css">'
                   '<script src="lib/none.js"></script>'
                   '<a href="../../outside.html">x</a>')
        errors, _ = self.run_check()
        self.assertEqual(len(errors), 3)
        self.assertTrue(any("lib/none.css" in e for e in errors))
        self.assertTrue(any("lib/none.js" in e for e in errors))
        self.assertTrue(any("越出站点目录" in e for e in errors))

    def test_missing_site_dir(self):
        errors, stats = check_site.check_site(self.site / "nope")
        self.assertTrue(errors)
        self.assertEqual(stats["html_pages"], 0)


class TestDownloadPrefilter(SiteCheckBase):
    def test_directory_prefix_match_and_boundary(self):
        self.write_downloads(["材化部课程/无机化学/a.pdf"])
        self.write("downloads/index.html", "<h1>下载中心</h1>")
        self.write("index.html", '<a href="downloads/?path=材化部课程/无机化学">dl</a>')
        errors, stats = self.run_check()
        self.assertEqual(errors, [])
        self.assertEqual(stats["download_filters"], 1)

        # 前缀必须按目录边界匹配，不能把「无机」当作「无机化学」的预筛
        self.write("index.html", '<a href="downloads/?path=材化部课程/无机">dl</a>')
        errors, _ = self.run_check()
        self.assertEqual(len(errors), 1)
        self.assertIn("材化部课程/无机", errors[0])

    def test_exact_file_and_percent_encoded_filter(self):
        self.write_downloads(["材化部课程/程序设计及应用（Python）/讲义.pdf"])
        self.write("downloads/index.html", "<h1>下载中心</h1>")
        encoded = ("%E6%9D%90%E5%8C%96%E9%83%A8%E8%AF%BE%E7%A8%8B/"
                   "%E7%A8%8B%E5%BA%8F%E8%AE%BE%E8%AE%A1%E5%8F%8A%E5%BA%94%E7%94%A8"
                   "%EF%BC%88Python%EF%BC%89")
        self.write("index.html", '<a href="downloads/?path=%s">dl</a>' % encoded)
        errors, stats = self.run_check()
        self.assertEqual(errors, [])
        self.assertEqual(stats["download_filters"], 1)

        # 与 download-center.js 一致：精确等于某个文件 path 也可命中
        self.write("index.html",
                   '<a href="downloads/?path=材化部课程/程序设计及应用（Python）/讲义.pdf">dl</a>')
        errors, _ = self.run_check()
        self.assertEqual(errors, [])

    def test_missing_and_empty_filter_reported(self):
        self.write_downloads(["材化部课程/无机化学/a.pdf"])
        self.write("downloads/index.html", "<h1>下载中心</h1>")
        self.write("index.html",
                   '<a href="downloads/?path=材化部课程/不存在">a</a>'
                   '<a href="downloads/?path=">b</a>')
        errors, stats = self.run_check()
        self.assertEqual(stats["download_filters"], 2)
        self.assertEqual(len(errors), 2)
        self.assertTrue(any("不存在" in e for e in errors))
        self.assertTrue(any("空的下载预筛" in e for e in errors))


class TestDownloadsJson(SiteCheckBase):
    def test_missing_downloads_json_reported(self):
        self.write("index.html", "<h1>首页</h1>")
        (self.site / "downloads.json").unlink()
        errors, stats = self.run_check()
        self.assertTrue(any("downloads.json" in e for e in errors))
        self.assertEqual(stats["download_files"], 0)

    def test_invalid_root_and_records_reported(self):
        self.write("index.html", "<h1>首页</h1>")
        (self.site / "downloads.json").write_text('{"files": "oops"}', encoding="utf-8")
        errors, _ = self.run_check()
        self.assertTrue(any("根结构" in e for e in errors))

        raw_records = [
            {"path": "材化部课程/a.pdf", "size": 1, "url": "https://u"},
            {"path": "材化部课程/b.pdf", "size": "1", "url": "https://u", "source": "https://s"},
            "not-a-dict",
        ]
        (self.site / "downloads.json").write_text(
            json.dumps({"files": raw_records}, ensure_ascii=False), encoding="utf-8")
        errors, stats = self.run_check()
        self.assertEqual(len(errors), 3)
        self.assertTrue(any("缺少字段" in e for e in errors))
        self.assertTrue(any("字段类型/取值无效" in e for e in errors))
        self.assertEqual(stats["download_files"], 0)


class TestSitePrefix(SiteCheckBase):
    def test_root_relative_urls_resolve_with_site_prefix_even_if_output_dir_is_site(self):
        self.assertEqual(self.site.name, "site")
        self.write_downloads(["材化部课程/无机化学/a.pdf"])
        self.write("lib/app.css", "")
        self.write("course/index.html", '<h1 id="c">课程</h1>')
        self.write("downloads/index.html", "<h1>下载中心</h1>")
        self.write("index.html",
                   '<h1 id="home">首页</h1>'
                   '<a href="/Full-Guide-of-CCCEMS-Soochow-University/">home</a>'
                   '<a href="/Full-Guide-of-CCCEMS-Soochow-University/index.html#home">home2</a>'
                   '<a href="/Full-Guide-of-CCCEMS-Soochow-University/course/">course</a>'
                   '<a href="/Full-Guide-of-CCCEMS-Soochow-University/course/#c">course frag</a>'
                   '<a href="/Full-Guide-of-CCCEMS-Soochow-University/./">dot</a>'
                   '<a href="/Full-Guide-of-CCCEMS-Soochow-University/lib/app.css">css</a>'
                   '<a href="/Full-Guide-of-CCCEMS-Soochow-University/downloads/?path=材化部课程/无机化学">dl</a>')
        errors, stats = self.run_check(base_path="/Full-Guide-of-CCCEMS-Soochow-University/")
        self.assertEqual(errors, [])
        self.assertEqual(stats["download_filters"], 1)

    def test_missing_prefixed_and_unprefixed_root_links_reported(self):
        self.write("index.html",
                   '<a href="/Full-Guide-of-CCCEMS-Soochow-University/nope/">1</a>'
                   '<a href="/assets/app.css">2</a>')
        errors, _ = self.run_check(base_path="/Full-Guide-of-CCCEMS-Soochow-University/")
        self.assertEqual(len(errors), 2)
        self.assertTrue(any("nope/" in e for e in errors))
        self.assertTrue(any("/assets/app.css" in e for e in errors))

    def test_base_path_from_mkdocs_site_url(self):
        cfg = pathlib.Path(self._tmp.name) / "mkdocs.yml"
        cfg.write_text(
            "site_name: x\nsite_url: https://wechsels.github.io/Full-Guide-of-CCCEMS-Soochow-University/\n",
            encoding="utf-8")
        self.assertEqual(
            check_site._base_path_from_config(cfg),
            "/Full-Guide-of-CCCEMS-Soochow-University/")
        cfg.write_text('site_name: x\nsite_url: "https://example.com/sub"\n', encoding="utf-8")
        self.assertEqual(check_site._base_path_from_config(cfg), "/sub/")
        cfg.write_text("site_name: x\nsite_url: https://example.com/\n", encoding="utf-8")
        self.assertEqual(check_site._base_path_from_config(cfg), "/")

    def test_cli_base_path_option(self):
        self.write("index.html", '<a href="/Full-Guide-of-CCCEMS-Soochow-University/./">home</a>')
        self.write_agent()
        summary = pathlib.Path(self._tmp.name) / "summary.md"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = check_site.main([
                str(self.site),
                "--base-path", "/Full-Guide-of-CCCEMS-Soochow-University/",
                "--summary-file", str(summary),
            ])
        self.assertEqual(code, 0)
        self.assertIn("错误：0", summary.read_text(encoding="utf-8"))


class TestCli(SiteCheckBase):
    def test_exit_code_and_summary_file(self):
        self.write_downloads(["材化部课程/无机化学/a.pdf"])
        self.write("downloads/index.html", "<h1>下载中心</h1>")
        self.write("index.html",
                   '<h1 id="top">首页</h1><a href="#top">top</a>'
                   '<a href="downloads/?path=材化部课程/无机化学">dl</a>')
        self.write_agent()
        summary = pathlib.Path(self._tmp.name) / "summary.md"

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = check_site.main(
                ["--site", str(self.site), "--summary-file", str(summary)])
        self.assertEqual(code, 0)
        text = summary.read_text(encoding="utf-8")
        self.assertIn("错误：0", text)
        self.assertIn("下载预筛 ?path=：1", text)

        # 兼容位置参数 SITE
        summary2 = pathlib.Path(self._tmp.name) / "summary2.md"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = check_site.main([str(self.site), "--summary-file", str(summary2)])
        self.assertEqual(code, 0)
        self.assertIn("错误：0", summary2.read_text(encoding="utf-8"))

        self.write("index.html", '<a href="missing.html">bad</a>')
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = check_site.main(
                ["--site", str(self.site), "--summary-file", str(summary)])
        self.assertEqual(code, 1)
        text = summary.read_text(encoding="utf-8")
        self.assertIn("missing.html", text)

    def test_cli_missing_agent_directory_reported(self):
        self.write("index.html", "<h1>首页</h1>")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = check_site.main(["--site", str(self.site)])
        self.assertEqual(code, 1)
        self.assertIn("缺少 site/agent 目录", buf.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
