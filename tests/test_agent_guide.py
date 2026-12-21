#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""guide.py 离线 CLI 测试：mock 固定 JSON，不联网。"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "skills" / "suda-cccems-guide" / "scripts"
SITE_DIR = ROOT / "site"
sys.dont_write_bytecode = True
with mock.patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import guide
    import transfer

REF = "a" * 40
GIT = "git:" + "1" * 40
LFS = "sha256:" + "2" * 64
I1 = "0123456789abcdef.json"
I2 = "fedcba9876543210.json"
I3 = "1111111111111111.json"
I4 = "2222222222222222.json"


def item(path, size=10, oid=GIT):
    return {"path": path, "size": size, "oid": oid}


def run_cli(*argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = guide.main(list(argv))
    return code, json.loads(buf.getvalue())


class Response:
    def __init__(self, data, url):
        self.data = data
        self.url = url
        self.headers = {"Content-Length": str(len(data))}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def geturl(self):
        return self.url

    def read(self, n=-1):
        if n < 0:
            return self.data
        return self.data[:n]


class GuideCliTest(unittest.TestCase):
    def setUp(self):
        self.routes = {}
        self.fetched = []
        self.downloads = []
        self.syncs = []
        self.redirect = None

        urlopen_patch = mock.patch.object(
            transfer,
            "_urlopen",
            side_effect=self._urlopen,
        )
        urlopen_patch.start()
        self.addCleanup(urlopen_patch.stop)

        download_patch = mock.patch.object(
            transfer,
            "download",
            side_effect=self._fake_transfer(self.downloads),
        )
        download_patch.start()
        self.addCleanup(download_patch.stop)

        sync_patch = mock.patch.object(
            transfer,
            "sync",
            side_effect=self._fake_transfer(self.syncs),
        )
        sync_patch.start()
        self.addCleanup(sync_patch.stop)

    def _fake_transfer(self, store):
        def fake(files, ref, dest, max_bytes, apply=False):
            store.append((files, ref, dest, max_bytes, apply))
            return {"applied": apply, "count": len(files)}

        return fake

    def _urlopen(self, request, timeout):
        url = request.full_url
        self.fetched.append(url)
        if url not in self.routes:
            raise OSError("unexpected url: " + url)
        final_url = (
            "https://evil.example/x" if url == self.redirect else url
        )
        return Response(self.routes[url], final_url)

    def put(self, rel, obj):
        self.routes[guide._site_url(rel)] = json.dumps(
            obj,
            ensure_ascii=False,
        ).encode("utf-8")

    def put_index(self, index, files, ref=REF, schema=1):
        self.put(
            "agent/" + index,
            {
                "schema": schema,
                "ref": ref,
                "files": files,
            },
        )

    def standard(self):
        phys = [
            item("材化部课程/物理化学/物化上期末/2024期末.pdf", 10),
            item("材化部课程/物理化学/物化上期末/答案.pdf", 20, LFS),
            item("材化部课程/物理化学/物化上期末/笔记.docx", 5),
            item(
                "材化部课程/物理化学/635物理化学考研资料/期末真题.pdf",
                30,
            ),
            item("材化部课程/物理化学/物化下期末/期末.pdf", 40),
        ]
        exp = [item("材化部课程/物理化学实验/期末.pdf", 7)]
        misc = [
            item("材化部资料/材化部选课/选课指南.pdf", 8),
            item("材化部资料/材化部选课/化学真题.pdf", 9),
        ]
        self.put(
            "agent/catalog.json",
            {
                "schema": 1,
                "ref": REF,
                "groups": [
                    {
                        "path": "材化部课程/物理化学",
                        "index": I1,
                        "count": 5,
                        "size": 105,
                    },
                    {
                        "path": "材化部课程/物理化学实验",
                        "index": I2,
                        "count": 1,
                        "size": 7,
                    },
                    {
                        "path": "材化部资料/材化部选课",
                        "index": I3,
                        "count": 2,
                        "size": 17,
                    },
                ],
            },
        )
        self.put_index(I1, phys)
        self.put_index(I2, exp)
        self.put_index(I3, misc)

    def test_search_alias_exclude_ext_limit_and_experiment(self):
        self.standard()
        code, out = run_cli(
            "search",
            "物化上",
            "期末",
            "--exclude",
            "考研",
            "--ext",
            "pdf",
            "--limit",
            "1",
        )
        self.assertEqual(code, 0)
        self.assertEqual(out["ref"], REF)
        self.assertEqual(
            (out["total"], out["count"], out["truncated"]),
            (2, 1, True),
        )
        first = out["files"][0]
        self.assertEqual(
            (first["path"], first["size"]),
            ("材化部课程/物理化学/物化上期末/2024期末.pdf", 10),
        )
        self.assertEqual(
            first["source"],
            transfer._make_url(first["path"], REF, GIT),
        )
        self.assertFalse(any(I2 in url for url in self.fetched))

        code, out = run_cli(
            "search",
            "物化上",
            "期末",
            "--exclude",
            "考研",
            "--ext",
            "pdf",
        )
        self.assertEqual(out["total"], 2)
        lfs = [
            row for row in out["files"] if row["path"].endswith("答案.pdf")
        ][0]
        self.assertTrue(
            lfs["source"].startswith(
                "https://media.githubusercontent.com/media/"
            )
        )

        code, out = run_cli("search", "物化", "期末", "--ext", "pdf")
        self.assertEqual(out["total"], 4)
        self.assertFalse(
            any("物理化学实验" in row["path"] for row in out["files"])
        )

        code, out = run_cli(
            "search",
            "物理化学",
            "期末",
            "--exclude",
            "考研",
            "--exclude",
            "答案",
            "--ext",
            "pdf",
            "--ext",
            "docx",
        )
        self.assertEqual(
            [row["path"] for row in out["files"]],
            [
                "材化部课程/物理化学/物化上期末/2024期末.pdf",
                "材化部课程/物理化学/物化上期末/笔记.docx",
                "材化部课程/物理化学/物化下期末/期末.pdf",
            ],
        )

    def test_cross_group_keyword_not_shortcut_by_shared_char(self):
        self.standard()
        code, out = run_cli("search", "化学真题")
        self.assertEqual(code, 0)
        self.assertEqual(
            [row["path"] for row in out["files"]],
            ["材化部资料/材化部选课/化学真题.pdf"],
        )
        self.assertTrue(any(url.endswith(I1) for url in self.fetched))
        self.assertTrue(any(url.endswith(I3) for url in self.fetched))

    def test_download_exact_path_and_missing_without_scanning_other_groups(self):
        self.standard()
        path = "材化部课程/物理化学/物化上期末/2024期末.pdf"
        with tempfile.TemporaryDirectory() as tmp:
            code, out = run_cli(
                "download",
                "--path",
                path,
                "--dest",
                tmp,
            )
            self.assertEqual(code, 0)
            self.assertEqual(
                (out["apply"], out["count"], out["max_bytes"]),
                (False, 1, 100 * 1024 * 1024),
            )
            self.assertEqual(
                [row["path"] for row in self.downloads[-1][0]],
                [path],
            )
            self.assertFalse(self.downloads[-1][4])

            self.fetched.clear()
            code, out = run_cli(
                "download",
                "--path",
                "材化部课程/物理化学/不存在.pdf",
                "--dest",
                tmp,
            )
            self.assertEqual(code, 1)
            self.assertIn("未找到精确路径", out["error"])
            self.assertFalse(any(url.endswith(I3) for url in self.fetched))
            self.assertEqual(len(self.downloads), 1)

            code, out = run_cli(
                "download",
                "--path",
                "../x.pdf",
                "--dest",
                tmp,
            )
            self.assertEqual(code, 1)

    def test_download_preview_apply_and_max_limit(self):
        self.standard()
        with tempfile.TemporaryDirectory() as tmp:
            base = (
                "download",
                "物化上",
                "期末",
                "--exclude",
                "考研",
                "--ext",
                "pdf",
                "--dest",
                tmp,
            )
            code, out = run_cli(*base)
            self.assertEqual(code, 0)
            self.assertEqual(
                (out["count"], out["total_size"], out["apply"]),
                (2, 30, False),
            )
            self.assertEqual(
                (self.downloads[-1][3], self.downloads[-1][4]),
                (100 * 1024 * 1024, False),
            )

            code, out = run_cli(*base, "--apply")
            self.assertEqual(code, 0)
            self.assertTrue(self.downloads[-1][4])

            before = len(self.downloads)
            code, out = run_cli(*base, "--max-mib", "0.00001")
            self.assertEqual((code, out["transfer"]), (0, None))
            self.assertIn("notice", out)
            self.assertEqual(len(self.downloads), before)

            code, out = run_cli(
                *base,
                "--max-mib",
                "0.00001",
                "--apply",
            )
            self.assertEqual(code, 1)
            self.assertIn("超过上限", out["error"])
            self.assertEqual(len(self.downloads), before)

    def test_sync_registered_paths_only_and_manifest_guard(self):
        self.standard()
        path = "材化部课程/物理化学/物化上期末/2024期末.pdf"
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / ".suda-cccems.json"
            manifest.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "files": {path: {"size": 10, "oid": GIT}},
                    }
                ),
                encoding="utf-8",
            )
            code, out = run_cli("sync", "--dest", tmp, "--apply")
            self.assertEqual(code, 0)
            self.assertEqual(
                (out["registered"], out["groups"]),
                (1, ["材化部课程/物理化学"]),
            )
            self.assertEqual(
                [row["path"] for row in self.syncs[-1][0]],
                [path],
            )
            self.assertTrue(self.syncs[-1][4])
            self.assertNotIn("笔记.docx", json.dumps(out, ensure_ascii=False))
            self.assertFalse(
                any(
                    url.endswith(I2) or url.endswith(I3)
                    for url in self.fetched
                )
            )

        with tempfile.TemporaryDirectory() as tmp:
            code, out = run_cli("sync", "--dest", tmp)
            self.assertEqual((code, self.syncs[-1][0]), (0, []))
            before = len(self.syncs)
            code, out = run_cli("sync", "--dest", tmp, "--apply")
            self.assertEqual(code, 1)
            self.assertIn("仅可预览", out["error"])
            self.assertEqual(len(self.syncs), before)

    def test_sync_prepares_dest_before_loading_state(self):
        self.standard()
        order = []

        def prepare(dest, create):
            order.append(("prepare", create))
            return True

        def load(dest):
            order.append(("load",))
            return {}, {
                "file": ".suda-cccems.json",
                "status": "ok",
                "error": None,
            }

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                transfer,
                "_prepare_dest",
                side_effect=prepare,
            ), mock.patch.object(
                transfer,
                "_load_state",
                side_effect=load,
            ):
                code, out = run_cli("sync", "--dest", tmp)
        self.assertEqual(code, 0)
        self.assertEqual(order, [("prepare", False), ("load",)])

    def test_docs_rank_clean_html_dates_home_and_limit(self):
        self.put(
            "search/search_index.json",
            {
                "docs": [
                    {
                        "title": "无关正文",
                        "location": "材化部资料/其他/",
                        "text": (
                            "2026-07-032026-07-03 <p>这里讲到 <b>选课</b> "
                            "与 &lt;i&gt;选课&lt;/i&gt;，但标题无关。</p>"
                        ),
                    },
                    {
                        "title": "选课指南",
                        "location": "材化部资料/材化部选课/",
                        "text": "选课流程说明。",
                    },
                    {
                        "title": "首页",
                        "location": "",
                        "text": "2026-07-022026-12-21 欢迎，<i>选课</i> 相关内容。",
                    },
                    {
                        "title": "路径命中",
                        "location": (
                            "%E6%9D%90%E5%8C%96%E9%83%A8%E5%AD%A6%E4%B9%A0/"
                            "%E5%A4%A7%E4%B8%80/%E9%80%89%E8%AF%BE/"
                        ),
                        "text": "说明。",
                    },
                ]
            },
        )
        code, out = run_cli("docs", "选课")
        self.assertEqual(code, 0)
        self.assertEqual(
            (out["total"], out["count"], out["truncated"]),
            (4, 4, False),
        )
        self.assertEqual(
            [row["title"] for row in out["results"][:2]],
            ["选课指南", "路径命中"],
        )
        for row in out["results"]:
            self.assertNotIn("<", row["excerpt"])
            self.assertNotIn(">", row["excerpt"])
            self.assertNotIn("2026-", row["excerpt"])
            self.assertTrue(row["url"].startswith(guide.SITE_URL))
        home = [
            row for row in out["results"] if row["title"] == "首页"
        ][0]
        self.assertEqual(home["url"], guide.SITE_URL)

        code, out = run_cli("docs", "选课", "--limit", "2")
        self.assertEqual(
            (out["total"], out["count"], out["truncated"]),
            (4, 2, True),
        )

    def test_exe_index_entries_are_excluded_but_safely_validated(self):
        exe1 = "材化部课程/计算机信息技术（计算思维）/字符雨.exe"
        exe2 = "材化部课程/计算机信息技术（计算思维）/打字游戏.exe"
        pdf = "材化部课程/计算机信息技术（计算思维）/说明.pdf"
        self.put(
            "agent/catalog.json",
            {
                "schema": 1,
                "ref": REF,
                "groups": [
                    {
                        "path": "材化部课程/计算机信息技术（计算思维）",
                        "index": I4,
                        "count": 3,
                        "size": 130,
                    }
                ],
            },
        )
        self.put_index(
            I4,
            [
                item(exe1, 50),
                item(exe2, 60),
                item(pdf, 20),
            ],
        )

        code, out = run_cli("search", "字符雨")
        self.assertEqual(code, 0)
        self.assertEqual(out["total"], 0)

        code, out = run_cli("search", "说明")
        self.assertEqual(code, 0)
        self.assertEqual([row["path"] for row in out["files"]], [pdf])

        for argv in (
            ("search", ".exe"),
            ("search", "exe"),
            ("search", "期末", "--ext", "exe"),
            ("search", "期末", "--ext", ".EXE"),
        ):
            code, out = run_cli(*argv)
            self.assertEqual(code, 1, argv)

        with tempfile.TemporaryDirectory() as tmp:
            code, out = run_cli(
                "download",
                "--path",
                exe1,
                "--dest",
                tmp,
            )
            self.assertEqual(code, 1)
            self.assertIn(".exe", out["error"])

        # 历史 .exe 也必须参与 count/size 与路径安全校验
        self.put(
            "agent/catalog.json",
            {
                "schema": 1,
                "ref": REF,
                "groups": [
                    {
                        "path": "材化部课程/计算机信息技术（计算思维）",
                        "index": I4,
                        "count": 2,
                        "size": 130,
                    }
                ],
            },
        )
        code, out = run_cli("search", "说明")
        self.assertEqual(code, 1)
        self.assertIn("count/size", out["error"])

        self.put(
            "agent/catalog.json",
            {
                "schema": 1,
                "ref": REF,
                "groups": [
                    {
                        "path": "材化部课程/计算机信息技术（计算思维）",
                        "index": I4,
                        "count": 1,
                        "size": 15,
                    }
                ],
            },
        )
        self.put_index(
            I4,
            [item("材化部课程/计算机信息技术（计算思维）/../逃逸.exe", 15)],
        )
        code, out = run_cli("search", "说明")
        self.assertEqual(code, 1)

        self.put_index(I4, [item(exe1, 15, oid="md5:abc")])
        code, out = run_cli("search", "说明")
        self.assertEqual(code, 1)

    def test_strict_schema_ref_group_count_and_redirect_validation(self):
        self.standard()
        catalog = json.loads(
            self.routes[guide._site_url("agent/catalog.json")].decode("utf-8")
        )
        catalog["schema"] = True
        self.put("agent/catalog.json", catalog)
        code, out = run_cli("search", "物化上", "期末")
        self.assertEqual(code, 1)
        self.assertIn("schema", out["error"])

        self.standard()
        self.put_index(
            I1,
            [item("材化部课程/物理化学/物化上期末/2024期末.pdf", 10)],
            ref="b" * 40,
        )
        code, out = run_cli("search", "物化上", "期末")
        self.assertEqual(code, 1)
        self.assertIn("ref", out["error"])

        self.standard()
        self.put_index(
            I1,
            [item("材化部课程/物理化学/物化上期末/2024期末.pdf", 10)],
            schema=True,
        )
        code, out = run_cli("search", "物化上", "期末")
        self.assertEqual(code, 1)
        self.assertIn("schema", out["error"])

        self.standard()
        self.put_index(
            I1,
            [item("材化部课程/物理化学/物化上期末/2024期末.pdf", 10)],
        )
        code, out = run_cli("search", "物化上", "期末")
        self.assertEqual(code, 1)
        self.assertIn("count/size", out["error"])

        self.standard()
        self.put_index(
            I1,
            [item("材化部课程/物理化学实验/错组.pdf", 10)],
        )
        code, out = run_cli("search", "物化上", "期末")
        self.assertEqual(code, 1)
        self.assertIn("所属分组", out["error"])

        self.standard()
        self.redirect = guide._site_url("agent/catalog.json")
        code, out = run_cli("search", "物化上", "期末")
        self.assertEqual(code, 1)
        self.assertIn("重定向", out["error"])
        self.redirect = None

        self.put(
            "search/search_index.json",
            {
                "docs": [
                    {
                        "title": "选课",
                        "location": "https://evil.example/x",
                        "text": "选课",
                    }
                ]
            },
        )
        code, out = run_cli("docs", "选课")
        self.assertEqual(code, 1)

        self.put(
            "search/search_index.json",
            {
                "docs": [
                    {
                        "title": "选课",
                        "location": "%2e%2e/secret/",
                        "text": "选课",
                    }
                ]
            },
        )
        code, out = run_cli("docs", "选课")
        self.assertEqual(code, 1)


@unittest.skipUnless(
    (SITE_DIR / "agent" / "catalog.json").is_file(),
    "本地 site 构建产物不存在",
)
class RealSiteIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.fetched = []

        def fake_fetch_json(url, limit, label):
            if not url.startswith(guide.SITE_URL):
                raise ValueError("bad url")
            rel = url[len(guide.SITE_URL):]
            path = SITE_DIR / rel
            if not path.is_file():
                raise OSError("missing " + rel)
            data = path.read_bytes()
            if len(data) > limit:
                raise ValueError("too large")
            self.fetched.append(rel)
            return json.loads(data.decode("utf-8"))

        patcher = mock.patch.object(
            guide,
            "_fetch_json",
            side_effect=fake_fetch_json,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_full_site_search_exe_exclusion_and_course_priority(self):
        # 从下载清单计算预期结果，避免把资料数量、年份和文件名写死。
        records = json.loads((SITE_DIR / "downloads.json").read_bytes())["files"]
        expected = sorted(
            row["path"] for row in records
            if "期末" in row["path"] and not row["path"].lower().endswith(".exe")
        )
        code, out = run_cli("search", "期末", "--limit", "20")
        self.assertEqual(code, 0)
        self.assertEqual(out["total"], len(expected))
        self.assertEqual([row["path"] for row in out["files"]], expected[:20])
        self.assertEqual(out["truncated"], len(expected) > 20)

        self.fetched.clear()
        code, out = run_cli("search", "无化", "--limit", "100")
        self.assertEqual(code, 0)
        self.assertGreater(out["total"], 0)
        self.assertTrue(
            all(
                row["path"].startswith("材化部课程/无机化学/")
                for row in out["files"]
            )
        )
        self.assertFalse(
            any("中级无机化学" in row["path"] for row in out["files"])
        )
        indexes = [
            rel
            for rel in self.fetched
            if rel.startswith("agent/") and rel != "agent/catalog.json"
        ]
        self.assertEqual(len(indexes), 1)

        code, out = run_cli("docs", "选课")
        self.assertEqual(code, 0)
        self.assertGreater(out["total"], 0)
        for row in out["results"]:
            self.assertNotRegex(row["excerpt"], r"^(\d{4}-\d\d-\d\d){2}")
            self.assertTrue(row["url"].startswith(guide.SITE_URL))


if __name__ == "__main__":
    unittest.main()
