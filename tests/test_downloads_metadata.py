# -*- coding: utf-8 -*-
"""downloads.json 扩展元数据、duplicateOf 精确标记、虚拟附件索引页与冒烟脚本的测试。"""
import importlib.util
import io
import json
import pathlib
import tempfile
import unittest
import contextlib
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


downloads = _load("hooks/downloads.py", "downloads_meta")
check_site = _load("scripts/check_site.py", "check_site_meta")
smoke_site = _load("scripts/smoke_site.py", "smoke_site_mod")


class TestMetadataRules(unittest.TestCase):
    def test_kind_and_risk_and_year_and_answer(self):
        cases = [
            ("材化部课程/无机化学/2023期末试卷.pdf", "试卷真题", 2023, True),  # 含「期末」与下方答案测试分开
            ("材化部课程/无机化学/课堂讲义课件.pptx", "课件", None, False),
            ("材化部课程/x/期末考试答案及解析.doc", "试卷真题", None, True),
            ("材化部课程/计算机信息技术/打字游戏.exe", "压缩/安装包", None, False),
            ("材化部课程/有机化学/课件资料.zip", "压缩/安装包", None, False),
            ("材化部书籍/自然科学类/物理化学/物化第五版.pdf", "教材参考", None, False),
        ]
        self.assertEqual(downloads.infer_kind(cases[0][0]), "试卷真题")
        self.assertEqual(downloads.infer_year("材化部课程/无机化学/2023期末试卷.pdf"), 2023)
        self.assertIsNone(downloads.infer_year("材化部课程/无机化学/无机化学（二）.pdf"))
        self.assertTrue(downloads.ANSWER_RE.search("期末试卷参考答案.pdf"))
        self.assertFalse(downloads.ANSWER_RE.search("普通笔记.pdf"))
        for path, kind, _, _ in cases:
            self.assertEqual(downloads.infer_kind(path), kind, path)
        self.assertEqual(downloads.infer_risk("a/b/c.exe"), "exe")
        self.assertEqual(downloads.infer_risk("a/b/c.z01"), "archive")
        self.assertIsNone(downloads.infer_risk("a/b/c.pdf"))

    def test_enrich_preserves_four_core_fields_and_marks_source_status(self):
        src = [{"path": "材化部课程/无机化学/a.exe", "size": 123,
                "url": "https://raw.githubusercontent.com/o/r/main/docs/a.exe",
                "source": "https://github.com/o/r/blob/main/docs/a.exe"}]
        out = downloads.enrich_download_records(src)
        self.assertEqual(set(src[0].keys()), {"path", "size", "url", "source"}, "入参不被修改")
        self.assertFalse(out[0]["lfs"])
        self.assertEqual(out[0]["risk"], "exe")
        self.assertEqual(out[0]["sourceStatus"], "unverified")

    def test_lfs_flag_matches_media_url(self):
        recs = [{"path": "材化部课程/x/a.pdf", "size": 1000,
                 "url": "https://media.githubusercontent.com/media/o/r/main/docs/a.pdf",
                 "source": "https://github.com/o/r/blob/main/docs/a.pdf"}]
        out = downloads.enrich_download_records(recs)
        self.assertTrue(out[0]["lfs"])


class TestDuplicateAndVirtualIndex(unittest.TestCase):
    def test_duplicate_of_by_oid_canonical_shortest(self):
        with tempfile.TemporaryDirectory() as d:
            ad = pathlib.Path(d) / "agent"
            ad.mkdir()
            (ad / "s1.json").write_text(json.dumps({"files": [
                {"path": "材化部课程/a/长一点的副本名字.pdf", "size": 10, "oid": "git:" + "1" * 40},
                {"path": "材化部课程/a/x.pdf", "size": 10, "oid": "git:" + "1" * 40},
                {"path": "材化部书籍/b/同名但不同内容.pdf", "size": 10, "oid": "git:" + "2" * 40},
            ]}), encoding="utf-8")
            catalog = {"groups": [{"index": "s1.json"}]}
            recs = [
                {"path": "材化部课程/a/长一点的副本名字.pdf", "size": 10},
                {"path": "材化部课程/a/x.pdf", "size": 10},
                {"path": "材化部书籍/b/同名但不同内容.pdf", "size": 10},
            ]
            marked = downloads.mark_duplicate_records(recs, d, catalog)
            by_p = {r["path"]: r for r in marked}
            self.assertEqual(by_p["材化部课程/a/长一点的副本名字.pdf"]["duplicateOf"], "材化部课程/a/x.pdf")
            self.assertNotIn("duplicateOf", by_p["材化部课程/a/x.pdf"])
            self.assertNotIn("duplicateOf", by_p["材化部书籍/b/同名但不同内容.pdf"])

    def test_virtual_markdown_structure(self):
        recs = [
            {"path": "材化部课程/无机化学/上/2023期末卷.pdf", "size": 1048576,
             "source": "https://github.com/o/r/blob/main/docs/a.pdf"},
            {"path": "材化部课程/无机化学/上/2024期末卷.pdf", "size": 1048576,
             "source": "https://github.com/o/r/blob/main/docs/b.pdf"},
        ]
        md = downloads.render_attachment_index_markdown("材化部课程", "课程资料附件索引", recs)
        self.assertIn("# 课程资料附件索引", md)
        self.assertIn('<details markdown="1"><summary>展开 2 个文件</summary>', md)
        self.assertIn("2023期末卷.pdf", md)
        self.assertIn("下载中心.md?path=", md)


class TestSmokeScript(unittest.TestCase):
    def test_smoke_ok_against_fake_server(self):
        pages = {
            "": '<html><body class="home-title">共 62 门课程</body></html>'.encode("utf-8"),
            "%E4%B8%8B%E8%BD%BD%E4%B8%AD%E5%BF%83/": b'<div id="dc-app"></div><script src="download-center.js"></script>',
            "downloads.json": json.dumps({"files": [
                {"path": "材化部课程/a/%d.pdf" % i, "size": 1,
                 "url": "https://example.com/raw/%d" % i,
                 "source": "https://example.com/source/%d" % i}
                for i in range(2)
            ]}).encode("utf-8"),
            "%E6%9D%90%E5%8C%96%E9%83%A8%E8%AF%BE%E7%A8%8B/%E6%97%A0%E6%9C%BA%E5%8C%96%E5%AD%A6/": b"ok",
            "%E6%8F%90%E4%BA%A4%E6%8C%87%E5%8D%97/": b"ok",
            "%E9%99%84%E4%BB%B6%E7%B4%A2%E5%BC%95-%E8%AF%BE%E7%A8%8B/": b"ok",
        }
        def fake_urlopen(req, timeout=20):
            url = req.full_url.replace("http://smoke.local/", "")
            if url in pages:
                class R(io.BytesIO):
                    status = 200
                    def __enter__(self): return self
                    def __exit__(self, *a): self.close()
                return R(pages[url])
            raise RuntimeError("404 " + url)

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(smoke_site.run_smoke("http://smoke.local/", retries=1, interval=0))

    def test_smoke_fails_on_missing_dc_app(self):
        with mock.patch.object(smoke_site, "_fetch", side_effect=OSError("connection refused")), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(smoke_site.run_smoke("http://smoke.local/", retries=2, interval=0))

    def test_smoke_checks_every_download_record(self):
        pages = {
            "": '<html><body class="home-title">共 1 门课程</body></html>'.encode("utf-8"),
            "%E4%B8%8B%E8%BD%BD%E4%B8%AD%E5%BF%83/": b'<div id="dc-app"></div><script src="download-center.js"></script>',
            "downloads.json": json.dumps({"files": [
                {"path": "材化部课程/a.pdf", "size": 1,
                 "url": "https://example.com/raw/a",
                 "source": "https://example.com/source/a"},
                {"path": "材化部课程/b.pdf", "size": 1,
                 "url": "https://example.com/raw/b"},
            ]}).encode("utf-8"),
            "%E6%9D%90%E5%8C%96%E9%83%A8%E8%AF%BE%E7%A8%8B/%E6%97%A0%E6%9C%BA%E5%8C%96%E5%AD%A6/": b"ok",
            "%E6%8F%90%E4%BA%A4%E6%8C%87%E5%8D%97/": b"ok",
            "%E9%99%84%E4%BB%B6%E7%B4%A2%E5%BC%95-%E8%AF%BE%E7%A8%8B/": b"ok",
        }

        def fake_urlopen(req, timeout=20):
            url = req.full_url.replace("http://smoke.local/", "")
            if url in pages:
                class R(io.BytesIO):
                    status = 200
                    def __enter__(self): return self
                    def __exit__(self, *a): self.close()
                return R(pages[url])
            raise RuntimeError("404 " + url)

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(smoke_site.run_smoke("http://smoke.local/", retries=1, interval=0))


if __name__ == "__main__":
    unittest.main()
