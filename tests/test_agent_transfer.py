#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""transfer.py 的离线安全测试（不联网）。"""

import hashlib
import importlib.util
import json
import os
import subprocess
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "agent_transfer_under_test", REPO_ROOT / "skills" / "suda-cccems-guide" / "scripts" / "transfer.py"
)
transfer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(transfer)
REF = "0123456789abcdef0123456789abcdef01234567"
PATH_GIT = "材化部课程/物理化学/笔记 #1 100% & (a+b)[1].pdf"
PATH_LFS, PATH_C = "材化部资料/数据集/资料包.zip", "材化部书籍/参考书/公式.pdf"


def git_oid(data):
    return "git:" + hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


def sha_oid(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def entry(path, data, lfs=False):
    return {"path": path, "size": len(data), "oid": sha_oid(data) if lfs else git_oid(data)}


def url_for(item, ref=REF):
    return transfer._make_url(item["path"], ref, item["oid"])


class FakeResponse:
    def __init__(self, body, status=200, headers=None, fail_at=None):
        self.body, self.status, self.headers = body, status, dict(headers or {})
        self.fail_at, self.pos, self.closed = fail_at, 0, False

    def read(self, n=-1):
        if self.fail_at is not None and self.pos >= self.fail_at:
            raise OSError("模拟下载中断")
        end = len(self.body) if n is None or n < 0 else min(len(self.body), self.pos + n)
        if self.fail_at is not None:
            end = min(end, self.fail_at)
        chunk = self.body[self.pos : end]
        self.pos = end
        return chunk

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class FakeServer:
    def __init__(self, routes=None):
        self.routes, self.urls, self.timeouts = dict(routes or {}), [], []

    def __call__(self, request, timeout):
        url = request.full_url
        self.urls.append(url)
        self.timeouts.append(timeout)
        if url not in self.routes:
            raise AssertionError("未模拟下载地址: " + url)
        route = self.routes[url]
        if callable(route):
            route = route()
        if isinstance(route, BaseException):
            raise route
        return route if isinstance(route, FakeResponse) else FakeResponse(route)


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "dest"

    def start_server(self, routes=None):
        server = FakeServer(routes)
        patcher = mock.patch.object(transfer, "_urlopen", side_effect=server)
        patcher.start()
        self.addCleanup(patcher.stop)
        return server

    def actions(self, result):
        return {item["path"]: item["action"] for item in result["items"]}

    def read_state(self, dest):
        return json.loads((dest / transfer.STATE_NAME).read_text(encoding="utf-8"))

    def leftovers(self):
        if not self.dest.exists():
            return []
        return [p for p in self.dest.rglob("*") if p.name.startswith(".suda-cccems-")]

    def make_dir_link(self, link, target):
        target.mkdir(parents=True, exist_ok=True)
        link.parent.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            proc = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link), str(target)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            if proc.returncode != 0:
                self.skipTest("当前环境无法创建 Windows 目录联接")
        else:
            os.symlink(target, link, target_is_directory=True)


class ValidationTests(Base):
    def test_bad_arguments_and_unsafe_paths(self):
        item = entry(PATH_GIT, b"hello")
        calls = [
            lambda: transfer.download([item], REF.upper(), self.dest, 10),
            lambda: transfer.download([item], "abc123", self.dest, 10),
            lambda: transfer.download([item], REF, self.dest, -1),
            lambda: transfer.download([item], REF, self.dest, True),
            lambda: transfer.download([item], REF, self.dest, 10, apply="yes"),
            lambda: transfer.download({"path": PATH_GIT}, REF, self.dest, 10),
            lambda: transfer.download([{"path": PATH_GIT, "size": 5}], REF, self.dest, 10),
            lambda: transfer.download(
                [{"path": PATH_GIT, "size": 5, "oid": "git:" + "A" * 40}], REF, self.dest, 10
            ),
            lambda: transfer.download(
                [{"path": PATH_GIT, "size": 5, "oid": "sha256:" + "A" * 64}], REF, self.dest, 10
            ),
            lambda: transfer.download(
                [{"path": PATH_GIT, "size": True, "oid": git_oid(b"hello")}], REF, self.dest, 10
            ),
            lambda: transfer.download([{"path": [], "size": 1, "oid": git_oid(b"x")}], REF, self.dest, 10),
            lambda: transfer.sync([{"path": [], "size": 1, "oid": git_oid(b"x")}], REF, self.dest, 10),
            lambda: transfer.download([item, dict(item)], REF, self.dest, 10),
        ]
        for call in calls:
            with self.assertRaises(ValueError):
                call()
        bad_paths = [
            "",
            "../evil.pdf",
            "材化部课程/../../evil.pdf",
            "/abs.pdf",
            "材化部课程//x.pdf",
            "材化部课程/./x.pdf",
            "材化部课程\\x.pdf",
            "C:/x.pdf",
            "其他/x.pdf",
            "材化部课程",
            "材化部课程/x.pdf:ads",
            "材化部课程/x.pdf::$DATA",
            "材化部课程/CON.pdf",
            "材化部课程/con.txt",
            "材化部课程/NUL",
            "材化部课程/COM1.tar.gz",
            "材化部课程/x.pdf ",
            "材化部课程/x.pdf.",
            "材化部课程/x\x00.pdf",
            "材化部课程/x\ny.pdf",
            ".suda-cccems.json",
            "材化部课程/a?.pdf",
            "材化部课程/a<b.pdf",
            "材化部课程/.hidden.pdf",
            "材化部课程/malware.exe",
            "材化部课程/MALWARE.BAT",
            "材化部课程/run.ps1",
            "材化部课程/x.js",
            "材化部课程/x.py",
            "材化部课程/x.docm",
            "材化部课程/",
        ]
        for path in bad_paths:
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    transfer.download([{"path": path, "size": 1, "oid": git_oid(b"x")}], REF, self.dest, 10)
        self.assertFalse(self.dest.exists())

    def test_fixed_urls_special_chars_and_redirect_refusal(self):
        f1, f2 = entry(PATH_GIT, b"raw"), entry(PATH_LFS, b"lfs", lfs=True)
        url1, url2 = (
            transfer._make_url(PATH_GIT, REF, f1["oid"]),
            transfer._make_url(PATH_LFS, REF, f2["oid"]),
        )
        self.assertTrue(
            url1.startswith(
                "https://raw.githubusercontent.com/Wechsels/Full-Guide-of-CCCEMS-Soochow-University/%s/docs/"
                % REF
            )
        )
        self.assertTrue(
            url2.startswith(
                "https://media.githubusercontent.com/media/Wechsels/Full-Guide-of-CCCEMS-Soochow-University/%s/docs/"
                % REF
            )
        )
        for enc in (
            "%E6%9D%90%E5%8C%96%E9%83%A8%E8%AF%BE%E7%A8%8B",
            "%20",
            "%23",
            "%25",
            "%26",
            "%2B",
            "%5B",
            "%5D",
        ):
            self.assertIn(enc, url1)
        self.assertEqual(transfer._checked_url(PATH_GIT, REF, f1["oid"]), url1)
        self.assertEqual(transfer._checked_url(PATH_LFS, REF, f2["oid"]), url2)
        with self.assertRaises(OSError):
            transfer._NoRedirect().redirect_request(None, None, 302, "Found", {}, "https://evil.example/x")
        self.assertFalse(
            any(type(h) is urllib.request.HTTPRedirectHandler for h in transfer._OPENER.handlers)
        )


class DownloadTests(Base):
    def test_preview_apply_verify_and_up_to_date(self):
        data1, data2 = b"%PDF-1.4 git blob", b"\x00\x01lfs payload"
        f1, f2 = entry(PATH_GIT, data1), entry(PATH_LFS, data2, lfs=True)
        files = [f1, f2]
        server = self.start_server(
            {
                url_for(f1): FakeResponse(data1, headers={"Content-Length": str(len(data1))}),
                url_for(f2): data2,
            }
        )
        preview = transfer.download(files, REF, self.dest, 100)
        self.assertFalse(self.dest.exists())
        self.assertEqual(server.urls, [])
        self.assertEqual(self.actions(preview), {PATH_GIT: "download", PATH_LFS: "download"})
        self.assertEqual(
            (preview["bytes"]["planned"], preview["bytes"]["downloaded"]), (len(data1) + len(data2), 0)
        )
        result = transfer.download(files, REF, self.dest, len(data1) + len(data2), apply=True)
        self.assertEqual(server.urls, [url_for(f1), url_for(f2)])
        self.assertEqual(server.timeouts, [transfer.TIMEOUT, transfer.TIMEOUT])
        self.assertEqual((self.dest / PATH_GIT).read_bytes(), data1)
        self.assertEqual((self.dest / PATH_LFS).read_bytes(), data2)
        self.assertEqual(result["bytes"]["downloaded"], len(data1) + len(data2))
        self.assertTrue(result["state"]["written"])
        self.assertEqual(
            self.read_state(self.dest)["files"],
            {
                PATH_GIT: {"size": len(data1), "oid": f1["oid"]},
                PATH_LFS: {"size": len(data2), "oid": f2["oid"]},
            },
        )
        self.assertEqual(self.leftovers(), [])
        json.dumps(result, ensure_ascii=False)
        before = (self.dest / transfer.STATE_NAME).read_bytes()
        result2 = transfer.download(files, REF, self.dest, 0, apply=True)
        self.assertEqual(result2["summary"]["up_to_date"], 2)
        self.assertEqual(server.urls, [url_for(f1), url_for(f2)])
        self.assertFalse(result2["state"]["written"])
        self.assertEqual((self.dest / transfer.STATE_NAME).read_bytes(), before)

    def test_verification_failures_and_lfs_pointer_leave_no_partial_file(self):
        good = b"expected-content"
        item = entry(PATH_GIT, good)
        pointer = transfer.LFS_POINTER_HEADER + b"\noid sha256:" + b"a" * 64 + b"\nsize 2\n"
        pointer_item = entry(PATH_LFS, pointer, lfs=True)
        cases = [
            ("oid-mismatch", PATH_GIT, item, FakeResponse(b"X" * len(good))),
            ("too-long", PATH_GIT, item, FakeResponse(good + b"extra")),
            ("too-short", PATH_GIT, item, FakeResponse(good[:-2])),
            (
                "bad-length",
                PATH_GIT,
                item,
                FakeResponse(good, headers={"Content-Length": str(len(good) + 1)}),
            ),
            ("http-error", PATH_GIT, item, FakeResponse(good, status=500)),
            ("lfs-pointer", PATH_LFS, pointer_item, FakeResponse(pointer)),
        ]
        for name, path, it, response in cases:
            with self.subTest(case=name):
                dest = self.root / ("dest-" + name)
                server = self.start_server({url_for(it): response})
                with self.assertRaises(OSError):
                    transfer.download([it], REF, dest, 1000, apply=True)
                self.assertFalse((dest / path).exists())
                self.assertEqual(server.urls, [url_for(it)])
                self.assertEqual([p for p in dest.rglob("*") if p.name.startswith(".suda-cccems-")], [])
                state = dest / transfer.STATE_NAME
                if state.exists():
                    self.assertEqual(json.loads(state.read_text(encoding="utf-8"))["files"], {})

    def test_max_bytes_limit(self):
        data1, data2 = b"12345", b"1234567"
        files = [entry(PATH_GIT, data1), entry(PATH_C, data2)]
        server = self.start_server({url_for(files[0]): data1, url_for(files[1]): data2})
        with self.assertRaises(ValueError):
            transfer.download(files, REF, self.dest, len(data1) + len(data2) - 1, apply=True)
        self.assertFalse(self.dest.exists())
        self.assertEqual(server.urls, [])
        transfer.download(files, REF, self.dest, len(data1) + len(data2), apply=True)
        ok = transfer.sync(files, REF, self.dest, 0, apply=True)
        self.assertEqual((ok["summary"]["up_to_date"], ok["bytes"]["downloaded"]), (2, 0))

    def test_unregistered_and_local_modified_never_overwritten(self):
        local_data, remote_data = b"local user file", b"remote version"
        item = entry(PATH_GIT, remote_data)
        target = self.dest / PATH_GIT
        target.parent.mkdir(parents=True)
        target.write_bytes(local_data)
        server = self.start_server()
        result = transfer.download([item], REF, self.dest, 100, apply=True)
        self.assertEqual(self.actions(result), {PATH_GIT: "skip_unregistered_exists"})
        self.assertEqual(target.read_bytes(), local_data)
        self.assertFalse((self.dest / transfer.STATE_NAME).exists())
        sync_result = transfer.sync([item], REF, self.dest, 100, apply=True)
        self.assertEqual((self.actions(sync_result), target.read_bytes(), server.urls), ({}, local_data, []))

        old_data, modified, new_data = b"AAAA", b"BBBB", b"CCCC"
        old_item, new_item = entry(PATH_GIT, old_data), entry(PATH_GIT, new_data)
        dest2 = self.root / "dest2"
        server2 = self.start_server({url_for(old_item): old_data})
        transfer.download([old_item], REF, dest2, 100, apply=True)
        (dest2 / PATH_GIT).write_bytes(modified)
        server2.urls.clear()
        for call in (
            lambda: transfer.sync([new_item], REF, dest2, 100),
            lambda: transfer.sync([new_item], REF, dest2, 100, apply=True),
            lambda: transfer.download([new_item], REF, dest2, 100, apply=True),
        ):
            self.assertEqual(self.actions(call()), {PATH_GIT: "skip_local_modified"})
            self.assertEqual((dest2 / PATH_GIT).read_bytes(), modified)
        self.assertEqual(server2.urls, [])
        self.assertEqual(
            self.read_state(dest2)["files"], {PATH_GIT: {"size": len(old_data), "oid": old_item["oid"]}}
        )

    def test_interrupted_update_and_partial_success(self):
        size = 700 * 1024
        old_data, new_data = b"A" * size, b"B" * size
        old_item, new_item = entry(PATH_GIT, old_data), entry(PATH_GIT, new_data)
        server = self.start_server({url_for(old_item): old_data})
        transfer.download([old_item], REF, self.dest, size, apply=True)
        old_state = (self.dest / transfer.STATE_NAME).read_bytes()
        server.urls.clear()
        server.routes.clear()
        server.routes[url_for(new_item)] = FakeResponse(new_data, fail_at=300 * 1024)
        with self.assertRaises(OSError):
            transfer.sync([new_item], REF, self.dest, size, apply=True)
        self.assertEqual((self.dest / PATH_GIT).read_bytes(), old_data)
        self.assertEqual((self.dest / transfer.STATE_NAME).read_bytes(), old_state)
        self.assertEqual(self.leftovers(), [])

        good, bad = b"good-content", b"bad-content!"
        f1, f2 = entry(PATH_C, good), entry(PATH_LFS, bad, lfs=True)
        dest2 = self.root / "partial"
        server2 = self.start_server({url_for(f1): good, url_for(f2): b"X" * len(bad)})
        with self.assertRaises(OSError):
            transfer.download([f1, f2], REF, dest2, 100, apply=True)
        self.assertEqual(server2.urls, [url_for(f1), url_for(f2)])
        self.assertEqual((dest2 / PATH_C).read_bytes(), good)
        self.assertFalse((dest2 / PATH_LFS).exists())
        self.assertEqual(self.read_state(dest2)["files"], {PATH_C: {"size": len(good), "oid": f1["oid"]}})

    def test_sync_same_size_update_delete_new_exe_and_restore(self):
        a_data, b_data, b2_data, c_data = b"alpha", b"bbbbbb", b"BBBBBB", b"gamma-c"
        path_a, path_b, path_d = (
            "材化部课程/物理化学/a.pdf",
            "材化部课程/物理化学/b.pdf",
            "材化部资料/新资料/新文件.zip",
        )
        a, b, c = entry(path_a, a_data), entry(path_b, b_data), entry(PATH_C, c_data, lfs=True)
        b2, d = entry(path_b, b2_data), entry(path_d, b"delta-new", lfs=True)
        exe = entry("材化部课程/物理化学/工具.exe", b"X")
        server = self.start_server({url_for(a): a_data, url_for(b): b_data, url_for(c): c_data})
        transfer.download([a, b, c], REF, self.dest, 100, apply=True)
        server.urls.clear()
        server.routes.clear()
        server.routes[url_for(b2)] = b2_data
        remote = [a, b2, d, exe]
        preview = transfer.sync(remote, REF, self.dest, 100)
        self.assertEqual(
            self.actions(preview), {path_a: "up_to_date", path_b: "update", PATH_C: "remote_deleted"}
        )
        self.assertEqual(
            (preview["bytes"]["planned"], server.urls, (self.dest / path_b).read_bytes()),
            (len(b2_data), [], b_data),
        )
        applied = transfer.sync(remote, REF, self.dest, len(b2_data), apply=True)
        self.assertEqual(self.actions(applied), self.actions(preview))
        self.assertEqual(applied["bytes"]["downloaded"], len(b2_data))
        self.assertEqual(server.urls, [url_for(b2)])
        self.assertEqual((self.dest / path_b).read_bytes(), b2_data)
        self.assertEqual((self.dest / PATH_C).read_bytes(), c_data)
        self.assertFalse((self.dest / path_d).exists())
        self.assertFalse((self.dest / exe["path"]).exists())
        state_files = self.read_state(self.dest)["files"]
        self.assertEqual(state_files[path_b], {"size": len(b2_data), "oid": b2["oid"]})
        self.assertTrue({path_a, PATH_C} <= set(state_files))
        self.assertNotIn(path_d, state_files)
        self.assertEqual(self.leftovers(), [])
        (self.dest / path_a).unlink()
        server.routes[url_for(a)] = a_data
        restored = transfer.sync(remote, REF, self.dest, len(a_data), apply=True)
        self.assertEqual(
            (self.actions(restored)[path_a], (self.dest / path_a).read_bytes()), ("download", a_data)
        )

    def test_local_already_matches_target_adopted(self):
        old_item, new_item = entry(PATH_GIT, b"old-version"), entry(PATH_GIT, b"new-version")
        self.start_server({url_for(old_item): b"old-version"})
        transfer.download([old_item], REF, self.dest, 100, apply=True)
        (self.dest / PATH_GIT).write_bytes(b"new-version")
        server = self.start_server()
        result = transfer.sync([new_item], REF, self.dest, 100, apply=True)
        self.assertEqual((self.actions(result), server.urls), ({PATH_GIT: "up_to_date"}, []))
        self.assertEqual(
            self.read_state(self.dest)["files"],
            {PATH_GIT: {"size": len(b"new-version"), "oid": new_item["oid"]}},
        )


class FilesystemSafetyTests(Base):
    def test_links_and_conflicts_rejected(self):
        self.dest.mkdir(parents=True)
        outside = self.root / "outside"
        self.make_dir_link(self.dest / "材化部课程", outside)
        item = entry("材化部课程/evil.pdf", b"evil")
        server = self.start_server()
        result = transfer.download([item], REF, self.dest, 100, apply=True)
        self.assertEqual(self.actions(result), {"材化部课程/evil.pdf": "unsafe_path"})
        self.assertFalse((outside / "evil.pdf").exists())
        self.assertEqual(server.urls, [])

        dest2, outside2 = self.root / "dest2", self.root / "outside2"
        (dest2 / "材化部课程").mkdir(parents=True)
        outside2.mkdir()
        self.make_dir_link(dest2 / "材化部课程/x.pdf", outside2)
        result2 = transfer.download([entry("材化部课程/x.pdf", b"c")], REF, dest2, 100, apply=True)
        self.assertEqual(
            (self.actions(result2), list(outside2.iterdir())), ({"材化部课程/x.pdf": "unsafe_path"}, [])
        )

        dest3 = self.root / "dest3"
        (dest3 / PATH_GIT).mkdir(parents=True)
        result3 = transfer.download([entry(PATH_GIT, b"content")], REF, dest3, 100, apply=True)
        self.assertEqual((self.actions(result3), (dest3 / PATH_GIT).is_dir()), ({PATH_GIT: "conflict"}, True))

        state_link_dest, victim_dir = self.root / "state-link", self.root / "victim-dir"
        state_link_dest.mkdir()
        victim_dir.mkdir()
        victim = victim_dir / "victim.json"
        victim.write_text('{"version":1,"files":{}}', encoding="utf-8")
        self.make_dir_link(state_link_dest / transfer.STATE_NAME, victim_dir)
        with self.assertRaises(OSError):
            transfer.download([entry(PATH_GIT, b"c")], REF, state_link_dest, 100, apply=True)
        self.assertEqual(victim.read_text(encoding="utf-8"), '{"version":1,"files":{}}')
        self.assertFalse((state_link_dest / PATH_GIT).exists())

    def test_prepare_dest_relative_checks_first_component(self):
        work, outside = self.root / "work", self.root / "outside"
        work.mkdir()
        outside.mkdir()
        self.make_dir_link(work / "linked", outside)
        old_cwd = Path.cwd()
        os.chdir(work)
        try:
            with self.assertRaises(OSError):
                transfer._prepare_dest(Path("linked/sub"), False)
            self.assertFalse(transfer._prepare_dest(Path("fresh"), False))
            self.assertTrue(transfer._prepare_dest(Path("fresh"), True))
        finally:
            os.chdir(old_cwd)

    def test_corrupt_state_blocks_apply_and_preserves_original(self):
        local_data = b"local-untracked"
        target = self.dest / "材化部课程/a.pdf"
        target.parent.mkdir(parents=True)
        target.write_bytes(local_data)
        state_path = self.dest / transfer.STATE_NAME
        state_path.write_text("{not valid json", encoding="utf-8")
        item = entry("材化部课程/a.pdf", b"remote-a")
        server = self.start_server()
        preview = transfer.sync([item], REF, self.dest, 100)
        self.assertEqual((preview["state"]["status"], self.actions(preview)), ("corrupt", {}))
        self.assertEqual((state_path.read_text(encoding="utf-8"), server.urls), ("{not valid json", []))
        with self.assertRaises(ValueError):
            transfer.sync([item], REF, self.dest, 100, apply=True)
        with self.assertRaises(ValueError):
            transfer.download([item], REF, self.dest, 100, apply=True)
        self.assertEqual(
            (state_path.read_text(encoding="utf-8"), target.read_bytes(), server.urls, self.leftovers()),
            ("{not valid json", local_data, [], []),
        )

    def test_tampered_state_entries_are_untrusted(self):
        tampered = [
            {"version": 1, "files": {"../outside.pdf": {"size": 1, "oid": git_oid(b"x")}}},
            {"version": 1, "files": {"材化部课程/a.pdf": {"size": "1", "oid": "git:bad"}}},
            {"version": 1, "files": {"材化部课程/malware.exe": {"size": 1, "oid": git_oid(b"x")}}},
            {"version": 2, "files": {}},
        ]
        for index, state in enumerate(tampered):
            with self.subTest(case=index):
                dest = self.root / ("tampered-%d" % index)
                target = dest / "材化部课程/a.pdf"
                target.parent.mkdir(parents=True)
                target.write_bytes(b"local")
                state_path = dest / transfer.STATE_NAME
                state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
                original = state_path.read_bytes()
                item = entry("材化部课程/a.pdf", b"remote")
                server = self.start_server()
                preview = transfer.sync([item], REF, dest, 100)
                self.assertEqual((preview["state"]["status"], target.read_bytes()), ("corrupt", b"local"))
                with self.assertRaises(ValueError):
                    transfer.sync([item], REF, dest, 100, apply=True)
                self.assertEqual(
                    (state_path.read_bytes(), target.read_bytes(), server.urls), (original, b"local", [])
                )
                self.assertFalse((self.root / "outside.pdf").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
