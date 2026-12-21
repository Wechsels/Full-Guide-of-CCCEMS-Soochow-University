#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""苏州大学材化部指南资料的安全下载 / 同步核心（仅标准库）。

download(files, ref, dest, max_bytes, apply=False)
sync(files, ref, dest, max_bytes, apply=False)
files 每项 {"path": 相对 docs 的中文 POSIX 路径, "size": int,
"oid": "git:<40位小写blob SHA1>" 或 "sha256:<64位小写LFS SHA256>"}。
ref 为 40 位小写 Git 提交，max_bytes 为本次总字节上限；预览只读不联网，
apply=True 才写入 dest。.suda-cccems.json 只记录成功项；损坏时 apply 报错且不覆盖
原记录。返回可 JSON 序列化字典；错误抛 ValueError / OSError。
"""

import contextlib
import hashlib
import http.client
import json
import os
import re
import stat
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO_OWNER = "Wechsels"
REPO_NAME = "Full-Guide-of-CCCEMS-Soochow-University"
STATE_NAME, STATE_VERSION, STATE_MAX_BYTES = ".suda-cccems.json", 1, 8 * 1024 * 1024
TIMEOUT, CHUNK_SIZE = 30, 256 * 1024
LFS_POINTER_HEADER = b"version https://git-lfs.github.com/spec/v1"
_LFS_HEAD = len(LFS_POINTER_HEADER)
CATEGORY_DIRS = ("材化部课程", "材化部学习", "材化部书籍", "材化部资料")
# 与 hooks/downloads.py 的 DOWNLOADABLE_EXTENSIONS 对齐，但移除 .exe
ALLOWED_EXTENSIONS = frozenset(
    ".pdf .doc .docx .dotx .ppt .pptx .xls .xlsx .rtf .psd .ai .tif .tiff "
    ".png .jpg .jpeg .gif .svg .webp .bmp .ico "
    ".zip .rar .7z .tar .gz .z01 .z02 .z03 "
    ".mp3 .m4a .wav .flac .mp4 .wmv .avi .mkv .mov .txt".split()
)
_WINDOWS_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL"} | {"COM%d" % i for i in range(1, 10)} | {"LPT%d" % i for i in range(1, 10)}
)
_REF_RE = re.compile(r"[0-9a-f]{40}")
_GIT_RE = re.compile(r"git:[0-9a-f]{40}")
_SHA_RE = re.compile(r"sha256:[0-9a-f]{64}")


def _is_valid_size(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_valid_oid(oid):
    return isinstance(oid, str) and bool(_GIT_RE.fullmatch(oid) or _SHA_RE.fullmatch(oid))


def _stat_is_link(st):
    """符号链接或 Windows 重解析点（含目录联接 junction）。"""
    return stat.S_ISLNK(st.st_mode) or bool(
        getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def _split_safe_path(path):
    """校验四类资料目录下的相对 POSIX 路径，返回路径段；不合规抛 ValueError。"""
    if not isinstance(path, str) or not path or any(ord(c) < 32 or ord(c) == 127 for c in path):
        raise ValueError("路径为空或含控制字符: %r" % (path,))
    if path.startswith("/") or "\\" in path or ":" in path:
        raise ValueError("非法相对路径: %r" % path)
    parts = path.split("/")
    if len(parts) < 2 or parts[0] not in CATEGORY_DIRS:
        raise ValueError("路径必须位于四类资料目录下: %r" % path)
    for seg in parts:
        if seg in ("", ".", "..") or seg.startswith("."):
            raise ValueError("路径含越界或隐藏段: %r" % path)
        if (
            seg[0] == " "
            or seg[-1] in " ."
            or any(ch in '<>"|?*' for ch in seg)
            or seg.split(".", 1)[0].rstrip(" ").upper() in _WINDOWS_RESERVED
        ):
            raise ValueError("路径含 Windows 不安全名: %r" % path)
    if os.path.splitext(parts[-1])[1].lower() not in ALLOWED_EXTENSIONS:
        raise ValueError("不允许的附件后缀: %r" % path)
    return parts


def _parse_items(files, records=None):
    """download 全量校验；sync 仅校验清单已登记路径，忽略未登记 .exe 等。"""
    items, seen = [], set()
    for raw in files:
        if not isinstance(raw, dict):
            raise ValueError("files 每项必须是对象")
        path = raw.get("path")
        if not isinstance(path, str):
            raise ValueError("files 中 path 必须是字符串: %r" % (path,))
        if records is not None:
            if path not in records:
                continue
        elif "path" not in raw or "size" not in raw or "oid" not in raw:
            raise ValueError("files 每项必须包含 path/size/oid")
        key = os.path.normcase(path)
        if key in seen:
            raise ValueError("files 中路径重复或大小写冲突: %r" % path)
        parts = _split_safe_path(path)
        size, oid = raw.get("size"), raw.get("oid")
        if not _is_valid_size(size) or not _is_valid_oid(oid):
            raise ValueError("size/oid 无效: %r" % path)
        seen.add(key)
        items.append({"path": path, "size": size, "oid": oid, "parts": parts})
    return items


def _dir_status(path, create):
    """返回 dir / missing / unsafe / conflict；create=True 时尝试创建缺失目录。"""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        if not create:
            return "missing"
        try:
            os.mkdir(path)
        except FileExistsError:
            pass
        st = os.lstat(path)
    if _stat_is_link(st):
        return "unsafe"
    return "dir" if stat.S_ISDIR(st.st_mode) else "conflict"


def _prepare_dest(dest, create):
    """检查/创建目标目录，任一路径组件为链接或非目录即拒绝。返回是否存在。"""
    dest = Path(os.path.abspath(os.fspath(dest)))
    if not dest.parts:
        return False
    cur = Path(dest.parts[0])
    for part in dest.parts[1:]:
        cur = cur / part
        status = _dir_status(cur, create)
        if status == "missing":
            return False
        if status == "unsafe":
            raise OSError("目标路径包含符号链接或联接: %s" % cur)
        if status == "conflict":
            raise OSError("目标路径不是目录: %s" % cur)
    return True


def _probe_target(dest, parts, create_parents=False):
    """探测目标：返回 (missing|file|unsafe|conflict, 目标路径, 文件大小)。"""
    cur = dest
    for seg in parts[:-1]:
        cur = cur / seg
        status = _dir_status(cur, create_parents)
        if status != "dir":
            return status, None, None
    target = cur / parts[-1]
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        return "missing", target, None
    if _stat_is_link(st):
        return "unsafe", target, None
    if not stat.S_ISREG(st.st_mode):
        return "conflict", target, None
    return "file", target, st.st_size


def _open_binary_read(path):
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    return os.fdopen(os.open(path, flags), "rb")


def _make_hasher(oid, size):
    if oid.startswith("git:"):
        return hashlib.sha1(b"blob %d\x00" % size), oid[4:]
    return hashlib.sha256(), oid[len("sha256:") :]


def _local_matches(path, current_size, size, oid):
    """校验本地普通文件；链接、读失败、内容不符或 LFS 指针文本均视为不匹配。"""
    if current_size != size:
        return False
    hasher, expected = _make_hasher(oid, size)
    total, head = 0, b""
    try:
        with _open_binary_read(path) as fh:
            while chunk := fh.read(CHUNK_SIZE):
                total += len(chunk)
                if total > size:
                    return False
                if len(head) < _LFS_HEAD:
                    head += chunk[: _LFS_HEAD - len(head)]
                hasher.update(chunk)
    except OSError:
        return False
    return total == size and hasher.hexdigest() == expected and not head.startswith(LFS_POINTER_HEADER)


def _state_info(status="missing", error=None):
    return {"file": STATE_NAME, "status": status, "error": error}


def _load_state(dest):
    """读取本地记录，返回 (records, state_info)；链接/非普通文件抛 OSError。"""
    state_path = dest / STATE_NAME
    try:
        st = os.lstat(state_path)
    except FileNotFoundError:
        return {}, _state_info()
    if _stat_is_link(st) or not stat.S_ISREG(st.st_mode):
        raise OSError("本地记录文件不安全（符号链接/联接或非普通文件）: %s" % state_path)
    try:
        with _open_binary_read(state_path) as fh:
            data = fh.read(STATE_MAX_BYTES + 1)
    except FileNotFoundError:
        return {}, _state_info()
    if len(data) > STATE_MAX_BYTES:
        return {}, _state_info("corrupt", "本地记录文件过大，已忽略")
    try:
        obj = json.loads(data.decode("utf-8"))
        if (
            not isinstance(obj, dict)
            or set(obj) != {"version", "files"}
            or type(obj.get("version")) is not int
            or obj["version"] != STATE_VERSION
            or not isinstance(obj["files"], dict)
        ):
            raise ValueError("记录结构不符")
        records, seen = {}, set()
        for path, meta in obj["files"].items():
            if not isinstance(path, str) or not isinstance(meta, dict) or set(meta) != {"size", "oid"}:
                raise ValueError("记录条目无效")
            _split_safe_path(path)
            size, oid = meta["size"], meta["oid"]
            if not _is_valid_size(size) or not _is_valid_oid(oid):
                raise ValueError("记录元数据无效")
            key = os.path.normcase(path)
            if key in seen:
                raise ValueError("记录路径冲突")
            seen.add(key)
            records[path] = {"size": size, "oid": oid}
        return records, _state_info("ok")
    except (UnicodeDecodeError, ValueError, TypeError, RecursionError) as exc:
        return {}, _state_info("corrupt", "本地记录损坏或不可信，已忽略: %s" % exc)


def _save_state(dest, records):
    state_path = dest / STATE_NAME
    payload = {
        "version": STATE_VERSION,
        "files": {path: {"size": rec["size"], "oid": rec["oid"]} for path, rec in sorted(records.items())},
    }
    data = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    fd, tmp = tempfile.mkstemp(prefix=".suda-cccems-", suffix=".tmp", dir=dest)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            st = os.lstat(state_path)
        except FileNotFoundError:
            st = None
        if st is not None and (_stat_is_link(st) or not stat.S_ISREG(st.st_mode)):
            raise OSError("本地记录文件不安全，拒绝写入: %s" % state_path)
        os.replace(tmp, state_path)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def _make_url(path, ref, oid):
    encoded = "/".join(urllib.parse.quote(seg, safe="") for seg in path.split("/"))
    host = (
        "https://media.githubusercontent.com/media"
        if oid.startswith("sha256:")
        else "https://raw.githubusercontent.com"
    )
    return "%s/%s/%s/%s/docs/%s" % (host, REPO_OWNER, REPO_NAME, ref, encoded)


def _checked_url(path, ref, oid):
    """只允许固定仓库、固定提交的 raw / LFS media HTTPS 地址。"""
    url = _make_url(path, ref, oid)
    parts, lfs = urllib.parse.urlsplit(url), oid.startswith("sha256:")
    host = "media.githubusercontent.com" if lfs else "raw.githubusercontent.com"
    prefix = "%s%s/%s/%s/docs/" % ("/media/" if lfs else "/", REPO_OWNER, REPO_NAME, ref)
    if (
        parts.scheme != "https"
        or parts.hostname != host
        or parts.port is not None
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
        or not parts.path.startswith(prefix)
    ):
        raise ValueError("拒绝非固定仓库 HTTPS 下载地址: %s" % url)
    return url


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise OSError("拒绝不可信 HTTP 重定向（状态码 %s）" % code)


_OPENER = urllib.request.build_opener(_NoRedirect(), urllib.request.HTTPSHandler())


def _urlopen(request, timeout):
    return _OPENER.open(request, timeout=timeout)


def _fetch_into(url, fh, size, oid):
    request = urllib.request.Request(
        url,
        method="GET",
        headers={"User-Agent": "suda-cccems-guide-transfer/1.0", "Accept-Encoding": "identity"},
    )
    try:
        resp = _urlopen(request, TIMEOUT)
    except urllib.error.HTTPError as exc:
        raise OSError("下载失败 HTTP %s: %s" % (exc.code, url)) from exc
    except (urllib.error.URLError, OSError) as exc:
        raise OSError("下载失败: %s" % getattr(exc, "reason", exc)) from exc
    with resp:
        if resp.status != 200:
            raise OSError("下载响应状态异常: %s" % resp.status)
        cl, enc = resp.headers.get("Content-Length"), resp.headers.get("Content-Encoding")
        if cl is not None:
            try:
                length = int(cl)
            except (TypeError, ValueError):
                raise OSError("响应 Content-Length 无效") from None
            if length != size:
                raise OSError("响应大小与清单不符: 预期 %d，声明 %d" % (size, length))
        if enc and enc.strip().lower() != "identity":
            raise OSError("拒绝压缩编码响应: %s" % enc)
        hasher, expected = _make_hasher(oid, size)
        total, head = 0, b""
        while True:
            try:
                chunk = resp.read(CHUNK_SIZE)
            except (OSError, http.client.HTTPException) as exc:
                raise OSError("下载中断: %s" % exc) from exc
            if not chunk:
                break
            total += len(chunk)
            if total > size:
                raise OSError("响应超过预期大小: %s" % url)
            if len(head) < _LFS_HEAD:
                head += chunk[: _LFS_HEAD - len(head)]
            fh.write(chunk)
            hasher.update(chunk)
        if head.startswith(LFS_POINTER_HEADER):
            raise OSError("拒绝交付 LFS 指针文本: %s" % url)
        if total != size:
            raise OSError("下载不完整: 预期 %d 字节，实际 %d 字节" % (size, total))
        if hasher.hexdigest() != expected:
            raise OSError("内容校验失败: %s" % url)


@contextlib.contextmanager
def _downloaded_temp(url, parent, size, oid):
    fd, tmp = tempfile.mkstemp(prefix=".suda-cccems-", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            _fetch_into(url, fh, size, oid)
            fh.flush()
            os.fsync(fh.fileno())
        yield tmp
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def _decide(item, rec, dest, create_parents=False):
    """统一动作判定：计划、传输前和原子替换前复用同一规则。"""
    status, target, local_size = _probe_target(dest, item["parts"], create_parents)
    if status == "unsafe":
        return "unsafe_path", target, "目标路径含符号链接、联接或不安全组件"
    if status == "conflict":
        return "conflict", target, "目标位置被目录或特殊文件占用"
    if status == "missing":
        return "download", target, "local_missing" if rec else "new"
    if rec is None:
        return "skip_unregistered_exists", target, "存在未登记同名文件，未覆盖"
    same = rec["size"] == item["size"] and rec["oid"] == item["oid"]
    if _local_matches(target, local_size, rec["size"], rec["oid"]):
        return ("up_to_date", target, "verified") if same else ("update", target, "remote_changed")
    if not same and _local_matches(target, local_size, item["size"], item["oid"]):
        return "up_to_date", target, "local_already_matches"
    return "skip_local_modified", target, "本地文件与登记记录不一致，未覆盖"


def _plan_items(mode, items, records, dest):
    plans, seen = [], set()
    for item in items:
        rec = records.get(item["path"])
        if mode != "download" and rec is None:
            continue
        action, _, reason = _decide(item, rec, dest)
        adopt = (
            action == "up_to_date"
            and rec is not None
            and (rec["size"] != item["size"] or rec["oid"] != item["oid"])
        )
        out = {
            "path": item["path"],
            "action": action,
            "size": item["size"],
            "oid": item["oid"],
            "reason": reason,
        }
        plans.append({"item": item, "old": rec, "action": action, "out": out, "adopt": adopt})
        seen.add(item["path"])
    if mode == "sync":
        for path in sorted(set(records) - seen):
            rec = records[path]
            item = {"path": path, "size": rec["size"], "oid": rec["oid"], "parts": _split_safe_path(path)}
            out = {
                "path": path,
                "action": "remote_deleted",
                "size": rec["size"],
                "oid": rec["oid"],
                "reason": "远端已删除，仅报告不删除本地",
            }
            plans.append({"item": item, "old": rec, "action": "remote_deleted", "out": out, "adopt": False})
    return plans


def _execute_plan(plans, records, dest, ref):
    downloaded, state_written = 0, False
    if any(
        p["action"] in ("download", "update") or (p["action"] == "up_to_date" and p["adopt"]) for p in plans
    ):
        _prepare_dest(dest, True)
    for p in plans:
        action, item, rec, out = p["action"], p["item"], p["old"], p["out"]
        if action == "up_to_date" and p["adopt"]:
            records[item["path"]] = {"size": item["size"], "oid": item["oid"]}
            _save_state(dest, records)
            state_written = True
            continue
        if action not in ("download", "update"):
            continue
        pre, target, reason = _decide(item, rec, dest, create_parents=True)
        if pre != action:
            out["action"], out["reason"] = pre, reason
            continue
        url = _checked_url(item["path"], ref, item["oid"])
        with _downloaded_temp(url, str(target.parent), item["size"], item["oid"]) as tmp:
            post, target2, reason2 = _decide(item, rec, dest)
            if post != action:
                out["action"], out["reason"] = post, reason2
                continue
            os.replace(tmp, target2)
        records[item["path"]] = {"size": item["size"], "oid": item["oid"]}
        _save_state(dest, records)
        state_written = True
        downloaded += item["size"]
    return downloaded, state_written


def _build_result(mode, applied, ref, dest, state_info, plans, max_bytes, downloaded, state_written):
    items = [p["out"] for p in plans]
    summary = {}
    for out in items:
        summary[out["action"]] = summary.get(out["action"], 0) + 1
    summary["total"] = len(items)
    planned = sum(o["size"] for o in items if o["action"] in ("download", "update"))
    return {
        "mode": mode,
        "applied": bool(applied),
        "ref": ref,
        "dest": str(dest),
        "state": dict(state_info, written=bool(state_written)),
        "bytes": {"limit": max_bytes, "planned": planned, "downloaded": downloaded},
        "summary": summary,
        "items": items,
    }


def _run(mode, files, ref, dest, max_bytes, apply):
    if not isinstance(apply, bool):
        raise ValueError("apply 必须是布尔值")
    if not isinstance(ref, str) or not _REF_RE.fullmatch(ref):
        raise ValueError("ref 必须是 40 位小写 Git 提交 SHA")
    if not _is_valid_size(max_bytes):
        raise ValueError("max_bytes 必须是非负整数")
    if not isinstance(files, (list, tuple)):
        raise ValueError("files 必须是列表")
    try:
        raw_dest = os.fspath(dest)
    except TypeError:
        raise ValueError("dest 必须是路径") from None
    if not isinstance(raw_dest, str) or not raw_dest or "\x00" in raw_dest:
        raise ValueError("dest 路径无效")
    dest_path = Path(os.path.abspath(raw_dest))
    if _prepare_dest(dest_path, create=False):
        records, state_info = _load_state(dest_path)
    else:
        records, state_info = {}, _state_info()
    if apply and state_info["status"] == "corrupt":
        raise ValueError("本地记录 %s 损坏或不可信，请先修复或移除后再 apply" % STATE_NAME)
    items = _parse_items(files, None if mode == "download" else records)
    plans = _plan_items(mode, items, records, dest_path)
    planned = sum(p["item"]["size"] for p in plans if p["action"] in ("download", "update"))
    if planned > max_bytes:
        raise ValueError("本次需传输 %d 字节，超过上限 %d 字节" % (planned, max_bytes))
    downloaded, state_written = 0, False
    if apply:
        downloaded, state_written = _execute_plan(plans, records, dest_path, ref)
    return _build_result(mode, apply, ref, dest_path, state_info, plans, max_bytes, downloaded, state_written)


def download(files, ref, dest, max_bytes, apply=False):
    """按清单下载所选文件；默认仅预览，apply=True 才写入 dest。"""
    return _run("download", files, ref, dest, max_bytes, apply)


def sync(files, ref, dest, max_bytes, apply=False):
    """只处理清单已登记的路径；完整 files 用于发现更新与远端删除。"""
    return _run("sync", files, ref, dest, max_bytes, apply)
