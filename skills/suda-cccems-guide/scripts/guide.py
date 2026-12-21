#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""苏大材化指南本地 CLI：search / download / sync / docs（仅标准库）。"""

import argparse
import html
import json
import math
import re
import urllib.request
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

import transfer

SITE_URL = "https://wechsels.github.io/Full-Guide-of-CCCEMS-Soochow-University/"
LIMITS = {
    "catalog": 1 << 20,
    "index": 8 << 20,
    "docs": 16 << 20,
}
TIMEOUT = 15.0
DEFAULT_LIMIT = 20
DEFAULT_MAX_MIB = 100.0

_INDEX_RE = re.compile(r"^[0-9a-f]{16}\.json$")
_EXT_RE = re.compile(r"^\.[a-z0-9][a-z0-9._+-]{0,15}$")
_TAG_RE = re.compile(r"<[^>]*>")
_DATE_STAMP_RE = re.compile(r"^\s*(?:\d{4}-\d{2}-\d{2}\s*){2}")

# 精简简称词典：全称由 catalog 分组名动态匹配。
ALIASES = {
    "物化上": ("物理化学", "上"),
    "物化下": ("物理化学", "下"),
    "物化": ("物理化学", ""),
    "物化实验": ("物理化学实验", ""),
    "有化": ("有机化学", ""),
    "有化实验": ("有机化学实验", ""),
    "无化": ("无机化学", ""),
    "无化实验": ("无机化学实验", ""),
    "分化": ("分析化学", ""),
    "分化实验": ("分析化学实验", ""),
    "高化": ("高分子化学", ""),
    "结化": ("结构化学", ""),
    "仪分": ("仪器分析", ""),
    "普物": ("普通物理", ""),
    "高数": ("高等数学", ""),
}


def _terms(values):
    return [str(value).strip() for value in values or [] if str(value).strip()]


def _reject_exe_request(term):
    low = term.casefold()
    if low == "exe" or ".exe" in low:
        raise ValueError("不允许请求 .exe 文件")


def _spec(term):
    raw = term.strip()
    if not raw:
        raise ValueError("关键词不能为空")
    _reject_exe_request(raw)
    hit = ALIASES.get(raw)
    if not hit:
        return {"course": raw, "variants": (raw,)}
    course, suffix = hit
    variants = [raw, course + suffix]
    if suffix:
        variants += [course + "（" + suffix + "）", course + "(" + suffix + ")"]
    return {"course": course, "variants": tuple(dict.fromkeys(variants))}


def _exts(values):
    out = set()
    for value in values or []:
        for part in str(value).split(","):
            part = part.strip().lower()
            if not part:
                continue
            if not part.startswith("."):
                part = "." + part
            if part == ".exe":
                raise ValueError("不允许请求 .exe 文件")
            if not _EXT_RE.fullmatch(part):
                raise ValueError(f"无效的扩展名: {value!r}")
            out.add(part)
    return out


def _limit(value):
    limit = int(value)
    if limit < 0:
        raise ValueError("--limit 不能为负数")
    return limit


def _max_bytes(value):
    try:
        mib = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("--max-mib 必须是数字") from exc
    if not math.isfinite(mib) or mib <= 0:
        raise ValueError("--max-mib 必须大于 0")
    size = int(mib * 1024 * 1024)
    if size <= 0:
        raise ValueError("--max-mib 太小")
    return size


def _site_url(rel):
    return SITE_URL.rstrip("/") + "/" + rel


def _ref(value):
    if not isinstance(value, str) or not transfer._REF_RE.fullmatch(value):
        raise ValueError("ref 必须是 40 位小写 git SHA")
    return value


def _require_schema_one(obj, label):
    if (
        not isinstance(obj, dict)
        or type(obj.get("schema")) is not int
        or obj.get("schema") != 1
    ):
        raise ValueError(f"{label}: schema 必须为整数 1")


def _safe_parts(path, label="路径"):
    try:
        return transfer._split_safe_path(path)
    except ValueError as exc:
        raise ValueError(f"{label}: {exc}") from exc


def _validate_group_path(path, label="catalog 分组"):
    if not isinstance(path, str):
        raise ValueError(f"{label}: 必须是字符串")
    try:
        parts = transfer._split_safe_path(path + "/x.pdf")
    except ValueError as exc:
        raise ValueError(f"{label}: {exc}") from exc
    return "/".join(parts[:-1])


def _validate_index_path(path):
    """校验所有索引路径；历史 .exe 通过同规则路径校验后标记为排除。"""
    if not isinstance(path, str):
        raise ValueError("index: 文件路径必须是字符串")
    if path.casefold().endswith(".exe"):
        transfer._split_safe_path(path[:-4] + ".pdf")
        return True
    transfer._split_safe_path(path)
    return False


def _parse_index_files(raw_files, group_path):
    if not isinstance(raw_files, list):
        raise ValueError("index: files 必须是数组")
    prefix = group_path.rstrip("/") + "/"
    files = []
    seen = set()
    total_size = 0
    for raw in raw_files:
        if not isinstance(raw, dict):
            raise ValueError("index: 文件条目必须是对象")
        path = raw.get("path")
        size = raw.get("size")
        oid = raw.get("oid")
        is_exe = _validate_index_path(path)
        if not path.startswith(prefix):
            raise ValueError("index: 文件不在所属分组")
        if not transfer._is_valid_size(size):
            raise ValueError("index: size 无效")
        if not transfer._is_valid_oid(oid):
            raise ValueError("index: oid 无效")
        key = path.casefold()
        if key in seen:
            raise ValueError("index: 重复路径")
        seen.add(key)
        total_size += size
        if is_exe:
            continue
        files.append({"path": path, "size": size, "oid": oid})
    return files, len(raw_files), total_size


def _fetch_json(url, limit, label):
    if not url.startswith(SITE_URL):
        raise ValueError(f"{label}: 非官方站点链接")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "suda-cccems-guide/1.0"},
    )
    try:
        with transfer._urlopen(request, TIMEOUT) as response:
            final = response.geturl() if hasattr(response, "geturl") else url
            if final != url:
                raise ValueError(f"{label}: 拒绝重定向")
            headers = getattr(response, "headers", None) or {}
            length = headers.get("Content-Length") if hasattr(headers, "get") else None
            if (
                length is not None
                and str(length).isdigit()
                and int(length) > limit
            ):
                raise ValueError(f"{label}: 响应超过体积上限")
            data = response.read(limit + 1)
    except (ValueError, OSError):
        raise
    except Exception as exc:
        raise OSError(f"{label}: 请求失败: {exc}") from exc
    if len(data) > limit:
        raise ValueError(f"{label}: 响应超过体积上限")
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label}: JSON 解析失败") from exc


def _load_catalog():
    obj = _fetch_json(_site_url("agent/catalog.json"), LIMITS["catalog"], "catalog")
    _require_schema_one(obj, "catalog")
    ref = _ref(obj.get("ref"))
    raw_groups = obj.get("groups")
    if not isinstance(raw_groups, list):
        raise ValueError("catalog: groups 必须是数组")
    groups = []
    seen_paths = set()
    seen_indexes = set()
    for group in raw_groups:
        if not isinstance(group, dict):
            raise ValueError("catalog: 分组必须是对象")
        path = group.get("path")
        _validate_group_path(path)
        index = group.get("index")
        if not isinstance(index, str) or not _INDEX_RE.fullmatch(index):
            raise ValueError("catalog: index 非法")
        count = group.get("count")
        size = group.get("size")
        if not transfer._is_valid_size(count) or not transfer._is_valid_size(size):
            raise ValueError("catalog: count/size 非法")
        if path in seen_paths or index in seen_indexes:
            raise ValueError("catalog: 分组重复")
        seen_paths.add(path)
        seen_indexes.add(index)
        groups.append(
            {
                "path": path,
                "index": index,
                "count": count,
                "size": size,
            }
        )
    return {"ref": ref, "groups": groups}


def _group_files(ref, group, cache):
    index = group["index"]
    if index not in cache:
        obj = _fetch_json(_site_url("agent/" + index), LIMITS["index"], "index")
        _require_schema_one(obj, "index")
        if _ref(obj.get("ref")) != ref:
            raise ValueError("index: ref 不一致")
        files, count, size = _parse_index_files(obj.get("files"), group["path"])
        if count != group["count"] or size != group["size"]:
            raise ValueError("index: count/size 与 catalog 不一致")
        cache[index] = files
    return cache[index]


def _fetch_files(catalog, groups):
    cache = {}
    files = []
    seen = set()
    for group in groups:
        for item in _group_files(catalog["ref"], group, cache):
            if item["path"] not in seen:
                seen.add(item["path"])
                files.append(item)
    return files


def _group_basename(path):
    return path.rsplit("/", 1)[-1]


def _experiment_blocked(basename, course, wants_experiment):
    if wants_experiment or course.endswith("实验"):
        return False
    return basename.startswith(course + "实验")


def _select_groups(catalog, specs, wants_experiment):
    groups = catalog["groups"]
    exact_names = set()
    for spec in specs:
        course = spec["course"]
        if not course:
            continue
        exact_names.add(course)
        if wants_experiment and not course.endswith("实验"):
            exact_names.add(course + "实验")
    selected = [
        group for group in groups if _group_basename(group["path"]) in exact_names
    ]
    if selected:
        return selected

    selected = []
    for group in groups:
        basename = _group_basename(group["path"])
        for spec in specs:
            course = spec["course"]
            if not course:
                continue
            if _experiment_blocked(basename, course, wants_experiment):
                continue
            if course in basename:
                selected.append(group)
                break
    if selected:
        return selected

    for group in groups:
        path = group["path"]
        basename = _group_basename(path)
        blocked = any(
            spec["course"]
            and _experiment_blocked(basename, spec["course"], wants_experiment)
            for spec in specs
        )
        if blocked:
            continue
        if any(
            variant in path
            for spec in specs
            for variant in spec["variants"]
        ):
            selected.append(group)
    if not selected:
        selected = groups
    return selected


def _matches(item, specs, excludes, exts, wants_experiment):
    path = item["path"]
    low = path.casefold()
    for spec in specs:
        if not any(variant.casefold() in low for variant in spec["variants"]):
            return False
        course = spec["course"]
        if (
            course
            and not wants_experiment
            and not course.endswith("实验")
            and any(
                segment.startswith(course + "实验")
                for segment in path.split("/")
            )
        ):
            return False
    if any(term.casefold() in low for term in excludes):
        return False
    return not exts or PurePosixPath(path).suffix.casefold() in exts


def _public(item, ref):
    return {
        "path": item["path"],
        "size": item["size"],
        "source": transfer._checked_url(item["path"], ref, item["oid"]),
    }


def _payload(files):
    return [
        {"path": item["path"], "size": item["size"], "oid": item["oid"]}
        for item in files
    ]


def search_command(args):
    terms = _terms(args.terms)
    if not terms:
        raise ValueError("search 至少需要一个关键词")
    specs = [_spec(term) for term in terms]
    excludes = _terms(args.exclude)
    exts = _exts(args.ext)
    limit = _limit(args.limit)
    wants_experiment = any("实验" in term for term in terms)
    catalog = _load_catalog()
    ref = catalog["ref"]
    groups = _select_groups(catalog, specs, wants_experiment)
    files = [
        item
        for item in _fetch_files(catalog, groups)
        if _matches(item, specs, excludes, exts, wants_experiment)
    ]
    files.sort(key=lambda item: item["path"])
    shown = files[:limit]
    return {
        "ref": ref,
        "total": len(files),
        "count": len(shown),
        "truncated": len(files) > len(shown),
        "files": [_public(item, ref) for item in shown],
    }


def download_command(args):
    terms = _terms(args.terms)
    paths = []
    for raw in args.paths or []:
        if raw.casefold().endswith(".exe"):
            raise ValueError("不允许请求 .exe 文件")
        _safe_parts(raw, "--path")
        if raw not in paths:
            paths.append(raw)
    if not terms and not paths:
        raise ValueError("download 需要关键词或 --path")
    specs = [_spec(term) for term in terms]
    excludes = _terms(args.exclude)
    exts = _exts(args.ext)
    wants_experiment = any("实验" in term for term in terms)
    max_bytes = _max_bytes(args.max_mib)
    apply = bool(args.apply)
    dest = Path(args.dest).expanduser()
    catalog = _load_catalog()
    ref = catalog["ref"]

    if paths:
        chosen = {}
        for path in paths:
            candidates = [
                group
                for group in catalog["groups"]
                if path.startswith(group["path"].rstrip("/") + "/")
            ]
            if not candidates:
                raise ValueError(f"未找到精确路径: {path}")
            best = max(candidates, key=lambda group: len(group["path"]))
            chosen[best["path"]] = best
        by_path = {
            item["path"]: item
            for item in _fetch_files(catalog, list(chosen.values()))
        }
        missing = [path for path in paths if path not in by_path]
        if missing:
            raise ValueError("未找到精确路径: " + ", ".join(missing[:3]))
        candidates = [by_path[path] for path in paths]
    else:
        groups = _select_groups(catalog, specs, wants_experiment)
        candidates = _fetch_files(catalog, groups)

    files = [
        item
        for item in candidates
        if _matches(item, specs, excludes, exts, wants_experiment)
    ]
    files.sort(key=lambda item: item["path"])
    total_size = sum(item["size"] for item in files)
    output = {
        "ref": ref,
        "apply": apply,
        "dest": str(dest),
        "max_bytes": max_bytes,
        "count": len(files),
        "total_size": total_size,
        "files": [_public(item, ref) for item in files],
    }
    if total_size > max_bytes:
        if apply:
            raise ValueError(
                f"选中 {len(files)} 个文件共 {total_size} 字节，"
                f"超过上限 {max_bytes} 字节"
            )
        output["notice"] = (
            f"超过上限 {max_bytes} 字节，请收窄条件或提高 --max-mib"
        )
        output["transfer"] = None
        return output
    if not files:
        output["transfer"] = None
        return output
    output["transfer"] = transfer.download(
        _payload(files),
        ref,
        dest,
        max_bytes,
        apply=apply,
    )
    return output


def sync_command(args):
    dest = Path(args.dest).expanduser()
    max_bytes = _max_bytes(args.max_mib)
    apply = bool(args.apply)
    transfer._prepare_dest(dest, create=False)
    records, state = transfer._load_state(dest)
    if state["status"] != "ok" and apply:
        raise ValueError("下载清单缺失或损坏，sync 仅可预览")
    catalog = _load_catalog()
    ref = catalog["ref"]
    chosen = {}
    for path in records:
        candidates = [
            group
            for group in catalog["groups"]
            if path.startswith(group["path"].rstrip("/") + "/")
        ]
        if candidates:
            best = max(candidates, key=lambda group: len(group["path"]))
            chosen[best["path"]] = best
    groups = sorted(chosen.values(), key=lambda group: group["path"])
    files = []
    if state["status"] == "ok" and groups:
        files = [
            item
            for item in _fetch_files(catalog, groups)
            if item["path"] in records
        ]
        files.sort(key=lambda item: item["path"])
    result = transfer.sync(
        _payload(files),
        ref,
        dest,
        max_bytes,
        apply=apply,
    )
    return {
        "ref": ref,
        "apply": apply,
        "dest": str(dest),
        "registered": len(records),
        "total_size": sum(item["size"] for item in files),
        "groups": [group["path"] for group in groups],
        "transfer": result,
    }


def _clean(text):
    text = html.unescape(text)
    text = _DATE_STAMP_RE.sub("", text)
    text = _TAG_RE.sub(" ", text)
    text = _DATE_STAMP_RE.sub("", text)
    return " ".join(text.split())


def _docs_url(location):
    loc = location.strip()
    if not loc:
        return SITE_URL
    if (
        ":" in loc
        or "\\" in loc
        or loc.startswith("/")
        or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in loc)
    ):
        raise ValueError("docs: 非法 location")
    path_part, _, _anchor = loc.partition("#")
    if path_part:
        decoded = unquote(path_part)
        if (
            ".." in decoded
            or ":" in decoded
            or "\\" in decoded
            or decoded.startswith("/")
            or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in decoded)
        ):
            raise ValueError("docs: 解码后的 location 含非法路径")
        trimmed = decoded.rstrip("/")
        if trimmed:
            segments = trimmed.split("/")
            if any(segment in ("", ".", "..") for segment in segments):
                raise ValueError("docs: location 含越界路径")
    return SITE_URL + loc


def _excerpt(text, specs, limit=120):
    if len(text) <= limit:
        return text
    low = text.casefold()
    hits = [
        low.find(variant.casefold())
        for spec in specs
        for variant in spec["variants"]
        if low.find(variant.casefold()) >= 0
    ]
    pos = min(hits) if hits else 0
    if pos > limit // 3:
        start = max(0, pos - limit // 3)
    else:
        start = 0
    end = min(len(text), start + limit)
    if end - start < limit:
        start = max(0, end - limit)
    prefix = "…" if start else ""
    suffix = "…" if end < len(text) else ""
    return prefix + text[start:end] + suffix


def docs_command(args):
    terms = _terms(args.terms)
    if not terms:
        raise ValueError("docs 至少需要一个关键词")
    limit = _limit(args.limit)
    specs = [_spec(term) for term in terms]
    data = _fetch_json(
        _site_url("search/search_index.json"),
        LIMITS["docs"],
        "search_index",
    )
    if not isinstance(data, dict) or not isinstance(data.get("docs"), list):
        raise ValueError("search_index: 缺少 docs 数组")
    ranked = []
    for index, doc in enumerate(data["docs"]):
        if not isinstance(doc, dict):
            raise ValueError("search_index: 条目必须是对象")
        title = doc.get("title")
        location = doc.get("location")
        text = doc.get("text")
        if not all(isinstance(value, str) for value in (title, location, text)):
            raise ValueError("search_index: 条目字段必须是字符串")
        title = _clean(title)
        body = _clean(text)
        decoded_location = unquote(location)
        haystack = (title + "\n" + decoded_location + "\n" + body).casefold()
        if not all(
            any(variant.casefold() in haystack for variant in spec["variants"])
            for spec in specs
        ):
            continue
        title_low = title.casefold()
        location_low = decoded_location.casefold()
        score = 0
        for spec in specs:
            if any(
                variant.casefold() in title_low
                for variant in spec["variants"]
            ):
                score += 4
            elif any(
                variant.casefold() in location_low
                for variant in spec["variants"]
            ):
                score += 2
            else:
                score += 1
        ranked.append(
            (
                -score,
                index,
                {
                    "title": title,
                    "url": _docs_url(location),
                    "excerpt": _excerpt(body, specs),
                },
            )
        )
    ranked.sort(key=lambda row: (row[0], row[1]))
    results = [row[2] for row in ranked]
    shown = results[:limit]
    return {
        "total": len(results),
        "count": len(shown),
        "truncated": len(results) > len(shown),
        "results": shown,
    }


def build_parser():
    parser = argparse.ArgumentParser(
        description="苏大材化指南：资料检索、下载、同步与文档检索",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("search", "download"):
        sp = sub.add_parser(name)
        sp.add_argument("terms", nargs="*")
        sp.add_argument("--exclude", action="append", default=None)
        sp.add_argument("--ext", action="append", default=None)
        if name == "search":
            sp.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
        else:
            sp.add_argument("--path", action="append", default=None, dest="paths")
            sp.add_argument("--dest", required=True)
            sp.add_argument("--max-mib", type=float, default=DEFAULT_MAX_MIB)
            sp.add_argument("--apply", action="store_true")

    sp = sub.add_parser("sync")
    sp.add_argument("--dest", required=True)
    sp.add_argument("--max-mib", type=float, default=DEFAULT_MAX_MIB)
    sp.add_argument("--apply", action="store_true")

    sp = sub.add_parser("docs")
    sp.add_argument("terms", nargs="*")
    sp.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    return parser


COMMANDS = {
    "search": search_command,
    "download": download_command,
    "sync": sync_command,
    "docs": docs_command,
}


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        output = COMMANDS[args.cmd](args)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        message = str(exc) or exc.__class__.__name__
        print(json.dumps({"error": message}, ensure_ascii=False, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
