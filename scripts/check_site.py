#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""检查 MkDocs 生成站点 site/ 的本地链接、锚点片段与下载预筛（仅标准库）。

用法（仓库根目录）:
    python scripts/check_site.py
    python scripts/check_site.py site
    python scripts/check_site.py --site site --summary-file "$GITHUB_STEP_SUMMARY"

检查项:
  1. HTML 中引用站内资源的 href/src 均存在（目录链接按 index.html 解析）。
  2. 指向 HTML 的链接若带 #片段，目标页面存在对应 id 或 <a name> 锚点。
  3. 所有 ?path= 下载预筛值在 site/downloads.json 中至少匹配一条文件记录
     （path == 预筛值 或 path 以「预筛值/」开头，与 download-center.js 一致）。
  4. site/downloads.json 根结构为 {"files": [{"path","size","url","source"}]}。
  5. 若存在 site/agent/，校验 version.json、catalog.json 与各分片的结构、哈希、
     引用 ref 一致，并与 downloads.json 的文件、分组、数量、大小一致。

退出码: 0 = 通过; 1 = 存在错误。
"""

import argparse
import hashlib
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SITE = REPO_ROOT / "site"
SITE_URL_RE = re.compile(r"^\s*site_url:\s*['\"]?([^\s'\"#]+)", re.M)

# 需要检查本地目标的标签属性（其它属性不当作链接）
URL_ATTRS = {
    "a": "href",
    "area": "href",
    "link": "href",
    "script": "src",
    "img": "src",
    "source": "src",
    "iframe": "src",
    "embed": "src",
    "video": "src",
    "audio": "src",
}
DOWNLOAD_FIELDS = ("path", "size", "url", "source")
DOWNLOAD_CATEGORIES = ("材化部课程", "材化部学习", "材化部书籍", "材化部资料")
DOWNLOAD_KINDS = ("试卷真题", "复习笔记", "课件", "习题作业", "教材参考", "实验报告", "压缩/安装包", "其他")
AGENT_SCHEMA = 1
GIT_REF_RE = re.compile(r"^[0-9a-f]{40}$")
AGENT_INDEX_RE = re.compile(r"^[0-9a-f]{16}\.json$")
AGENT_OID_RE = re.compile(r"^(?:git:[0-9a-f]{40}|sha256:[0-9a-f]{64})$")


class _PageParser(HTMLParser):
    """收集页面锚点 id 与链接引用。"""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.ids = set()
        self.refs = []  # [(tag, value)]

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if attr.get("id"):
            self.ids.add(attr["id"])
        if tag == "a" and attr.get("name"):
            self.ids.add(attr["name"])
        name = URL_ATTRS.get(tag)
        if name and attr.get(name):
            self.refs.append((tag, attr[name]))

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)


def _parse_pages(site_root):
    pages = {}
    for path in sorted(site_root.rglob("*.html")):
        parser = _PageParser()
        parser.feed(path.read_text(encoding="utf-8", errors="replace"))
        parser.close()
        pages[path.resolve()] = (parser.ids, parser.refs)
    return pages


def _validate_downloads(site_root):
    """返回 (files, errors)；files 为 None 表示下载索引不可用。"""
    path = site_root / "downloads.json"
    if not path.is_file():
        return None, ["缺少 site/downloads.json（构建未生成下载索引）"]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, ["downloads.json 无法解析为 JSON: %s" % exc]
    if not isinstance(data, dict) or not isinstance(data.get("files"), list):
        return None, ['downloads.json 根结构应为 {"files": [...]}']

    errors = []
    files = []
    seen_paths = set()
    all_paths_set = {
        r["path"] for r in data["files"] if isinstance(r, dict) and isinstance(r.get("path"), str)
    }
    for i, rec in enumerate(data["files"]):
        label = rec.get("path") if isinstance(rec, dict) and isinstance(rec.get("path"), str) else "#%d" % i
        if not isinstance(rec, dict):
            errors.append("downloads.json files[%d] 不是对象" % i)
            continue
        missing = [k for k in DOWNLOAD_FIELDS if k not in rec]
        if missing:
            errors.append("downloads.json files[%d] 缺少字段: %s" % (i, ", ".join(missing)))
            continue
        path_val, size_val, url_val, source_val = (rec[k] for k in DOWNLOAD_FIELDS)
        valid = (
            isinstance(path_val, str) and bool(path_val)
            and isinstance(size_val, int) and not isinstance(size_val, bool) and size_val >= 0
            and isinstance(url_val, str) and bool(url_val)
            and isinstance(source_val, str) and bool(source_val)
        )
        if not valid:
            errors.append("downloads.json %s 字段类型/取值无效" % label)
            continue
        if path_val in seen_paths:
            errors.append("downloads.json 路径重复: %s" % path_val)
        seen_paths.add(path_val)
        segs = path_val.split("/")
        if (path_val.startswith("docs/") or path_val.startswith("/") or "\\" in path_val
                or any(s in ("", ".", "..") for s in segs) or segs[0] not in DOWNLOAD_CATEGORIES):
            errors.append("downloads.json 路径格式或顶级分类非法: %s" % path_val)
        for field_name, val in (("url", url_val), ("source", source_val)):
            parsed = urlsplit(val)
            host = parsed.hostname or ""
            ok_scheme = parsed.scheme == "https" or (parsed.scheme == "http" and host in ("localhost", "127.0.0.1", "::1"))
            if not ok_scheme or not host or parsed.username or parsed.password or not parsed.path:
                errors.append("downloads.json %s %s URL 格式无效: %s" % (path_val, field_name, val))
        if urlsplit(url_val).hostname == "media.githubusercontent.com" and not urlsplit(url_val).path.startswith("/media/"):
            errors.append("downloads.json LFS media URL 路径缺少 /media/ 前缀: %s" % path_val)
        # 可选扩展字段校验（存在时必须合法）
        if "lfs" in rec:
            is_media = urlsplit(url_val).hostname == "media.githubusercontent.com"
            if not isinstance(rec["lfs"], bool) or rec["lfs"] != is_media:
                errors.append("downloads.json %s lfs 字段与 url 不一致" % path_val)
        if "kind" in rec and rec["kind"] not in DOWNLOAD_KINDS:
            errors.append("downloads.json %s kind 不在受控词表: %r" % (path_val, rec["kind"]))
        if "year" in rec and rec["year"] is not None and (type(rec["year"]) is not int or not (1900 <= rec["year"] <= 2200)):
            errors.append("downloads.json %s year 无效: %r" % (path_val, rec["year"]))
        if "answer" in rec and not isinstance(rec["answer"], bool):
            errors.append("downloads.json %s answer 应为布尔值" % path_val)
        if "risk" in rec and rec["risk"] not in (None, "exe", "archive"):
            errors.append("downloads.json %s risk 取值无效: %r" % (path_val, rec["risk"]))
        if "sourceStatus" in rec and rec["sourceStatus"] != "unverified":
            errors.append("downloads.json %s sourceStatus 取值无效" % path_val)
        if "duplicateOf" in rec and (not isinstance(rec["duplicateOf"], str) or rec["duplicateOf"] not in all_paths_set or rec["duplicateOf"] == path_val):
            errors.append("downloads.json %s duplicateOf 指向不存在或为自身的路径: %r" % (path_val, rec["duplicateOf"]))
        files.append(rec)
    return files, errors


def _is_nonneg_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _agent_group_path(rel_path):
    return "/".join(rel_path.split("/")[:2])


def _validate_agent(site_root, downloads, require_agent=False):
    stats = {"agent_groups": 0, "agent_files": 0}
    ad = site_root / "agent"
    if not ad.exists():
        return (["缺少 site/agent 目录"] if require_agent else []), stats
    if not ad.is_dir():
        return ["site/agent 不是目录"], stats
    err = []

    def load(name):
        path = ad / name
        if not path.is_file():
            err.append("agent/%s 缺失" % name)
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            err.append("agent/%s 无法解析为 JSON: %s" % (name, exc))
            return None
        if not isinstance(data, dict):
            err.append("agent/%s 根结构应为对象" % name)
            return None
        return data

    def meta(data, name):
        if type(data.get("schema")) is not int or data.get("schema") != AGENT_SCHEMA:
            err.append("agent/%s schema 应为 %d" % (name, AGENT_SCHEMA))
        value = data.get("ref")
        if isinstance(value, str) and GIT_REF_RE.fullmatch(value):
            return value
        err.append("agent/%s ref 应为 40 位小写十六进制 Git HEAD" % name)

    version, catalog = load("version.json"), load("catalog.json")
    vref = meta(version, "version.json") if version is not None else None
    if version is not None and not (
            isinstance(version.get("skill"), str) and version["skill"].strip()):
        err.append("agent/version.json skill 应为非空字符串")
    cref = meta(catalog, "catalog.json") if catalog is not None else None
    if vref and cref and vref != cref:
        err.append("agent/catalog.json ref 与 agent/version.json 不一致")
    ref = vref or cref
    dl_map = {r["path"]: r["size"] for r in downloads} if downloads is not None else None
    groups = catalog.get("groups") if catalog is not None else []
    if catalog is not None and not isinstance(groups, list):
        err.append("agent/catalog.json groups 应为数组")
        groups = []

    shard_files, seen_index, seen_paths = {}, set(), set()
    totals = [0, 0]
    for i, group in enumerate(groups or []):
        label = "agent/catalog.json groups[%d]" % i
        if not isinstance(group, dict):
            err.append("%s 不是对象" % label)
            continue
        path, index, count, size = (group.get(k) for k in ("path", "index", "count", "size"))
        if not (isinstance(path, str) and path and isinstance(index, str)
                and AGENT_INDEX_RE.fullmatch(index)
                and _is_nonneg_int(count) and _is_nonneg_int(size)):
            err.append("%s 字段类型/取值无效" % label)
            continue
        if path in seen_paths:
            err.append("%s path 重复: %s" % (label, path))
            continue
        seen_paths.add(path)
        totals[0], totals[1] = totals[0] + count, totals[1] + size
        if index != hashlib.sha256(path.encode()).hexdigest()[:16] + ".json":
            err.append("%s index 与 path 的 SHA-256 前缀不一致: %s" % (label, path))
        if index in seen_index:
            err.append("%s index 重复: %s" % (label, index))
            continue
        seen_index.add(index)
        stats["agent_groups"] += 1
        slabel = "agent/" + index
        shard = load(index)
        if shard is None:
            continue
        sref = meta(shard, index)
        if ref and sref and sref != ref:
            err.append("%s ref 与 version/catalog 不一致" % slabel)
        files = shard.get("files")
        if not isinstance(files, list):
            err.append("%s files 应为数组" % slabel)
            continue
        local = {}
        for j, rec in enumerate(files):
            flabel = "%s files[%d]" % (slabel, j)
            rec = rec if isinstance(rec, dict) else {}
            fp, fsz, oid = rec.get("path"), rec.get("size"), rec.get("oid")
            if not (isinstance(fp, str) and fp and _is_nonneg_int(fsz)
                    and isinstance(oid, str) and AGENT_OID_RE.fullmatch(oid)):
                err.append("%s 字段类型/取值无效" % flabel)
                continue
            if _agent_group_path(fp) != path:
                err.append("%s 文件归属分组不一致: %s" % (slabel, fp))
            if fp in local:
                err.append("%s path 重复: %s" % (slabel, fp))
                continue
            local[fp] = fsz
            if fp in shard_files:
                err.append("文件出现在多个 agent 分片中: %s" % fp)
            else:
                shard_files[fp] = fsz
        if count != len(files):
            err.append("%s files 数量 %d 与 catalog count=%d 不一致"
                       % (slabel, len(files), count))
        if size != sum(local.values()):
            err.append("%s files 大小总和 %d 与 catalog size=%d 不一致"
                       % (slabel, sum(local.values()), size))
    stats["agent_files"] = len(shard_files)

    if dl_map is not None:
        missing = sorted(set(dl_map) - set(shard_files))
        extra = sorted(set(shard_files) - set(dl_map))
        diff = sorted(p for p in set(dl_map) & set(shard_files) if dl_map[p] != shard_files[p])
        if missing:
            err.append("agent 分片缺少 downloads.json 文件 %d 个（如 %s）" % (len(missing), missing[0]))
        if extra:
            err.append("agent 分片多出 downloads.json 之外的文件 %d 个（如 %s）" % (len(extra), extra[0]))
        if diff:
            err.append("agent 分片文件大小与 downloads.json 不一致 %d 个（如 %s）" % (len(diff), diff[0]))
        if totals[0] != len(dl_map):
            err.append("agent/catalog.json 总 count=%d 与 downloads.json 的 %d 不一致"
                       % (totals[0], len(dl_map)))
        if totals[1] != sum(dl_map.values()):
            err.append("agent/catalog.json 总 size=%d 与 downloads.json 的 %d 不一致"
                       % (totals[1], sum(dl_map.values())))
    for entry in sorted(ad.iterdir()):
        if entry.is_file() and AGENT_INDEX_RE.fullmatch(entry.name) and entry.name not in seen_index:
            err.append("agent/%s 未被 catalog.json 引用" % entry.name)
    return err, stats


def _normalize_base_path(path):
    path = (path or "/").strip()
    if not path.startswith("/"):
        path = "/" + path
    if not path.endswith("/"):
        path += "/"
    return path


def _base_path_from_config(config_path=None):
    """从 mkdocs.yml 的 site_url 读取站点 URL 前缀（含首尾斜杠）。"""
    candidates = [Path(config_path)] if config_path else [
        REPO_ROOT / "mkdocs.yml", Path.cwd() / "mkdocs.yml"]
    for cfg in candidates:
        if not cfg.is_file():
            continue
        try:
            text = cfg.read_text(encoding="utf-8")
        except OSError:
            continue
        match = SITE_URL_RE.search(text)
        if match:
            return _normalize_base_path(urlsplit(match.group(1)).path or "/")
    return "/"


def _resolve_target(site_root, page, path_part, base_path="/"):
    """解析站内链接路径；目录补 index.html；越出站点根或前缀不符返回 None。"""
    if path_part.startswith("/"):
        if base_path == "/":
            rel = path_part.lstrip("/")
        elif path_part == base_path.rstrip("/"):
            rel = ""
        elif path_part.startswith(base_path):
            rel = path_part[len(base_path):]
        else:
            return None
        target = (site_root / rel).resolve() if rel else site_root
    else:
        target = (page.parent / path_part).resolve()
    try:
        target.relative_to(site_root)
    except ValueError:
        return None
    if target.is_dir():
        target = (target / "index.html").resolve()
    return target


def check_site(site_dir, base_path=None, require_agent=False):
    """检查生成站点，返回 (errors: list[str], stats: dict)。"""
    site_root = Path(site_dir).resolve()
    if base_path is None:
        base_path = _base_path_from_config()
    base_path = _normalize_base_path(base_path)
    errors = []
    stats = {
        "html_pages": 0,
        "local_links": 0,
        "fragment_links": 0,
        "download_files": 0,
        "download_filters": 0,
        "agent_groups": 0,
        "agent_files": 0,
    }
    if not site_root.is_dir():
        return ["站点目录不存在: %s" % site_root], stats

    pages = _parse_pages(site_root)
    stats["html_pages"] = len(pages)

    downloads, dl_errors = _validate_downloads(site_root)
    errors.extend(dl_errors)
    stats["download_files"] = len(downloads or [])
    dl_paths = [r["path"] for r in downloads] if downloads is not None else None
    agent_errors, agent_stats = _validate_agent(site_root, downloads, require_agent=require_agent)
    errors.extend(agent_errors)
    stats.update(agent_stats)

    for page, (ids, refs) in pages.items():
        page_rel = page.relative_to(site_root).as_posix()
        for tag, value in refs:
            href = value.strip()
            if not href:
                continue

            if href.startswith("#"):
                frag = unquote(href[1:])
                if frag and not frag.startswith(":~:"):
                    stats["fragment_links"] += 1
                    if frag not in ids:
                        errors.append("%s: 页内片段 #%s 不存在" % (page_rel, frag))
                continue

            parts = urlsplit(href)
            if parts.scheme or parts.netloc:
                continue  # http(s)://、mailto:、javascript:、data: 等外部链接

            path_part = unquote(parts.path)
            frag = unquote(parts.fragment)
            query = parts.query
            stats["local_links"] += 1

            if not path_part:
                target = page
            else:
                target = _resolve_target(site_root, page, path_part, base_path)
                if target is None:
                    errors.append(
                        "%s: 链接越出站点目录或不在站点前缀下: %s"
                        % (page_rel, value))
                    continue

            if not target.is_file():
                errors.append("%s: 本地链接不存在: %s" % (page_rel, value))
                target = None

            if target is not None and frag and not frag.startswith(":~:"):
                if target.suffix.lower() in (".html", ".htm"):
                    stats["fragment_links"] += 1
                    target_ids = pages.get(target, (set(), []))[0]
                    if frag not in target_ids:
                        errors.append("%s: 片段不存在: %s" % (page_rel, value))

            if tag == "a" and query:
                for raw_filter in parse_qs(query, keep_blank_values=True).get("path", []):
                    stats["download_filters"] += 1
                    filt = raw_filter.strip()
                    if not filt:
                        errors.append("%s: 空的下载预筛 ?path=" % page_rel)
                        continue
                    if dl_paths is None:
                        continue  # downloads.json 已有错误，避免重复刷屏
                    matched = any(p == filt or p.startswith(filt + "/") for p in dl_paths)
                    if not matched:
                        errors.append(
                            "%s: 下载预筛 ?path=%s 在 downloads.json 中无匹配文件"
                            % (page_rel, filt)
                        )
    return errors, stats


def _format_summary(errors, stats):
    lines = [
        "### 站点链接 / 片段 / 下载预筛检查",
        "",
        "- HTML 页面：%d" % stats["html_pages"],
        "- 本地链接/资源：%d（其中片段检查 %d）" % (
            stats["local_links"], stats["fragment_links"]),
        "- downloads.json 文件记录：%d" % stats["download_files"],
        "- agent 索引分组：%d（文件 %d）" % (
            stats["agent_groups"], stats["agent_files"]),
        "- 下载预筛 ?path=：%d" % stats["download_filters"],
        "- 错误：%d" % len(errors),
    ]
    if errors:
        lines += ["", "```text"]
        lines += errors[:30]
        if len(errors) > 30:
            lines.append("... 其余 %d 条见运行日志" % (len(errors) - 30))
        lines.append("```")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="检查 MkDocs 站点的本地链接、锚点片段与下载预筛")
    parser.add_argument("site_pos", nargs="?", metavar="SITE",
                        help="生成站点目录（默认仓库根 site/）")
    parser.add_argument("--site", dest="site_opt", default=None,
                        help="生成站点目录（与位置参数 SITE 等价）")
    parser.add_argument("--base-path", default=None,
                        help="站点 URL 前缀（默认读取 mkdocs.yml 的 site_url 路径，如 /Full-Guide-of-CCCEMS-Soochow-University/）")
    parser.add_argument("--summary-file", default=None,
                        help="追加 Markdown 摘要的文件（如 $GITHUB_STEP_SUMMARY）")
    args = parser.parse_args(argv)
    if args.site_opt and args.site_pos and Path(args.site_opt).resolve() != Path(args.site_pos).resolve():
        parser.error("位置参数 SITE 与 --site 指定了不同目录")
    site = args.site_opt or args.site_pos or str(DEFAULT_SITE)
    base_path = args.base_path if args.base_path is not None else _base_path_from_config()

    errors, stats = check_site(site, base_path=base_path, require_agent=True)
    print("站点目录: %s" % Path(site).resolve())
    print("HTML 页面: %d | 本地链接: %d | 片段检查: %d | downloads.json 文件: %d | ?path= 预筛: %d | agent 分组: %d | agent 文件: %d" % (
        stats["html_pages"], stats["local_links"], stats["fragment_links"],
        stats["download_files"], stats["download_filters"],
        stats["agent_groups"], stats["agent_files"]))
    if errors:
        print("错误: %d" % len(errors))
        for err in errors:
            print("  - %s" % err)
    else:
        print("全部通过 ✓")

    if args.summary_file:
        with open(args.summary_file, "a", encoding="utf-8", newline="\n") as f:
            f.write(_format_summary(errors, stats))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
