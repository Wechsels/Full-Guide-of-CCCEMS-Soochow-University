#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MkDocs 下载中心数据层 hook：on_post_build 生成 site/downloads.json。

结构：{"files": [{"path": "...", "size": 123, "url": "...", "source": "..."}]}
- 仅收录 docs/ 四大分类下已跟踪的文件；path 相对 docs（无 docs/ 前缀，正斜杠），
  url/source 为 UTF-8 百分号编码的绝对地址。
- 普通文件用 raw.githubusercontent.com；Git LFS 文件用 media.githubusercontent.com/media/...。
- owner/repo：显式环境变量 DOWNLOADS_REPO_OWNER/NAME > GITHUB_REPOSITORY > config.repo_url
  > git remote.origin.url > 默认值；branch 固定远程 main（可用 DOWNLOADS_REPO_BRANCH 覆盖），
  不读本地 HEAD，避免本地未推送分支生成 404。
- 跳过隐藏项与符号链接；读不到 git 跟踪清单时直接报错，绝不静默收录未跟踪文件。
- LFS 识别：git lfs 清单 + 仅对指针量级小文件（<=1024B）读头探测；不复制资源到 site/。

启用：mkdocs.yml 中加入 hooks: [hooks/downloads.py]
"""

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from urllib.parse import quote

import yaml

DEFAULT_OWNER = "Wechsels"
DEFAULT_REPO = "Full-Guide-of-CCCEMS-Soochow-University"
DEFAULT_BRANCH = "main"

ENV_OWNER = "DOWNLOADS_REPO_OWNER"
ENV_REPO = "DOWNLOADS_REPO_NAME"
ENV_BRANCH = "DOWNLOADS_REPO_BRANCH"
ENV_GITHUB_REPOSITORY = "GITHUB_REPOSITORY"

CATEGORY_DIRS = ("材化部课程", "材化部学习", "材化部书籍", "材化部资料")

# 可下载资料扩展名：与 mkdocs.yml exclude 插件二进制清单对齐，另含 .ai、素材图片、压缩包等。
DOWNLOADABLE_EXTENSIONS = frozenset(
    ".pdf .doc .docx .dotx .ppt .pptx .xls .xlsx .rtf .psd .ai .tif .tiff "
    ".png .jpg .jpeg .gif .svg .webp .bmp .ico "
    ".zip .rar .7z .tar .gz .z01 .z02 .z03 "
    ".mp3 .m4a .wav .flac .mp4 .wmv .avi .mkv .mov .exe .txt".split()
)

LFS_POINTER_HEADER = b"version https://git-lfs.github.com/spec/v1"
POINTER_MAX_BYTES = 1024  # LFS 指针约 130B；只对不超过该阈值的文件读头

# 资料类型分类（保守按路径关键词匹配；匹配不到归为「其他」）
ARCHIVE_EXTS = frozenset({".zip", ".rar", ".7z", ".tar", ".gz", ".z01", ".z02", ".z03"})
MEDIA_EXTS = frozenset({".mp3", ".m4a", ".wav", ".flac", ".mp4", ".wmv", ".avi", ".mkv", ".mov"})
SLIDE_EXTS = frozenset({".ppt", ".pptx", ".pdf"})

ANSWER_RE = re.compile(r"(答案|解析|解答|参考答|参考答案|answer|solution)", re.I)
YEAR_RE = re.compile(r"(?<!\d)(20[12]\d)(?:\s*[-–—~]\s*20[12]\d)?\s*年?")
GRADE_RE = re.compile(r"(20[12]\d)\s*级")


def infer_kind(rel_path):
    """按目录/文件名与扩展名保守推断资料类型；仅作浏览辅助，不修改文件归属。"""
    p = rel_path.replace("\\", "/")
    name = p.rsplit("/", 1)[-1]
    ext = os.path.splitext(name)[1].lower()
    if ext == ".exe":
        return "压缩/安装包"
    if ext in ARCHIVE_EXTS:
        return "压缩/安装包"
    if ANSWER_RE.search(p) and not re.search(r"(试卷|真题|试题|考题|期末|期中|试卷)", p):
        if re.search(r"(答案|解析|解答)", name):
            return "习题作业"
    if re.search(r"(试卷|真题|试题|期末|期中|补考|考题|past\s*paper|exam)", p, re.I):
        return "试卷真题"
    if re.search(r"(实验报告|实验指导|实验教材|实验讲义)", p):
        return "实验报告"
    if re.search(r"(习题|作业|练习|题库|习题集|思考题|homework|exercise)", p, re.I):
        return "习题作业"
    if re.search(r"(课件|讲义|幻灯片|lecture|slide|ppt)", p, re.I) and ext in SLIDE_EXTS | {".doc", ".docx", ".pdf"}:
        return "课件"
    if re.search(r"(笔记|复习|总结|提纲|重点|思维导图|考点|知识点|note|summary|review)", p, re.I):
        return "复习笔记"
    if re.search(r"(教材|课本|参考书|教程|教科书|textbook|\.ai$)", p, re.I) or "材化部书籍/" in p:
        return "教材参考"
    if ext in MEDIA_EXTS:
        return "课件"
    return "其他"


def infer_year(rel_path):
    """提取路径中明确写出的年份（20xx 年或 20xx 级）；优先取最右侧明确年份，取不到返回 None。"""
    matches = YEAR_RE.findall(rel_path)
    if not matches:
        return None
    year = int(matches[-1])
    return year if 1990 <= year <= 2100 else None


def infer_risk(rel_path):
    ext = os.path.splitext(rel_path)[1].lower()
    if ext == ".exe":
        return "exe"
    if ext in ARCHIVE_EXTS:
        return "archive"
    return None


def enrich_download_records(records):
    """在 4 字段基础记录上补充轻量元数据（返回新列表，不修改入参）。

    字段说明：
    - lfs: bool；kind: 资料类型；year: 年份或 None；answer: 是否含答案/解析关键词；
      risk: 'exe' / 'archive' / None；sourceStatus: 固定为 'unverified'（来源与授权未逐件核验）。
    """
    out = []
    for r in records:
        p = r["path"]
        rec = dict(r)
        rec["lfs"] = rec["url"].startswith("https://media.githubusercontent.com/media/")
        rec["kind"] = infer_kind(p)
        rec["year"] = infer_year(p)
        rec["answer"] = bool(ANSWER_RE.search(p))
        rec["risk"] = infer_risk(p)
        rec["sourceStatus"] = "unverified"
        out.append(rec)
    return out


def _git(args, cwd):
    try:
        proc = subprocess.run(
            ["git", *args], cwd=cwd,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False,
        )
    except (FileNotFoundError, OSError):
        return None
    return proc.stdout.decode("utf-8") if proc.returncode == 0 else None


def _tracked_files(repo_root):
    out = _git(["-c", "core.quotepath=false", "ls-files", "-z"], repo_root)
    return None if out is None else {x for x in out.split("\x00") if x}


def _lfs_files(repo_root):
    out = _git(["-c", "core.quotepath=false", "lfs", "ls-files", "--name-only"], repo_root)
    return {x.strip() for x in (out or "").splitlines() if x.strip()}


def _parse_remote(url):
    if not url:
        return None, None
    url = url.strip()
    if url.startswith("git@"):
        path = url.split(":", 1)[1] if ":" in url else ""
    elif "://" in url:
        rest = url.split("://", 1)[1]
        path = rest.split("/", 1)[1] if "/" in rest else ""
    else:
        return None, None
    path = path.strip("/")
    if path.endswith(".git"):
        path = path[:-4]
    parts = [p for p in path.split("/") if p]
    return (parts[-2], parts[-1]) if len(parts) >= 2 else (None, None)


def _split_slug(slug):
    parts = [p for p in (slug or "").strip().split("/") if p]
    return (parts[-2], parts[-1]) if len(parts) >= 2 else (None, None)


def _resolve_repo(repo_url=None, repo_root=None):
    branch = os.environ.get(ENV_BRANCH, "").strip() or DEFAULT_BRANCH
    env_owner = os.environ.get(ENV_OWNER, "").strip()
    env_repo = os.environ.get(ENV_REPO, "").strip()
    owner, repo = _split_slug(os.environ.get(ENV_GITHUB_REPOSITORY))
    if not owner:
        owner, repo = _parse_remote(repo_url)
    if not owner and repo_root is not None:
        owner, repo = _parse_remote(_git(["config", "--get", "remote.origin.url"], repo_root))
    return (env_owner or owner or DEFAULT_OWNER,
            env_repo or repo or DEFAULT_REPO, branch)


def _read_head(path):
    try:
        with Path(path).open("rb") as f:
            return f.read(256)
    except OSError:
        return b""


def _lfs_pointer_size(head):
    if not head or not head.startswith(LFS_POINTER_HEADER):
        return None
    for line in head.split(b"\n"):
        if line.startswith(b"size "):
            try:
                return int(line[5:].strip())
            except ValueError:
                return None
    return None


def _inspect_file(path, known_lfs):
    try:
        size = path.stat().st_size
    except OSError:
        return bool(known_lfs), 0
    is_lfs = bool(known_lfs)
    if size <= POINTER_MAX_BYTES:
        head = _read_head(path)
        is_lfs = is_lfs or head.startswith(LFS_POINTER_HEADER)
        parsed = _lfs_pointer_size(head)
        if parsed is not None:
            size = parsed
    return is_lfs, size


def _file_size(path):
    return _inspect_file(Path(path), False)[1]


def _encode_path(path):
    return quote(str(path), safe="/")


def _make_urls(owner, repo, branch, git_path, is_lfs):
    encoded = _encode_path(git_path)
    host = ("https://media.githubusercontent.com/media" if is_lfs
            else "https://raw.githubusercontent.com")
    url = "{}/{}/{}/{}/{}".format(host, owner, repo, branch, encoded)
    source = "https://github.com/{}/{}/blob/{}/{}".format(owner, repo, branch, encoded)
    return url, source


def _iter_files(root):
    stack = [root]
    while stack:
        try:
            entries = list(stack.pop().iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.name.startswith(".") or entry.is_symlink():
                continue
            if entry.is_dir():
                stack.append(entry)
            elif entry.is_file():
                yield entry


def build_file_records(docs_dir, repo_root, tracked=None, lfs=None,
                       owner=None, repo=None, branch=None, repo_url=None):
    docs_path = Path(docs_dir)
    repo_path = Path(repo_root)
    if tracked is None:
        tracked = _tracked_files(repo_path)
    if tracked is None:
        raise RuntimeError(
            "无法读取 Git 跟踪文件清单（git ls-files 失败），拒绝在无法确认跟踪状态时生成下载清单")
    if lfs is None:
        lfs = _lfs_files(repo_path)
    if owner is None or repo is None or branch is None:
        r_owner, r_repo, r_branch = _resolve_repo(repo_url=repo_url, repo_root=repo_path)
        owner = owner or r_owner
        repo = repo or r_repo
        branch = branch or r_branch

    lfs_set = set(lfs or ())
    records = []
    for category in CATEGORY_DIRS:
        cat_dir = docs_path / category
        if cat_dir.is_symlink() or not cat_dir.is_dir():
            continue
        for path in _iter_files(cat_dir):
            if path.suffix.lower() not in DOWNLOADABLE_EXTENSIONS:
                continue
            rel_docs = path.relative_to(docs_path).as_posix()
            git_path = "docs/" + rel_docs
            if git_path not in tracked:
                continue
            is_lfs, size = _inspect_file(path, git_path in lfs_set)
            url, source = _make_urls(owner, repo, branch, git_path, is_lfs)
            records.append({"path": rel_docs, "size": size, "url": url, "source": source})

    records.sort(key=lambda r: r["path"])
    return records


def mark_duplicate_records(payload_records, site_dir, catalog):
    """按 Agent 索引中的精确对象 oid（git blob sha1 / LFS sha256）标记字节级重复文件。

    规范路径选取规则：目录层级最少优先，再按 Unicode 码点排序最小。
    仅表示内容完全相同，不删除文件、不影响下载；绝不按文件名或大小猜测重复。
    """
    oid_by_path = {}
    ad = Path(site_dir) / "agent"
    for g in (catalog or {}).get("groups", []):
        shard = ad / g["index"]
        if not shard.is_file():
            continue
        try:
            data = json.loads(shard.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for f in data.get("files", []):
            if f.get("path") and f.get("oid"):
                oid_by_path[f["path"]] = f["oid"]

    groups = {}
    for r in payload_records:
        oid = oid_by_path.get(r["path"])
        if oid:
            groups.setdefault(oid, []).append(r["path"])
    canonical_by_dup = {}
    for paths in groups.values():
        if len(paths) < 2:
            continue
        canon = min(paths, key=lambda p: (p.count("/"), p))
        for p in paths:
            if p != canon:
                canonical_by_dup[p] = canon
    out = []
    for r in payload_records:
        rec = dict(r)
        if r["path"] in canonical_by_dup:
            rec["duplicateOf"] = canonical_by_dup[r["path"]]
        out.append(rec)
    return out


def write_downloads_json(site_dir, records, enrich=True, mark_duplicates=True):
    site_path = Path(site_dir)
    site_path.mkdir(parents=True, exist_ok=True)
    out_path = site_path / "downloads.json"
    payload_records = enrich_download_records(records) if enrich else list(records)
    if mark_duplicates and (site_path / "agent" / "catalog.json").is_file():
        catalog = json.loads((site_path / "agent" / "catalog.json").read_text(encoding="utf-8"))
        payload_records = mark_duplicate_records(payload_records, site_path, catalog)
    payload = json.dumps({"files": payload_records}, ensure_ascii=False, separators=(",", ":"))
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(payload + "\n")
    return str(out_path)


def _git_run(args, cwd, data=None):
    try:
        proc = subprocess.run(
            ["git", *args], cwd=cwd, input=data,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )
    except (FileNotFoundError, OSError) as exc:
        return None, str(exc)
    if proc.returncode != 0:
        return None, proc.stderr.decode("utf-8", "replace").strip()
    return proc.stdout, ""


def _head_ref(repo_root):
    ref = (_git(["rev-parse", "HEAD"], repo_root) or "").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", ref):
        raise RuntimeError("无法读取 40 位 Git HEAD（git rev-parse HEAD 失败）")
    return ref


def _read_skill_version(repo_root):
    path = Path(repo_root) / "skills" / "suda-cccems-guide" / "SKILL.md"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError("无法读取 skill 版本（缺少 %s）" % path) from exc
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise RuntimeError("SKILL.md 缺少 YAML frontmatter: %s" % path)
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        raise RuntimeError("SKILL.md frontmatter 未闭合: %s" % path)
    try:
        meta = yaml.safe_load("\n".join(lines[1:end]))
    except yaml.YAMLError as exc:
        raise RuntimeError("SKILL.md frontmatter YAML 无效: %s" % exc) from exc
    metadata = meta.get("metadata") if isinstance(meta, dict) else None
    version = metadata.get("version") if isinstance(metadata, dict) else None
    if not isinstance(version, str) or not re.fullmatch(
            r"[0-9A-Za-z][0-9A-Za-z.+_-]*", version.strip()):
        raise RuntimeError("SKILL.md 缺少有效的 metadata.version: %s" % path)
    return version.strip()


def _head_entries(repo_root, ref):
    """一次读取 ref 下 docs 的 mode、blob id、size、path。"""
    out = _git(["-c", "core.quotepath=false", "ls-tree", "-rlz", ref, "--", "docs"], repo_root)
    if out is None:
        raise RuntimeError("无法读取 Git ref 文件清单（git ls-tree %s 失败）" % ref)
    entries = {}
    for item in out.split("\x00"):
        if not item:
            continue
        meta, sep, path = item.partition("\t")
        fields = meta.split()
        if not sep or len(fields) != 4:
            raise RuntimeError("无法解析 git ls-tree 输出: %s" % item[:100])
        if fields[1] != "blob":
            continue
        if not re.fullmatch(r"[0-9a-f]{40}", fields[2]) or not fields[3].isdigit():
            raise RuntimeError("无法解析 git ls-tree 输出: %s" % item[:100])
        entries[path] = (fields[0], fields[2], int(fields[3]))
    return entries


def _cat_blobs(repo_root, oids):
    if not oids:
        return {}
    data = ("\n".join(oids) + "\n").encode("utf-8")
    out, err = _git_run(["cat-file", "--batch"], repo_root, data)
    if out is None:
        raise RuntimeError("无法读取 Git 对象内容（git cat-file --batch 失败）: %s" % err)
    blobs = {}
    pos = 0
    for oid in oids:
        nl = out.find(b"\n", pos)
        if nl < 0:
            raise RuntimeError("无法解析 git cat-file --batch 输出: %s" % oid)
        header = out[pos:nl].decode("utf-8", "replace").split()
        if len(header) < 3 or header[1] != "blob":
            raise RuntimeError("Git 对象无效或缺失: %s" % oid)
        size = int(header[2])
        start = nl + 1
        end = start + size
        if end > len(out):
            raise RuntimeError("Git 对象内容不完整: %s" % oid)
        blobs[header[0]] = out[start:end]
        pos = end + 1
    return blobs


def _parse_lfs_pointer(content):
    if not content.startswith(LFS_POINTER_HEADER):
        return None
    try:
        text = content.decode("ascii")
    except UnicodeDecodeError as exc:
        raise RuntimeError("LFS 指针不是有效 ASCII") from exc
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or lines[0] != LFS_POINTER_HEADER.decode():
        raise RuntimeError("LFS 指针 version 行无效")
    oids, sizes = [], []
    for line in lines[1:]:
        key, sep, value = line.partition(" ")
        if not sep:
            raise RuntimeError("LFS 指针行格式错误: %r" % line)
        if key == "oid":
            if not re.fullmatch(r"sha256:[0-9a-f]{64}", value):
                raise RuntimeError("LFS 指针 oid 格式错误")
            oids.append(value[7:])
        elif key == "size":
            if not re.fullmatch(r"[0-9]+", value):
                raise RuntimeError("LFS 指针 size 格式错误")
            sizes.append(int(value))
        else:
            raise RuntimeError("LFS 指针包含不支持的字段: %s" % key)
    if len(oids) != 1 or len(sizes) != 1:
        raise RuntimeError("LFS 指针 oid/size 必须各唯一")
    return oids[0], sizes[0]


def _group_path(rel_path):
    parts = rel_path.split("/")
    return "/".join(parts[:2]) if len(parts) >= 2 else parts[0]


def build_agent_files(records, repo_root, ref=None, skill_version=None):
    """返回 (payloads, head_records)；不修改入参，head_records 的 size 以 ref 实际大小为准。"""
    repo_path = Path(repo_root)
    ref = ref or _head_ref(repo_path)
    if not re.fullmatch(r"[0-9a-f]{40}", ref):
        raise RuntimeError("Agent 索引 ref 应为 40 位小写十六进制 Git HEAD: %r" % ref)
    skill_version = skill_version or _read_skill_version(repo_path)
    objects = _head_entries(repo_path, ref)
    selected = []
    for r in sorted(records, key=lambda x: x["path"]):
        entry = objects.get("docs/" + r["path"])
        if entry is None:
            raise RuntimeError(
                "Git ref %s 缺少下载文件 %s：请先本地 commit 新附件后再生成固定版本索引"
                % (ref, r["path"]))
        if entry[0] == "120000":
            raise RuntimeError(
                "Git ref %s 中 %s 为符号链接（mode 120000），不能作为 blob 发布"
                % (ref, r["path"]))
        selected.append((r, entry))
    candidates = sorted({
        blob_oid for _, (_, blob_oid, blob_size) in selected
        if blob_size <= POINTER_MAX_BYTES
    })
    blobs = _cat_blobs(repo_path, candidates)

    group_files = {}
    head_records = []
    for r, (_, blob_oid, blob_size) in selected:
        parsed = None
        if blob_oid in blobs:
            try:
                parsed = _parse_lfs_pointer(blobs[blob_oid])
            except RuntimeError as exc:
                raise RuntimeError("%s: %s" % (r["path"], exc)) from exc
        if parsed:
            lfs_sha, size = parsed
            oid = "sha256:" + lfs_sha
        else:
            size = blob_size
            oid = "git:" + blob_oid
        head_records.append(dict(r, size=size))
        group_files.setdefault(_group_path(r["path"]), []).append(
            {"path": r["path"], "size": size, "oid": oid})

    groups = []
    shards = {}
    for group_path in sorted(group_files):
        files = group_files[group_path]
        index = hashlib.sha256(group_path.encode("utf-8")).hexdigest()[:16] + ".json"
        if index in shards:
            raise RuntimeError("Agent 分组索引哈希冲突: %s" % group_path)
        shards[index] = {"schema": 1, "ref": ref, "files": files}
        groups.append({
            "path": group_path, "index": index,
            "count": len(files), "size": sum(f["size"] for f in files),
        })
    payloads = {
        "version.json": {"schema": 1, "ref": ref, "skill": skill_version},
        "catalog.json": {"schema": 1, "ref": ref, "groups": groups},
    }
    payloads.update(shards)
    return payloads, head_records


def write_agent_index(site_dir, records, repo_root, ref=None, skill_version=None):
    """写入 site/agent/* 并返回 (agent_dir, head_records)；不修改入参 records。"""
    payloads, head_records = build_agent_files(
        records, repo_root, ref=ref, skill_version=skill_version)
    agent_dir = Path(site_dir) / "agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    for old in agent_dir.glob("*.json"):
        if old.name not in payloads and old.is_file():
            old.unlink()
    for name, payload in payloads.items():
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
        with (agent_dir / name).open("w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    return str(agent_dir), head_records


def _resolve_dir(config, key):
    value = Path(config[key])
    if value.is_absolute():
        return value
    cfg_file = getattr(config, "config_file_path", None)
    base = Path(cfg_file).parent if cfg_file else Path.cwd()
    return (base / value).resolve()


# 构建期内存生成的轻量附件索引页（不写入 docs/、不进侧栏，供全站搜索检索附件文件名）
VIRTUAL_INDEX_PAGES = (
    ("材化部课程", "附件索引-课程.md", "课程资料附件索引"),
    ("材化部书籍", "附件索引-书籍.md", "书籍附件索引"),
    ("材化部资料", "附件索引-资料.md", "事务与资料附件索引"),
)


def _fmt_mib(size):
    return "{:.1f} MiB".format((size or 0) / 1048576.0)


def render_attachment_index_markdown(category, title, records):
    """按二级分组渲染附件索引（每个分组一个锚点 + 折叠列表），便于搜索结果定位。"""
    from urllib.parse import quote
    lines = [
        "# %s" % title,
        "",
        "> 本页由构建脚本自动汇总（不存放附件本体），用于全站搜索检索附件文件名；勾选打包下载请前往 [下载中心](下载中心.md)。",
        "",
    ]
    groups = {}
    for r in records:
        parts = r["path"].split("/")
        key = "/".join(parts[:2]) if len(parts) >= 2 else category
        groups.setdefault(key, []).append(r)
    for key in sorted(groups):
        items = groups[key]
        total = sum(i["size"] for i in items)
        sub = key.split("/", 1)[1] if "/" in key else key
        safe_id = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "-", sub).strip("-").lower()
        lines.append('<h2 id="%s">%s（%d 个文件，%s）</h2>' % (safe_id, sub.replace("<", "&lt;").replace(">", "&gt;"), len(items), _fmt_mib(total)))
        lines.append("")
        qpath = quote(key, safe="/")
        lines.append("- [在下载中心勾选 %s](下载中心.md?path=%s)" % (sub, qpath))
        lines.append("- 明细（含大小，点文件名前往 GitHub 查看）：")
        lines.append("")
        lines.append('<details markdown="1"><summary>展开 %d 个文件</summary>' % len(items))
        lines.append("")
        for item in sorted(items, key=lambda x: x["path"]):
            rel = item["path"][len(key) + 1:] if item["path"].startswith(key + "/") else item["path"]
            url = item["source"]
            lines.append("- [%s](%s) %s" % (rel.replace("`", "'"), url, _fmt_mib(item["size"])))
        lines.append("")
        lines.append("</details>")
        lines.append("")
    return "\n".join(lines) + "\n"


def on_files(files, config, **kwargs):
    """在内存中注入 3 个 NOT_IN_NAV 的虚拟 Markdown 索引页，让 Material 全站搜索覆盖附件文件名。"""
    from mkdocs.structure.files import File, InclusionLevel
    docs_dir = _resolve_dir(config, "docs_dir")
    cfg_file = getattr(config, "config_file_path", None)
    repo_root = Path(cfg_file).parent if cfg_file else Path.cwd()
    owner, repo, branch = _resolve_repo(
        repo_url=getattr(config, "repo_url", None), repo_root=repo_root)
    records = build_file_records(docs_dir, repo_root, owner=owner, repo=repo, branch=branch)
    for category, filename, title in VIRTUAL_INDEX_PAGES:
        sub = [r for r in records if r["path"].split("/", 1)[0] == category]
        md = render_attachment_index_markdown(category, title, sub)
        files.append(File.generated(
            config, filename, content=md, inclusion=InclusionLevel.NOT_IN_NAV))
    return files


def on_post_build(config, **kwargs):
    docs_dir = _resolve_dir(config, "docs_dir")
    site_dir = _resolve_dir(config, "site_dir")
    cfg_file = getattr(config, "config_file_path", None)
    repo_root = Path(cfg_file).parent if cfg_file else Path.cwd()
    try:
        repo_url = config["repo_url"]
    except (KeyError, TypeError):
        repo_url = None
    owner, repo, branch = _resolve_repo(repo_url=repo_url, repo_root=repo_root)
    records = build_file_records(docs_dir, repo_root, owner=owner, repo=repo, branch=branch)
    agent_dir, records = write_agent_index(site_dir, records, repo_root)
    out_path = write_downloads_json(site_dir, records)
    total = sum(r["size"] for r in records)
    print("[downloads] {} 个文件，共 {:.2f} MiB → {}".format(
        len(records), total / 1048576.0, out_path))
    print("[agent] {} 个分组，{} 个文件 → {}".format(
        len({_group_path(r["path"]) for r in records}), len(records), agent_dir))
    return config
