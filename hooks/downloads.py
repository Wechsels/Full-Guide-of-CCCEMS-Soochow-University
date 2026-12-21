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

import json
import os
import subprocess
from pathlib import Path
from urllib.parse import quote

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


def write_downloads_json(site_dir, records):
    site_path = Path(site_dir)
    site_path.mkdir(parents=True, exist_ok=True)
    out_path = site_path / "downloads.json"
    payload = json.dumps({"files": records}, ensure_ascii=False, separators=(",", ":"))
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(payload + "\n")
    return str(out_path)


def _resolve_dir(config, key):
    value = Path(config[key])
    if value.is_absolute():
        return value
    cfg_file = getattr(config, "config_file_path", None)
    base = Path(cfg_file).parent if cfg_file else Path.cwd()
    return (base / value).resolve()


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
    out_path = write_downloads_json(site_dir, records)
    total = sum(r["size"] for r in records)
    print("[downloads] {} 个文件，共 {:.2f} MiB → {}".format(
        len(records), total / 1048576.0, out_path))
    return config
