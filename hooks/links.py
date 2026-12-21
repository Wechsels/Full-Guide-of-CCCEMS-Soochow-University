#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MkDocs 站内链接解析 hook（构建期兜底，不改写源 Markdown）。

解决的问题：
  1. 裸目录链接（如 [无机化学](材化部课程/无机化学)、返回锚点 ../..#苏大材化课程、
     返回上级目录 .. 等）：MkDocs 只按原样保留（unrecognized relative link），
     在 use_directory_urls 下从非 README 页面（渲染 URL 多一层目录）点击会解析到
     错误层级。本 hook 按源文件位置解析到目录首页（README.md / index.md），
     并用 MkDocs 自身的相对 URL 规则生成链接。
  2. 站点未收录的附件（被 exclude 插件排除的 PDF 等二进制资料，例如推免通知的
     5 个 PDF）：原样相对链接在站点上会 404。本 hook 将其改写为 GitHub 仓库资源
     地址（blob 页面，兼容 Git LFS 指针仓库）。
  3. Markdown 正文中内嵌的原始 HTML <a href>/<img src>（MkDocs 的链接处理只覆盖
     Markdown 语法生成的元素）：在 on_page_content 中对同一类链接做兜底解析。

不改写任何源文件；MkDocs 原生能解析的链接（.md、图片、已收录静态文件、外链、
页内锚点、带 query 的下载中心链接等）不介入。

启用：mkdocs.yml 的 hooks 中加入 hooks/links.py
"""

import os
import posixpath
import re
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from mkdocs import utils as mkdocs_utils
from mkdocs.structure import pages as _mkdocs_pages

# 与 mkdocs.yml exclude 插件排除的二进制附件扩展名对齐（站点不收录，需指向仓库）
ATTACHMENT_EXTENSIONS = frozenset(
    ".pdf .mp3 .doc .docx .ppt .pptx .mp4 .wmv .rar .zip .z01 .z02 .z03 "
    ".xlsx .exe .rtf .psd .m4a .dotx .tif".split()
)
DIR_INDEX_NAMES = ("README.md", "index.md")
_DOCUMENT_EXTENSIONS = frozenset({".md", ".markdown"})
_AMP_SUBSTITUTE = getattr(_mkdocs_pages, "AMP_SUBSTITUTE", "&#45;")

# Markdown 转 HTML 后，正文内嵌原始 HTML 的 <a>/<img> 标签与 href/src 属性
_HTML_TAG_RE = re.compile(r"<(?:a|img)\b[^>]*>", re.IGNORECASE | re.DOTALL)
_HTML_ATTR_RE = re.compile(r"(\b(?:href|src)\s*=\s*)([\"'])(.*?)\2", re.IGNORECASE | re.DOTALL)


def _cfg(config, key, default=None):
    """兼容 dict 与 MkDocsConfig 属性访问读取配置项。"""
    try:
        value = config[key]
    except (KeyError, TypeError):
        value = getattr(config, key, default)
    return default if value is None else value


def _target_uri(src_uri, path):
    """按 MkDocs 规则，把当前源文件内的相对 path 解析为 docs 根相对 posix 路径。"""
    return posixpath.normpath(posixpath.join(posixpath.dirname(src_uri), path).lstrip("/"))


def _within_docs(target_uri):
    return target_uri not in ("..", "") and not target_uri.startswith("../")


def _dir_index_file(files, target_uri):
    """在 files 集合中查找目录首页：README.md 优先，其次 index.md。"""
    base = "" if target_uri in (".", "") else target_uri
    for name in DIR_INDEX_NAMES:
        cand = posixpath.normpath(posixpath.join(base, name)) if base else name
        f = files.get_file_from_path(cand)
        if f is not None and f.inclusion.is_included():
            return f
    return None


def _repo_base_url(config):
    """返回规范化后的仓库根地址（去掉 .git/尾部斜杠）；无法确定时返回 None。"""
    repo_url = str(_cfg(config, "repo_url", "") or "").strip().rstrip("/")
    if repo_url.endswith(".git"):
        repo_url = repo_url[:-4]
    if repo_url.startswith(("http://", "https://")):
        return repo_url
    env_repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    if env_repo and "/" in env_repo:
        return "https://github.com/" + env_repo.strip("/")
    return None


def _docs_prefix_and_branch(config):
    """从 edit_uri（形如 edit/main/docs/）解析分支与 docs 路径前缀。"""
    env_branch = os.environ.get("DOWNLOADS_REPO_BRANCH", "").strip()
    branch, prefix = "main", "docs/"
    edit_uri = str(_cfg(config, "edit_uri", "") or "").strip().lstrip("/")
    m = re.match(r"^(?:edit|blob)/([^/]+)/(.+)$", edit_uri)
    if m:
        branch = m.group(1)
        docs_prefix = m.group(2).strip("/")
        prefix = (docs_prefix + "/") if docs_prefix else ""
    if env_branch:
        branch = env_branch
    return prefix, branch


def attachment_blob_url(config, target_uri, anchor=""):
    """生成被排除附件的 GitHub 仓库地址（blob 页面）；无法生成时返回 None。"""
    base = _repo_base_url(config)
    if not base:
        return None
    docs_prefix, branch = _docs_prefix_and_branch(config)
    git_path = docs_prefix + target_uri
    url = "%s/blob/%s/%s" % (base, branch, quote(git_path, safe="/"))
    if anchor:
        url += "#" + anchor
    return url


def resolve_relative_url(url, *, src_uri, page_url, files, config, register_anchor=None,
                         raw_html=False):
    """尝试兜底解析一个相对链接，返回新 URL；无需处理或无法解析时返回 None。

    raw_html=False（Markdown 语法生成的链接）：只处理 MkDocs 原生解析不了的
    裸目录链接与被排除附件，其余（.md、已收录静态文件）交给 MkDocs 原生解析。
    raw_html=True（正文内嵌原始 HTML 的 <a>/<img>）：MkDocs 不处理这类链接，
    因此连 .md 与已收录静态文件也一并按源文件位置解析为页面相对 URL。
    """
    if not url or url.startswith(("/", "\\", "#")):
        return None
    if _AMP_SUBSTITUTE and _AMP_SUBSTITUTE in url:
        return None
    scheme, netloc, path, query, anchor = urlsplit(url)
    if scheme or netloc or not path:
        return None
    path = unquote(path)

    target_uri = _target_uri(src_uri, path)
    if not _within_docs(target_uri):
        return None

    ext = posixpath.splitext(target_uri)[1].lower()
    if ext in _DOCUMENT_EXTENSIONS:
        if not raw_html:
            # 交给 MkDocs 原生解析（保留 query/anchor，如 下载中心.md?path=...）
            return None
        target_file = files.get_file_from_path(target_uri)
        if target_file is None or not target_file.inclusion.is_included():
            return None
        new_path = mkdocs_utils.get_relative_url(target_file.url, page_url)
        return urlunsplit(("", "", new_path, query, anchor))

    docs_dir = str(_cfg(config, "docs_dir", "") or "")
    abs_target = os.path.join(docs_dir, *target_uri.split("/")) if docs_dir else ""
    is_dir = (not ext) or bool(abs_target and os.path.isdir(abs_target))

    if is_dir:
        target_file = _dir_index_file(files, target_uri)
        if target_file is None:
            return None
        if anchor and register_anchor is not None:
            register_anchor(target_file, anchor)
        new_path = mkdocs_utils.get_relative_url(target_file.url, page_url)
        return urlunsplit(("", "", new_path, query, anchor))

    if ext in ATTACHMENT_EXTENSIONS:
        existing = files.get_file_from_path(target_uri)
        if existing is not None and existing.inclusion.is_included():
            # 站点会收录该静态文件，交给 MkDocs 原生解析
            return None
        if abs_target and os.path.isfile(abs_target):
            return attachment_blob_url(config, target_uri, anchor)
        return None

    if raw_html:
        target_file = files.get_file_from_path(target_uri)
        if target_file is not None and target_file.inclusion.is_included():
            new_path = mkdocs_utils.get_relative_url(target_file.url, page_url)
            return urlunsplit(("", "", new_path, query, anchor))

    return None


def rewrite_html_links(html, *, src_uri, page_url, files, config):
    """解析正文 HTML 中残留的相对 <a href>/<img src> 链接（原始 HTML 兜底）。"""
    if not html or ("href" not in html.lower() and "src" not in html.lower()):
        return html

    def fix_tag(tag_match):
        tag = tag_match.group(0)

        def fix_attr(attr_match):
            prefix, quote_char, value = attr_match.group(1), attr_match.group(2), attr_match.group(3)
            new_value = resolve_relative_url(
                value, src_uri=src_uri, page_url=page_url, files=files,
                config=config, raw_html=True,
            )
            if new_value is None:
                return attr_match.group(0)
            return "%s%s%s%s" % (prefix, quote_char, new_value, quote_char)

        return _HTML_ATTR_RE.sub(fix_attr, tag)

    return _HTML_TAG_RE.sub(fix_tag, html)


# ─────────────────────────────────────────────────────────────
# 安装 MkDocs Markdown 链接解析兜底（模块加载时执行一次）
# ─────────────────────────────────────────────────────────────
_RELPATH_TREEPROCESSOR = getattr(_mkdocs_pages, "_RelativePathTreeprocessor", None)
if _RELPATH_TREEPROCESSOR is not None and not getattr(
    _RELPATH_TREEPROCESSOR, "_site_links_hook_installed", False
):
    _ORIGINAL_PATH_TO_URL = _RELPATH_TREEPROCESSOR.path_to_url

    def _patched_path_to_url(self, url):
        resolved = resolve_relative_url(
            url,
            src_uri=self.file.src_uri,
            page_url=self.file.url,
            files=self.files,
            config=self.config,
            register_anchor=lambda target_file, anchor: self.links_to_anchors.setdefault(
                target_file, {}
            ).setdefault(anchor, url),
        )
        if resolved is not None:
            return resolved
        return _ORIGINAL_PATH_TO_URL(self, url)

    _RELPATH_TREEPROCESSOR.path_to_url = _patched_path_to_url
    _RELPATH_TREEPROCESSOR._site_links_hook_installed = True


# ─────────────────────────────────────────────────────────────
# MkDocs hook 入口
# ─────────────────────────────────────────────────────────────
def on_page_content(html, page, config, files):
    """对 Markdown 转换后的正文 HTML 做原始内嵌链接兜底解析。"""
    file = page.file
    return rewrite_html_links(
        html, src_uri=file.src_uri, page_url=file.url, files=files, config=config
    )
