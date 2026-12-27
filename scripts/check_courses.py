# -*- coding: utf-8 -*-
"""检查 docs/材化部课程/ 各课程 README 的结构、下载链接与首页课程登记。

用法（仓库根目录或任意目录）:
    python scripts/check_courses.py

检查项:
  1. 每个课程目录有 README.md，H1 与目录名一致，必需小节齐全。
  2. 相关链接含返回总览（../..#苏大材化课程）与补充/纠正资料（../../提交指南.md）。
  3. 资料下载：有附件课程按 URL 校验下载中心链接的 path 指向本课程目录、
     GitHub 备用链接目标在仓库内存在；无附件课程明示「暂无附件」且不含
     下载中心链接或指向本课程的 GitHub 链接。不校验链接文字的固定措辞。
  4. 相对链接目标存在。
  5. 首页 docs/README.md 中每门课程按路径在「课程卡片」(HTML href) 与
     「分类列表」(Markdown 列表项链接) 两处登记；按路径匹配，兼容显示别名
     与无链接的文字占位（如 综合实验）；首页课程链接必须指向存在的目录。
  5b. 单一来源一致性：data/courses.json 与课程目录集合一致；首页受控区块
     （卡片、分类列表、筛选标签、课程数量）与 data/courses.json 完全同步；
     首页不再残留与当前课程数不符的「共 N 门课程」硬编码提示。
  6. 文件夹架构顶层条目与实际目录树一致（仅告警）。

附件判定忽略 README.md、index.md、隐藏文件/目录/缓存，以及仅含 .md 的目录。

退出码: 0 = 通过（可含告警）; 1 = 存在错误。
"""
import os
import re
import sys
import urllib.parse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
BASE = os.path.join(DOCS, "材化部课程")
HOMEPAGE = os.path.join(DOCS, "README.md")
COURSE_PREFIX = "材化部课程/"
GITHUB_REPO = "https://github.com/Wechsels/Full-Guide-of-CCCEMS-Soochow-University/"

REQUIRED_SECTIONS = ["## 学习建议", "## 文件夹架构", "## 资料说明", "## 资料下载", "## 相关链接"]
RETURN_LINK = "- 返回[苏大材化课程总览](../..#苏大材化课程)"
SUBMIT_LINK = "- [补充或纠正资料](../../提交指南.md)"
IGNORED_MD = {"readme.md", "index.md"}
IGNORED_CACHE = {"__pycache__", "thumbs.db", "desktop.ini"}

DL_CENTER_RE = re.compile(r"\]\((?:\.\./)+下载中心\.md\?path=([^)]+)\)")
GITHUB_LINK_RE = re.compile(re.escape(GITHUB_REPO) + r"(?:tree|blob)/main/([^)\s#?]+)")


def is_ignored(name):
    low = name.lower()
    return name.startswith(".") or low in IGNORED_CACHE


def has_attachments(root):
    """忽略 README.md、index.md、隐藏文件/缓存与纯 .md 目录后是否仍有附件。"""
    for _, dirnames, filenames in os.walk(root):
        dirnames[:] = [dn for dn in dirnames if not is_ignored(dn)]
        for fn in filenames:
            if is_ignored(fn):
                continue
            low = fn.lower()
            if low in IGNORED_MD or low.endswith(".md"):
                continue
            return True
    return False


def top_level_entries(root):
    """课程目录下除 README.md / index.md / 隐藏缓存外的顶层条目（目录带斜杠）。"""
    out = []
    for e in sorted(os.listdir(root)):
        if is_ignored(e) or e.lower() in IGNORED_MD:
            continue
        p = os.path.join(root, e)
        if os.path.isdir(p):
            out.append(e + "/")
        elif not e.lower().endswith(".md"):
            out.append(e)
    return out


def tree_top_level(text):
    """从「文件夹架构」代码块中解析顶层条目名；无代码块返回 None。"""
    m = re.search(r"## 文件夹架构\s*```\s*(.*?)```", text, re.S)
    if not m:
        return None
    names = []
    for line in m.group(1).splitlines():
        mm = re.match(r"^[├└]──\s+(.+)$", line)
        if not mm:
            continue
        rest = mm.group(1).strip()
        name = re.split(r"\s{2,}|\s+#", rest)[0].strip().rstrip("/")
        if name and not is_ignored(name) and name.lower() not in IGNORED_MD:
            names.append(name)
    return names


def repo_path_exists(rel_path):
    return os.path.exists(os.path.normpath(os.path.join(ROOT, rel_path)))


def check_course(d, issues, warnings):
    p = os.path.join(BASE, d)
    rp = os.path.join(p, "README.md")
    if not os.path.exists(rp):
        issues.append((d, "缺少 README.md"))
        return
    text = open(rp, encoding="utf-8").read()
    has_att = has_attachments(p)
    actual = top_level_entries(p)

    # 1. 结构
    m = re.search(r"^# (.+)$", text, re.M)
    if not m or m.group(1).strip() != d:
        issues.append((d, "H1 标题应与目录名一致"))
    for sec in REQUIRED_SECTIONS:
        if sec not in text:
            issues.append((d, "缺少小节 %s" % sec))

    # 2. 相关链接
    if RETURN_LINK not in text:
        issues.append((d, "相关链接缺少返回总览链接"))
    if SUBMIT_LINK not in text:
        issues.append((d, "相关链接缺少「补充或纠正资料」链接"))

    # 3. 资料下载（按 URL/路径而非链接文字校验）
    dl_m = re.search(r"## 资料下载(.*?)(?=## |\Z)", text, re.S)
    dl_sec = dl_m.group(1) if dl_m else ""
    dl_paths = [urllib.parse.unquote(x) for x in DL_CENTER_RE.findall(dl_sec)]
    own_github_prefix = "docs/" + COURSE_PREFIX + d
    github_paths = [urllib.parse.unquote(x) for x in GITHUB_LINK_RE.findall(text)]

    if has_att:
        if not dl_paths:
            issues.append((d, "有附件但资料下载缺少下载中心链接"))
        elif COURSE_PREFIX + d not in dl_paths:
            issues.append((d, "下载中心链接 path 与实际课程目录不符"))
        own_gh = [gp for gp in github_paths if gp == own_github_prefix or gp.startswith(own_github_prefix + "/")]
        if not own_gh:
            issues.append((d, "有附件但缺少指向本课程的 GitHub 备用链接"))
    else:
        if "暂无附件" not in dl_sec:
            issues.append((d, "无附件但资料下载未明示「暂无附件」"))
        if dl_paths:
            issues.append((d, "无附件却提供下载中心链接"))
        if any(gp == own_github_prefix or gp.startswith(own_github_prefix + "/") for gp in github_paths):
            issues.append((d, "无附件但资料下载仍含 GitHub 课程链接"))

    for gp in github_paths:
        if not repo_path_exists(gp):
            issues.append((d, "GitHub 链接目标不存在: %s" % gp))

    # 4. 相对链接目标存在性
    for lm in re.finditer(r"\[[^\]]*\]\(([^)]+)\)", text):
        tgt = lm.group(1).strip()
        if tgt.startswith(("http://", "https://", "mailto:", "#")):
            continue
        path = tgt.split("#", 1)[0].split("?", 1)[0]
        if not path:
            continue
        if not os.path.exists(os.path.normpath(os.path.join(p, path))):
            issues.append((d, "相对链接目标不存在: %s" % tgt))

    # 5. 文件夹架构顶层条目一致性（仅告警）
    ttl = tree_top_level(text)
    if ttl is not None:
        actual_plain = {e.rstrip("/") for e in actual}
        tree_plain = set(ttl)
        missing = actual_plain - tree_plain
        extra = tree_plain - actual_plain
        if missing:
            warnings.append((d, "文件夹架构未列出实际顶层条目: %s" % ", ".join(sorted(missing))))
        if extra:
            warnings.append((d, "文件夹架构出现不存在条目: %s" % ", ".join(sorted(extra))))


def check_homepage(dirs, issues):
    """按路径检查首页课程卡片与分类列表两处登记（不依赖 HTML 类名）。"""
    if not os.path.exists(HOMEPAGE):
        issues.append(("首页", "缺少 docs/README.md"))
        return
    text = open(HOMEPAGE, encoding="utf-8").read()

    def norm(target):
        t = target.strip().split("#", 1)[0].split("?", 1)[0].rstrip("/")
        if t.startswith("./"):
            t = t[2:]
        return urllib.parse.unquote(t)

    # 登记处 1：HTML 链接 href（课程卡片）
    html_paths = {
        norm(x) for x in re.findall(r'href="([^"]*材化部课程/[^"]+)"', text)
    }
    # 登记处 2：Markdown 列表项链接（各分类课程列表）
    list_paths = set()
    for lm in re.finditer(r"^\s*[-*]\s+\[[^\]]+\]\(([^)]+)\)", text, re.M):
        t = norm(lm.group(1))
        if t.startswith(COURSE_PREFIX):
            list_paths.add(t)

    for d in dirs:
        expected = COURSE_PREFIX + d
        if expected not in html_paths:
            issues.append((d, "首页课程卡片未登记该课程路径"))
        if expected not in list_paths:
            issues.append((d, "首页分类列表未登记该课程路径"))

    # 首页出现的所有课程路径都必须指向存在的目录/文件
    all_refs = set(html_paths) | set(list_paths)
    for lm in re.finditer(r"\]\((材化部课程/[^)]+)\)", text):
        all_refs.add(norm(lm.group(1)))
    for ref in sorted(all_refs):
        if not ref.startswith(COURSE_PREFIX):
            continue
        if not os.path.exists(os.path.normpath(os.path.join(DOCS, ref))):
            issues.append(("首页", "课程链接指向不存在的路径: %s" % ref))


def check_single_source(dirs, issues):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "sync_courses", os.path.join(ROOT, "scripts", "sync_courses.py"))
    sync_courses = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sync_courses)
    try:
        data = sync_courses.load_data()
    except Exception as exc:  # noqa: BLE001 - 转成检查错误报告
        issues.append(("数据源", "data/courses.json 无效: %s" % exc))
        return
    data_dirs = {c["path"].split("/", 1)[1] for c in data["courses"]}
    for missing in sorted(set(dirs) - data_dirs):
        issues.append(("数据源", "目录 %s 未写入 data/courses.json" % missing))
    for extra in sorted(data_dirs - set(dirs)):
        issues.append(("数据源", "data/courses.json 中的目录不存在: %s" % extra))
    if not os.path.exists(HOMEPAGE):
        return
    with open(HOMEPAGE, encoding="utf-8") as f:
        text = f.read()
    try:
        drifted = sync_courses.diff_drift(text, data)
    except Exception as exc:  # noqa: BLE001
        issues.append(("首页", "课程区块标记无效: %s" % exc))
        return
    if drifted:
        issues.append(("首页", "课程区块与 data/courses.json 不同步: %s（运行 python scripts/sync_courses.py）" % ", ".join(drifted)))
    for m in re.finditer(r"共\s*(\d+)\s*门课程", text):
        if int(m.group(1)) != len(data["courses"]):
            issues.append(("首页", "课程数量提示不一致: 「%s」应为 %d 门" % (m.group(0), len(data["courses"]))))


def main():
    if not os.path.isdir(BASE):
        print("找不到课程目录: %s" % BASE)
        return 1
    issues, warnings = [], []
    dirs = [d for d in sorted(os.listdir(BASE)) if os.path.isdir(os.path.join(BASE, d))]
    for d in dirs:
        check_course(d, issues, warnings)
    check_homepage(dirs, issues)
    check_single_source(dirs, issues)

    print("课程目录总数: %d" % len(dirs))
    print("错误: %d | 告警: %d" % (len(issues), len(warnings)))
    if issues:
        print("\n== 错误 ==")
        for d, msg in issues:
            print("  [%s] %s" % (d, msg))
    if warnings:
        print("\n== 告警 ==")
        for d, msg in warnings:
            print("  [%s] %s" % (d, msg))
    if not issues and not warnings:
        print("全部通过 ✓")
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
