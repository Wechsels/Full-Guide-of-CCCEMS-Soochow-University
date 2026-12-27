# -*- coding: utf-8 -*-
"""从单一数据源 data/courses.json 生成并校验 docs/README.md 的课程区块。

用法（仓库根目录）:
    python scripts/sync_courses.py          # 写回 docs/README.md 中的课程区块
    python scripts/sync_courses.py --check  # 只检查是否与数据源一致（漂移则退出 1）

单一数据源约束：
- ``courses`` 中的每条课程对应 ``docs/材化部课程/<目录>`` 下真实存在的课程目录，
  ``name`` 默认等于目录名，``path`` 为 ``材化部课程/<目录>``（不带末尾斜杠）。
- ``placeholders`` 记录尚无独立课程目录的纯文本条目（如「综合实验」），只出现在
  分类列表中，不计入课程数，也不生成课程卡片。
- 所有生成区块均由 ``<!-- COURSES:*:start/end -->`` 标记包裹，其余手写内容保持不变。
"""
import argparse
import html
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "courses.json")
HOMEPAGE = os.path.join(ROOT, "docs", "README.md")
BASE = os.path.join(ROOT, "docs", "材化部课程")


def load_data(path=DATA_PATH):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("data/courses.json version 应为 1")
    cats = data.get("categories")
    if not isinstance(cats, list) or not cats or len(set(cats)) != len(cats):
        raise ValueError("categories 必须是非空且不重复的字符串数组")
    courses = data.get("courses")
    if not isinstance(courses, list) or not courses:
        raise ValueError("courses 必须是非空数组")
    seen_names, seen_paths = set(), set()
    for c in courses:
        if not isinstance(c, dict):
            raise ValueError("courses 元素必须为对象")
        name, cat, p = c.get("name"), c.get("category"), c.get("path")
        if not name or not p or cat not in cats:
            raise ValueError("课程字段无效: %r" % (c,))
        if not p.startswith("材化部课程/") or p != p.rstrip("/") or "//" in p:
            raise ValueError("课程 path 应为 材化部课程/<目录>，实际 %s" % p)
        if "listNote" in c and not isinstance(c["listNote"], str):
            raise ValueError("listNote 必须为字符串: %s" % name)
        if name in seen_names or p in seen_paths:
            raise ValueError("课程名称或路径重复: %s" % name)
        seen_names.add(name)
        seen_paths.add(p)
    for ph in data.get("placeholders", []):
        if ph.get("category") not in cats or not ph.get("name"):
            raise ValueError("占位条目字段无效: %r" % (ph,))
        if ph["name"] in seen_names:
            raise ValueError("占位条目与正式课程重名: %s" % ph["name"])
    orders = [c["cardOrder"] for c in courses if "cardOrder" in c]
    if len(orders) != len(set(orders)):
        raise ValueError("cardOrder 重复")
    return data


def course_dir_names(base=BASE):
    if not os.path.isdir(base):
        return set()
    return {d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))}


def _block(tag, inner):
    return "<!-- %s:start -->\n%s\n<!-- %s:end -->" % (tag, inner, tag)


def render_blocks(data):
    cats = data["categories"]
    courses = data["courses"]
    blocks = {}
    blocks["COURSES:COUNT"] = "共 %d 门课程" % len(courses)

    chips = ['<button type="button" class="course-chip is-active" data-filter="all" aria-pressed="true">全部</button>']
    for cat in cats:
        chips.append(
            '<button type="button" class="course-chip" data-filter="%s" aria-pressed="false">%s</button>'
            % (html.escape(cat, quote=True), html.escape(cat))
        )
    blocks["COURSES:CHIPS"] = "\n".join(chips)

    entries = [(c.get("cardOrder", 1 << 30), c) for c in courses] + [
        (ph.get("cardOrder", 1 << 30), {"placeholder": ph})
        for ph in data.get("placeholders", [])
    ]

    cards = []
    for cat in cats:
        group = [
            item for _, item in sorted(
                [e for e in entries if e[1].get("category", e[1].get("placeholder", {}).get("category")) == cat],
                key=lambda e: e[0],
            )
        ]
        if not group:
            continue
        cards.append("<!-- %s -->" % cat)
        for c in group:
            if "placeholder" in c:
                ph = c["placeholder"]
                name = html.escape(ph["name"], quote=True)
                tag = html.escape(ph.get("tag", cat), quote=True)
                cards.append(
                    '<li class="course-card course-card--empty" data-category="%s" data-name="%s">'
                    '<span class="course-card__link"><span class="course-card__name">%s</span>'
                    '<span class="course-card__cat">%s</span></span></li>'
                    % (html.escape(cat, quote=True), name, name, tag)
                )
            else:
                name = html.escape(c["name"], quote=True)
                path = html.escape(c["path"], quote=True)
                tag = html.escape(c.get("tag", cat), quote=True)
                cards.append(
                    '<li class="course-card" data-category="%s" data-name="%s">'
                    '<a class="course-card__link" href="%s">'
                    '<span class="course-card__name">%s</span>'
                    '<span class="course-card__cat">%s</span></a></li>'
                    % (html.escape(cat, quote=True), name, path, name, tag)
                )
        cards.append("")
    blocks["COURSES:CARDS"] = "\n".join(cards).rstrip("\n")

    for cat in cats:
        rows = [(c.get("listOrder", 1 << 30), "- [%s](%s)%s" % (c["name"], c["path"], c.get("listNote", "")))
                for c in courses if c["category"] == cat]
        for ph in data.get("placeholders", []):
            if ph["category"] == cat:
                rows.append((ph.get("listOrder", 1 << 30), "- %s%s" % (ph["name"], ph.get("note", ""))))
        blocks["COURSES:LIST:" + cat] = "\n".join(line for _, line in sorted(rows, key=lambda r: r[0]))
    return blocks


def _replace_block(text, tag, content):
    pattern = re.compile(
        r"(<!--\s*" + re.escape(tag) + r":start\s*-->[ \t]*\n)(.*?)(\n[ \t]*<!--\s*"
        + re.escape(tag) + r":end\s*-->)",
        re.S,
    )
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise ValueError("标记 %s 应恰好出现一对多行区块，实际 %d 对" % (tag, len(matches)))
    return pattern.sub(lambda m: m.group(1) + content + m.group(3), text, count=1)


def render_homepage(text, data):
    for tag, content in render_blocks(data).items():
        text = _replace_block(text, tag, content)
    return text


def diff_drift(text, data):
    expected = render_homepage(text, data)
    if expected == text:
        return []
    tags = list(render_blocks(data).keys())
    return [tag for tag in tags if _replace_block(text, tag, "") != _replace_block(expected, tag, "")]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只校验不写入")
    args = parser.parse_args(argv)

    data = load_data()
    expected_dirs = {c["path"][len("材化部课程/"):] for c in data["courses"]}
    actual_dirs = course_dir_names()
    if expected_dirs != actual_dirs:
        print("课程数据与 docs/材化部课程/ 目录不一致：")
        for missing in sorted(expected_dirs - actual_dirs):
            print("  数据源有但目录不存在: %s" % missing)
        for extra in sorted(actual_dirs - expected_dirs):
            print("  目录存在但未写入 data/courses.json: %s" % extra)
        return 1

    with open(HOMEPAGE, encoding="utf-8", newline="") as f:
        text = f.read()
    if args.check:
        drifted = diff_drift(text, data)
        if drifted:
            print("docs/README.md 课程区块与 data/courses.json 不同步: %s" % ", ".join(drifted))
            print("请运行: python scripts/sync_courses.py")
            return 1
        print("首页课程区块与 data/courses.json 一致（%d 门课程）✓" % len(data["courses"]))
        return 0

    out = render_homepage(text.replace("\r\n", "\n"), data)
    with open(HOMEPAGE, "w", encoding="utf-8", newline="\n") as f:
        f.write(out)
    print("已同步 %d 门课程到 docs/README.md" % len(data["courses"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
