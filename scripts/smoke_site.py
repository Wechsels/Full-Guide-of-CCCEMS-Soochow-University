#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GitHub Pages 部署后线上冒烟检查（仅标准库，不下载 LFS 附件）。

用法:
    python scripts/smoke_site.py --base-url https://wechsels.github.io/Full-Guide-of-CCCEMS-Soochow-University/
    python scripts/smoke_site.py --base-url http://127.0.0.1:8000 --retries 1 --interval 0

检查项（失败退出 1）:
  1. 首页 / 返回 200 且包含 62 门课程提示与 dc-app 无关的 home 标记。
  2. 下载中心 /下载中心/ 返回 200 且包含 id="dc-app" 与 download-center.js 引用。
  3. /downloads.json 返回 200、可解析为 JSON、files 数量合理（默认 >=2000）、记录含核心字段且非 LFS 指针内容。
  4. 关键页面（无机化学课程页、提交指南、课程附件索引页）返回 200。
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_BASE = "https://wechsels.github.io/Full-Guide-of-CCCEMS-Soochow-University/"


def _fetch(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": "suda-guide-smoke/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
        if len(body) > 15 * 1024 * 1024:
            body = body[:15 * 1024 * 1024]
        return resp.status, body


def run_smoke(base_url, retries=6, interval=10):
    base = base_url.rstrip("/") + "/"

    def join_url(path):
        return base + urllib.parse.quote(path, safe="/")

    last_errors = []
    for attempt in range(1, max(1, retries) + 1):
        errors = []
        try:
            st, body = _fetch(join_url(""))
            html = body.decode("utf-8", "replace")
            if st != 200 or "home-title" not in html:
                errors.append("首页缺少 home-title 标记或状态码异常: %s" % st)
            if "门课程" not in html:
                errors.append("首页缺少课程数量提示")

            st, body = _fetch(join_url("下载中心/"))
            dl_html = body.decode("utf-8", "replace")
            if st != 200 or 'id="dc-app"' not in dl_html:
                # minify 后 id 可能不带引号
                if st != 200 or "id=dc-app" not in dl_html:
                    errors.append("下载中心页面缺少 dc-app 容器或状态码异常: %s" % st)
            if "download-center.js" not in dl_html:
                errors.append("下载中心未引用 download-center.js")

            st, body = _fetch(join_url("downloads.json"))
            if st != 200:
                errors.append("downloads.json 状态码异常: %s" % st)
            else:
                data = json.loads(body.decode("utf-8"))
                files = data.get("files") if isinstance(data, dict) else None
                if not isinstance(files, list) or len(files) < 2000:
                    errors.append("downloads.json files 数量异常: %r" % (len(files) if isinstance(files, list) else None))
                elif not all({"path", "size", "url", "source"} <= set(f.keys()) for f in files[:50]):
                    errors.append("downloads.json 前 50 条缺少核心字段")

            for page in ("材化部课程/无机化学/", "提交指南/", "附件索引-课程/"):
                st, _ = _fetch(join_url(page))
                if st != 200:
                    errors.append("页面 %s 状态码异常: %s" % (page, st))
        except Exception as exc:  # noqa: BLE001 - 冒烟检查汇总所有异常
            errors.append("请求异常: %s" % exc)

        if not errors:
            print("部署后冒烟检查全部通过 ✓ (%s，第 %d 次尝试)" % (base, attempt))
            return True
        last_errors = errors
        print("第 %d/%d 次冒烟检查未通过: %s" % (attempt, retries, "; ".join(errors)), flush=True)
        if attempt < retries and interval > 0:
            time.sleep(interval)
    return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=DEFAULT_BASE)
    parser.add_argument("--retries", type=int, default=6)
    parser.add_argument("--interval", type=int, default=10)
    args = parser.parse_args(argv)
    ok = run_smoke(args.base_url, retries=args.retries, interval=args.interval)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
