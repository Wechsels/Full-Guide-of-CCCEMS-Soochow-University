#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""向后兼容提示：站内链接现由 MkDocs 构建期 hooks/links.py 自动解析。

本脚本仅打印提示并以 0 退出，不读写、不改写任何文件。
"""

import sys


def main() -> None:
    message = (
        "链接已自动解析，直接 mkdocs build 或 mkdocs serve，"
        "无需拷贝 index.md。"
    )
    # Windows 控制台/重定向编码不一致时也不报错
    try:
        print(message)
    except UnicodeEncodeError:
        sys.stdout.buffer.write((message + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
