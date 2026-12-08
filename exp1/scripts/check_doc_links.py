"""检查文档内的代码跳转链接是否仍指向有效行。

链接形如 [eval.py:438](../src/eval.py#L438)，路径相对文档自身解析。脚本核对文件存在、
行号未越界，并打印目标行，便于人工确认符号是否对得上。任一链接失效即非零退出。

用法示例
    cd exp1
    python -m scripts.check_doc_links
    python -m scripts.check_doc_links --doc ../REPORT/验收操作.md
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

LINK = re.compile(r"\[([^\]]+)\]\(([^)#]+)#L(\d+)\)")
SUSPICIOUS = {"", ")", "```", "]", "}"}


def check(doc: Path) -> int:
    """逐条核对链接，返回失效条数。"""
    text = doc.read_text(encoding="utf-8")
    failures = 0
    for text_label, raw_path, raw_line in LINK.findall(text):
        target = (doc.parent / raw_path).resolve()
        line = int(raw_line)
        if not target.is_file():
            print(f"FAIL 文件不存在  {text_label}  {raw_path}")
            failures += 1
            continue
        lines = target.read_text(encoding="utf-8").split("\n")
        if line > len(lines):
            print(f"FAIL 行号越界  {text_label}  {raw_path}:{line}，共 {len(lines)} 行")
            failures += 1
            continue
        content = lines[line - 1].strip()
        if content in SUSPICIOUS:
            print(f"WARN 目标行为空或标点  {text_label}  {raw_path}:{line}")
            failures += 1
            continue
        print(f"OK   {text_label:24} {raw_path}:{line}  {content[:60]}")
    print(f"\n共 {len(LINK.findall(text))} 条链接，失效 {failures} 条")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="核对文档中的代码跳转链接")
    parser.add_argument("--doc", type=Path, default=Path("../REPORT/验收操作.md"))
    args = parser.parse_args()
    doc = args.doc if args.doc.is_absolute() else (Path(__file__).resolve().parents[1] / args.doc)
    return 1 if check(doc.resolve()) else 0


if __name__ == "__main__":
    sys.exit(main())
