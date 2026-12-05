#!/usr/bin/env python3
"""把 docs/presentation.html 打包成单文件离线版。

所有 ``assets/`` 图片（``<img src>`` 与 CSS ``url(...)``）都内联为 base64
data URI，输出 ``docs/presentation_offline.html``，便于无网络/拷给别人时直接打开。

用法::

    python benchmark/build_offline_deck.py
"""
from __future__ import annotations

import base64
import mimetypes
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
SRC = DOCS / "presentation.html"
DST = DOCS / "presentation_offline.html"


def main() -> None:
    html = SRC.read_text(encoding="utf-8")
    cache: dict[str, str] = {}

    def data_uri(rel: str) -> str:
        if rel not in cache:
            path = DOCS / rel
            if not path.is_file():
                raise FileNotFoundError(f"deck 引用的资源不存在: {path}")
            mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            cache[rel] = f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        return cache[rel]

    # <img src="assets/..."> 等属性
    html = re.sub(
        r'(src=")(assets/[^"]+)(")',
        lambda m: f"{m.group(1)}{data_uri(m.group(2))}{m.group(3)}",
        html,
    )
    # CSS url("assets/...") / url(assets/...)
    html = re.sub(
        r'url\(["\']?(assets/[^"\')]+)["\']?\)',
        lambda m: f'url("{data_uri(m.group(1))}")',
        html,
    )

    DST.write_text(html, encoding="utf-8")
    print(f"wrote {DST.relative_to(DOCS.parent)} "
          f"({DST.stat().st_size / 1e6:.1f} MB, {len(cache)} assets inlined)")


if __name__ == "__main__":
    main()
