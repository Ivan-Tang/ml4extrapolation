#!/usr/bin/env python3
"""下载 AIA EUV 全日面图（JSOC, drms export+urllib），用于真实 SHARP 的 L3 冕环比对。

需 JSOC 注册邮箱 + 出网（隧道代理）。默认 171Å（冕环最清晰）。

用法（服务器，隧道代理）：
    http_proxy=http://localhost:18899 https_proxy=http://localhost:18899 \
    PYTHONPATH=. python -u -m benchmark.download_aia \
        --email you@x.edu --time 2011-02-15T01:00:00 --wavelength 171 --out <dir>
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--email", required=True)
    p.add_argument("--time", required=True, help="ISO 时刻，如 2011-02-15T01:00:00")
    p.add_argument("--wavelength", default="171", help="171/193/...")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import drms

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    client = drms.Client(email=args.email)
    opener = urllib.request.build_opener()  # 读环境代理

    t = args.time.replace("-", ".").replace("T", "_")  # 2011.02.15_01:00:00
    query = f"aia.lev1_euv_12s[{t}_TAI/12s][{args.wavelength}]{{image}}"
    print(f"=== {query} -> {out} ===", flush=True)
    r = client.export(query, method="url", protocol="fits")
    r.wait()
    if len(r.urls) == 0:
        print("无结果（检查时刻/波段）", flush=True)
        return
    url, fn = r.urls.url[0], r.urls.filename[0]
    dst = out / Path(fn).name
    with opener.open(url, timeout=180) as resp, open(dst, "wb") as f:
        f.write(resp.read())
    print(f"下载 {dst.name} ({dst.stat().st_size // 1024} KB)", flush=True)


if __name__ == "__main__":
    main()
