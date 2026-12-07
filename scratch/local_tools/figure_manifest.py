#!/usr/bin/env python
"""Build a local gallery.html + manifest.json from an output directory (view only; never committed)."""
import argparse
import html
import sys
from pathlib import Path

try:
    from .common import utc_now, write_json
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import utc_now, write_json

EXTS = (".png", ".md", ".json", ".csv")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True, help="directory produced by the tools")
    ap.add_argument("--title", default="PINN scratch figures")
    args = ap.parse_args(argv)
    root = Path(args.out_dir)
    items = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
    manifest = [{"path": str(p.relative_to(root)), "bytes": p.stat().st_size} for p in items]
    write_json(root / "manifest.json", {"created_utc": utc_now(), "root": str(root), "items": manifest})
    cards = []
    for p in items:
        rel = html.escape(str(p.relative_to(root)))
        if p.suffix.lower() == ".png":
            cards.append(f'<figure><img src="{rel}" alt="{rel}"><figcaption>{rel}</figcaption></figure>')
        else:
            cards.append(f'<div class="file"><a href="{rel}">{rel}</a> <small>{p.stat().st_size} B</small></div>')
    page = f"""<!doctype html><meta charset="utf-8"><title>{html.escape(args.title)}</title>
<style>body{{font-family:system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem}}
img{{max-width:100%;border:1px solid #ddd;border-radius:6px}} figure{{margin:1.5rem 0}}
figcaption,.file{{color:#444;font-size:0.9rem;margin:0.3rem 0}}</style>
<h1>{html.escape(args.title)}</h1>
<p>Generated locally — git-ignored. Claim level stays L2; synthetic figures are illustrative, not field evidence.</p>
{''.join(cards)}"""
    (root / "gallery.html").write_text(page, encoding="utf-8")
    print(f"[html] {root / 'gallery.html'}  ({len(items)} items)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
