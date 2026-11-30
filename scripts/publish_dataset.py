"""Publish a flat folder as a public Kaggle Dataset from inside a Kaggle session.

The API token comes from the notebook secret KAGGLE_API_TOKEN (Add-ons -> Secrets) and is passed to the
Kaggle CLI through the environment only; it is never printed or written to disk.

  python scripts/publish_dataset.py --dir /kaggle/working/weights/Qwen3-8B-W8A16 \
      --slug soup-qwen3-8b-w8a16 --title "Qwen3-8B W8A16 GPTQ (soup)" [--private]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--subtitle", default="")
    ap.add_argument("--private", action="store_true")
    a = ap.parse_args()

    from kaggle_secrets import UserSecretsClient
    env = dict(os.environ, KAGGLE_API_TOKEN=UserSecretsClient().get_secret("KAGGLE_API_TOKEN"))
    user = subprocess.run(["kaggle", "config", "view"], env=env, capture_output=True, text=True).stdout
    owner = next((l.split(":", 1)[1].strip() for l in user.splitlines() if l.strip().startswith("- username")), None)
    if not owner:
        sys.exit("cannot determine the Kaggle username from the token")

    d = Path(a.dir)
    subdirs = [p.name for p in d.iterdir() if p.is_dir()]
    if subdirs:
        sys.exit(f"folder must be flat, found subfolders: {subdirs}")
    meta = {"title": a.title, "id": f"{owner}/{a.slug}", "subtitle": a.subtitle,
            "licenses": [{"name": "apache-2.0"}]}
    (d / "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
    cmd = ["kaggle", "datasets", "create", "-p", str(d), "-q"] + ([] if a.private else ["-u"])
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    print(r.stdout[-800:], r.stderr[-800:])
    print(("created" if r.returncode == 0 else "FAILED") + f": https://www.kaggle.com/datasets/{owner}/{a.slug}"
          + (" (private)" if a.private else " (public)"))
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
