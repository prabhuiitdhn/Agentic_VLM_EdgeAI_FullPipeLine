"""Pull LIVE openings from companies' public applicant-tracking APIs (Greenhouse / Lever / Ashby) and filter them.

    python scripts/find_jobs.py                       # Europe + remote, relevant titles
    python scripts/find_jobs.py --all-regions         # everywhere
    python scripts/find_jobs.py --keywords "perception|sensor fusion" --csv outputs/jobs.csv

Only public job-board endpoints are used (no login, no scraping of social networks). Boards change daily: re-run weekly.
Add or remove companies in BOARDS. A board that returns 404 is simply skipped (the company uses another system).
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import requests

BOARDS = [  # (system, slug)
    ("greenhouse", "helsing"), ("greenhouse", "scaleai"), ("greenhouse", "nuro"), ("greenhouse", "anthropic"),
    ("greenhouse", "torcrobotics"), ("greenhouse", "waymo"), ("greenhouse", "figureai"),
    ("lever", "palantir"), ("lever", "zoox"),
    ("ashby", "openai"), ("ashby", "perplexity"), ("ashby", "cohere"), ("ashby", "elevenlabs"),
    ("ashby", "wayve"), ("ashby", "helsing"),
]
DEFAULT_KEYWORDS = (r"forward[- ]deployed|deployment (engineer|strategist)|computer vision|perception|machine vision|"
                    r"vision[- ]language|\bVLM\b|multimodal|on-device|edge (ai|ml|inference)|embedded (ml|ai)|"
                    r"inference (engineer|optim)|model optimi[sz]ation|sensor fusion|autonomy")
EUROPE = (r"London|\bUK\b|United Kingdom|Munich|München|Berlin|Germany|Paris|France|Amsterdam|Netherlands|Zurich|Switzerland|"
          r"Dublin|Ireland|Stockholm|Sweden|Warsaw|Poland|Madrid|Spain|Europe|EMEA|Remote|Lisbon|Copenhagen|Denmark|Oslo|"
          r"Vienna|Austria|Helsinki|Barcelona|Milan|Italy")


def fetch(system: str, slug: str) -> list[dict]:
    if system == "greenhouse":
        r = requests.get(f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs", timeout=25)
        r.raise_for_status()
        return [{"company": slug, "title": j["title"], "location": (j.get("location") or {}).get("name", ""), "url": j["absolute_url"]}
                for j in r.json()["jobs"]]
    if system == "lever":
        r = requests.get(f"https://api.lever.co/v0/postings/{slug}", params={"mode": "json"}, timeout=25)
        r.raise_for_status()
        return [{"company": slug, "title": j["text"], "location": (j.get("categories") or {}).get("location", ""), "url": j["hostedUrl"]}
                for j in r.json()]
    r = requests.get(f"https://api.ashbyhq.com/posting-api/job-board/{slug}", timeout=25)
    r.raise_for_status()
    return [{"company": slug, "title": j["title"], "location": j.get("location", ""), "url": j.get("jobUrl", "")} for j in r.json()["jobs"]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keywords", default=DEFAULT_KEYWORDS, help="regex matched against the job title")
    ap.add_argument("--all-regions", action="store_true", help="do not restrict to Europe/remote")
    ap.add_argument("--csv", type=Path, help="also write the matches to this CSV")
    args = ap.parse_args()

    found: list[dict] = []
    for system, slug in BOARDS:
        try:
            jobs = fetch(system, slug)
        except Exception as exc:  # 404 = company not on this system; network errors are reported, not fatal
            print(f"[skip] {system}/{slug}: {type(exc).__name__}")
            continue
        hits = [j for j in jobs if re.search(args.keywords, j["title"], re.I)
                and (args.all_regions or re.search(EUROPE, j["location"] or "", re.I))]
        print(f"[ok]   {system}/{slug}: {len(jobs)} openings, {len(hits)} match")
        found += hits

    found.sort(key=lambda j: (j["company"], j["title"]))
    for j in found:
        print(f"\n{j['company']:>12} | {j['title']}\n{'':>12} | {j['location']}\n{'':>12} | {j['url']}".encode("ascii", "replace").decode())
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["company", "title", "location", "url"])
            w.writeheader()
            w.writerows(found)
        print(f"\nwrote {args.csv}")
    print(f"\n{len(found)} matching openings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
