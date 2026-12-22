#!/usr/bin/env python3
"""Collect public Google Play reviews of Ethiopian apps.

Saves only the review text, star rating, date and app. Reviewer names, profile
pictures and review IDs are dropped before anything is written to disk.
Each app and rating is saved as soon as it is done, so a stopped run can resume.
Delete data/raw/ to collect from scratch.
Output: data/raw/reviews.jsonl (not committed, because the text is unmasked)
        data/processed/collection_log.csv (reviews seen per app and rating)
"""
import csv
import json
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from google_play_scraper import Sort, reviews

from amsent.apps import APP_NAMES
from amsent.paths import PROCESSED, RAW

MAX_PAGES = 100  # 200 reviews per page
PAUSE_SECONDS = 0.3
socket.setdefaulttimeout(30)  # the library sets none, so a lost connection would hang


def fetch_page(app: str, stars: int, token):
    for attempt in range(5):
        try:
            return reviews(app, lang="en", country="us", sort=Sort.NEWEST, count=200,
                           filter_score_with=stars, continuation_token=token)
        except Exception as error:  # network errors and temporary blocks
            wait = 2 ** attempt
            print(f"{app} {stars}*: {error!r}, retry in {wait}s", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"{app} {stars}*: gave up after 5 attempts")


def collect(job: tuple[str, int]) -> tuple[str, int, list[dict]]:
    app, stars = job
    cache = RAW / "parts" / f"{app}_{stars}.json"
    if cache.exists():
        return app, stars, json.loads(cache.read_text(encoding="utf-8"))
    rows, seen, token = [], set(), None
    for _ in range(MAX_PAGES):
        page, token = fetch_page(app, stars, token)
        for review in page:
            if review["reviewId"] in seen or not review["content"]:
                continue
            seen.add(review["reviewId"])
            rows.append({"app": app, "stars": stars, "date": review["at"].date().isoformat(),
                         "text": review["content"]})
        if not page or token is None or token.token is None:
            break
        time.sleep(PAUSE_SECONDS)
    cache.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"{app} {stars}*: {len(rows)}", flush=True)
    return app, stars, rows


def main() -> None:
    (RAW / "parts").mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    jobs = [(app, stars) for app in APP_NAMES for stars in range(1, 6)]
    collected_at = datetime.now(timezone.utc).date().isoformat()
    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(collect, jobs))
    with open(RAW / "reviews.jsonl", "w", encoding="utf-8") as out:
        for _, _, rows in results:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(PROCESSED / "collection_log.csv", "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["app", "name", "stars", "reviews", "collected_on"])
        for app, stars, rows in results:
            writer.writerow([app, APP_NAMES[app], stars, len(rows), collected_at])
    print("total", sum(len(rows) for _, _, rows in results))


if __name__ == "__main__":
    main()
