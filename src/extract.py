
import os
import time
import random
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
TOKEN = os.getenv("GITHUB_TOKEN")
if not TOKEN or TOKEN.startswith("yahan_"):
    raise SystemExit("GITHUB_TOKEN not found. Paste your token in the .env file.")

BASE = "https://api.github.com"
HEADERS = {
    "Authorization": f"Bearer {TOKEN}",
    "Accept": "application/vnd.github+json",
}

LANGUAGES = ["Python", "JavaScript", "Java", "TypeScript", "C++", "Go", "Rust", "C#"]
STAR_RANGES = ["50..300", "301..1500", "1501..10000"]
MAX_REPOS = 1200          # final dataset size (random sample)
OUT_PATH = "data/raw/repos_raw.csv"


def safe_get(url, params=None, retries=3):
    """GET request that handles rate limits and network errors."""
    for _ in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, params=params, timeout=30)
        except requests.RequestException:
            time.sleep(3)
            continue
        if r.status_code == 200:
            return r
        if r.status_code in (403, 429):
            reset = int(r.headers.get("X-RateLimit-Reset", time.time() + 60))
            wait = max(reset - int(time.time()), 5)
            print(f"Rate limit hit, waiting {wait}s...")
            time.sleep(min(wait, 120))
            continue
        return None
    return None


def search_repos(query, page=1):
    """Search GitHub repositories (max 100 results per page)."""
    params = {"q": query, "sort": "stars", "order": "desc",
              "per_page": 100, "page": page}
    r = safe_get(f"{BASE}/search/repositories", params)
    return r.json().get("items", []) if r else []


def count_good_first_issues(full_name):
    """Count open 'good first issue' issues of a repo (pull requests excluded)."""
    params = {"labels": "good first issue", "state": "open", "per_page": 100}
    r = safe_get(f"{BASE}/repos/{full_name}/issues", params)
    if r is None:
        return None
    return sum(1 for i in r.json() if "pull_request" not in i)


def main():
    repos = {}

    # 1) Collect candidate repos (language x star-range slices)
    for lang in LANGUAGES:
        for stars in STAR_RANGES:
            base_q = f"language:{lang} stars:{stars} fork:false archived:false pushed:>2024-01-01"
            # two queries so both beginner-friendly and other repos are included
            for extra in ["good-first-issues:>0", ""]:
                q = f"{base_q} {extra}".strip()
                for item in search_repos(q):
                    repos[item["id"]] = item
                time.sleep(2.5)  # search API limit: 30 requests/min
            print(f"{lang} {stars} -> total unique repos: {len(repos)}")

    # 2) Random sample so every language stays represented
    items = list(repos.values())
    random.seed(42)
    if len(items) > MAX_REPOS:
        items = random.sample(items, MAX_REPOS)
    print(f"Repos selected for processing: {len(items)}")

    # 3) Get the target count (good first issues) for each repo
    rows = []
    for n, item in enumerate(items, 1):
        gfi = count_good_first_issues(item["full_name"])
        if gfi is None:
            continue
        rows.append({
            "id": item["id"],
            "full_name": item["full_name"],
            "html_url": item["html_url"],
            "description": item.get("description"),
            "language": item.get("language"),
            "stars": item["stargazers_count"],
            "forks": item["forks_count"],
            "watchers": item["watchers_count"],
            "open_issues": item["open_issues_count"],
            "size_kb": item["size"],
            "created_at": item["created_at"],
            "pushed_at": item["pushed_at"],
            "has_wiki": item["has_wiki"],
            "has_projects": item["has_projects"],
            "has_discussions": item.get("has_discussions"),
            "license": (item.get("license") or {}).get("spdx_id"),
            "topics": ",".join(item.get("topics", [])),
            "good_first_issue_count": gfi,
        })
        if n % 100 == 0:
            print(f"{n}/{len(items)} repos processed")
            pd.DataFrame(rows).to_csv(OUT_PATH, index=False)  # checkpoint

    df = pd.DataFrame(rows)
    df.to_csv(OUT_PATH, index=False)
    print(f"Done. {len(df)} repos saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
