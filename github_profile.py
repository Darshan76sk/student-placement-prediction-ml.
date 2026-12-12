"""
github_profile.py
-----------------
Fetches publicly available GitHub profile & repository metadata via GitHub's
official public REST API to assist with the "Quick Profile" feature.

Privacy & Scope Guardrails:
- Uses ONLY public GitHub API endpoints (no scraping, no private access).
- Does NOT require a GitHub token. An optional token may be passed from
  Streamlit secrets only to ease public API rate limits.
- Infers ONLY fields directly related to public coding/project activity
  (such as project count and coding/project activity). Never infers CGPA,
  school marks, internships, certifications, backlogs, or communication skills.
- Nothing fetched here is stored on disk or persisted after the session.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import re
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests

from model_training import normalize_col_name


GITHUB_API_BASE = "https://api.github.com"
USERNAME_PATTERN = re.compile(r"^[a-zA-Z0-9](?:[a-zA-Z0-9]|-(?=[a-zA-Z0-9])){0,38}$")
RESERVED_GITHUB_PATHS = {
    "settings",
    "login",
    "signup",
    "join",
    "explore",
    "topics",
    "trending",
    "collections",
    "events",
    "marketplace",
    "features",
    "enterprise",
    "pricing",
    "organizations",
    "orgs",
    "search",
    "about",
    "security",
    "sponsors",
}


class GitHubFetchError(RuntimeError):
    """Raised when a GitHub URL is invalid or public profile data cannot be fetched."""


@dataclass
class GitHubProfileSummary:
    """Public GitHub activity summary held in memory for the current session only."""

    username: str
    public_repos_total: int
    original_repos_sampled: int
    recent_active_repos_90d: int
    languages: List[str]
    recent_repositories: List[Dict[str, str]]
    activity_score_estimate: float


def parse_github_username(profile_url: str) -> str:
    """
    Validate a public GitHub profile URL and extract the username.

    Accepts formats like:
    - https://github.com/octocat
    - http://github.com/octocat/
    """
    raw = (profile_url or "").strip()
    if not raw:
        raise GitHubFetchError(
            "Please enter a public GitHub profile URL (for example: https://github.com/octocat)."
        )

    if "://" not in raw and raw.lower().startswith("github.com/"):
        raw = "https://" + raw

    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or parsed.netloc.lower() not in {"github.com", "www.github.com"}:
        raise GitHubFetchError(
            "Please enter a valid GitHub profile URL starting with https://github.com/<username>."
        )

    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) != 1:
        raise GitHubFetchError(
            "Please enter a GitHub user profile URL (for example: https://github.com/username), "
            "not a repository or sub-page link."
        )

    username = parts[0]
    if username.lower() in RESERVED_GITHUB_PATHS or not USERNAME_PATTERN.match(username):
        raise GitHubFetchError(
            "That does not look like a valid GitHub username. Please check the URL or enter details manually."
        )
    return username


def fetch_public_github_profile(
    profile_url: str,
    token: Optional[str] = None,
    timeout_seconds: int = 10,
) -> GitHubProfileSummary:
    """
    Fetch public user metadata and recent public repositories from GitHub's REST API.
    """
    username = parse_github_username(profile_url)
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "Student-Placement-Prediction-Academic-Demo",
    }
    if token and token.strip():
        headers["Authorization"] = f"Bearer {token.strip()}"

    try:
        user_resp = requests.get(
            f"{GITHUB_API_BASE}/users/{username}",
            headers=headers,
            timeout=timeout_seconds,
        )
    except requests.RequestException:
        raise GitHubFetchError(
            "Could not connect to GitHub right now. Please check your internet connection or enter details manually."
        )

    if user_resp.status_code == 404:
        raise GitHubFetchError(
            f"GitHub profile '{username}' was not found or is not publicly accessible. "
            "You can still enter your details manually."
        )
    if user_resp.status_code in {403, 429}:
        raise GitHubFetchError(
            "GitHub's public API rate limit was reached. Please try again later or enter your details manually."
        )
    if user_resp.status_code != 200:
        raise GitHubFetchError(
            "GitHub returned an unexpected response while fetching the public profile. "
            "Please enter your details manually."
        )

    user_data = user_resp.json()
    if user_data.get("type") and user_data.get("type") != "User":
        raise GitHubFetchError(
            "The provided URL belongs to a GitHub organization rather than an individual student profile."
        )

    public_repos_total = int(user_data.get("public_repos", 0) or 0)

    # Fetch up to 30 recently updated public owned repositories
    repos_data: List[Dict[str, Any]] = []
    try:
        repos_resp = requests.get(
            f"{GITHUB_API_BASE}/users/{username}/repos",
            params={"sort": "updated", "per_page": 30, "type": "owner"},
            headers=headers,
            timeout=timeout_seconds,
        )
        if repos_resp.status_code == 200 and isinstance(repos_resp.json(), list):
            repos_data = repos_resp.json()
    except requests.RequestException:
        # Keep basic user summary if repo list request has a transient timeout
        repos_data = []

    cutoff_90d = datetime.now(timezone.utc) - timedelta(days=90)
    original_repos: List[Dict[str, Any]] = []
    languages_seen: List[str] = []
    recent_active = 0
    recent_repo_rows: List[Dict[str, str]] = []

    for repo in repos_data:
        if repo.get("private"):
            continue
        is_fork = bool(repo.get("fork", False))
        if not is_fork:
            original_repos.append(repo)

        lang = repo.get("language")
        if lang and lang not in languages_seen:
            languages_seen.append(str(lang))

        pushed_raw = repo.get("pushed_at") or repo.get("updated_at")
        pushed_display = ""
        if pushed_raw:
            try:
                pushed_dt = datetime.fromisoformat(str(pushed_raw).replace("Z", "+00:00"))
                pushed_display = pushed_dt.strftime("%Y-%m-%d")
                if pushed_dt >= cutoff_90d and not is_fork:
                    recent_active += 1
            except ValueError:
                pushed_display = str(pushed_raw)[:10]

        if not is_fork and len(recent_repo_rows) < 8:
            desc = (repo.get("description") or "").strip()
            recent_repo_rows.append(
                {
                    "Repository": str(repo.get("name", "")),
                    "Language": str(lang or "—"),
                    "Description": (desc[:90] + "…") if len(desc) > 90 else (desc or "No description"),
                    "Last Pushed": pushed_display or "—",
                }
            )

    original_count = len(original_repos)
    # Transparent activity score (0–85) derived only from public GitHub activity signals
    activity_score = min(
        85.0,
        40.0
        + min(original_count, 8) * 3.0
        + min(len(languages_seen), 5) * 3.0
        + min(recent_active, 5) * 3.0,
    )
    if original_count == 0 and public_repos_total == 0:
        activity_score = 35.0

    return GitHubProfileSummary(
        username=username,
        public_repos_total=public_repos_total,
        original_repos_sampled=original_count,
        recent_active_repos_90d=recent_active,
        languages=languages_seen[:8],
        recent_repositories=recent_repo_rows,
        activity_score_estimate=round(activity_score, 1),
    )


def infer_fields_from_github(
    summary: GitHubProfileSummary,
    feature_columns: List[str],
    numeric_stats: Dict[str, Dict[str, float]],
) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """
    Suggest values ONLY for dataset columns reasonably inferable from GitHub
    (project count and coding/project activity).

    Never infers CGPA, school marks, internships, certifications, backlogs,
    or communication/soft-skills ratings.

    Returns:
        suggested: Mapping of column -> suggested value.
        inferred_notes: Human-readable notes for fields suggested from GitHub.
        manual_required_cols: Columns that GitHub cannot supply and the user must enter.
    """
    suggested: Dict[str, Any] = {}
    inferred_notes: List[str] = []
    manual_required_cols: List[str] = []

    for col in feature_columns:
        norm = normalize_col_name(col)

        # Infer project count from original (non-fork) public repositories
        if "project" in norm and col in numeric_stats:
            max_allowed = max(30, int(numeric_stats[col]["max"] * 2) + 5)
            val = min(summary.original_repos_sampled, max_allowed)
            suggested[col] = int(val)
            inferred_notes.append(
                f"`{col}` → suggested **{val}** based on {summary.original_repos_sampled} original (non-fork) public repositories."
            )
            continue

        # Infer coding/project activity ONLY when column represents coding/programming activity
        if any(tok in norm for tok in ("coding", "programming", "code_activity", "github_activity")) and col in numeric_stats:
            upper = 100.0 if numeric_stats[col]["max"] <= 100.0 else float(numeric_stats[col]["max"])
            val = round(min(summary.activity_score_estimate, upper), 1)
            suggested[col] = float(val)
            inferred_notes.append(
                f"`{col}` → suggested **{val:.1f}** from public repo count, languages, and 90-day activity "
                "(review or replace with your actual test score)."
            )
            continue

        # Explicitly do NOT infer CGPA, 10th/12th marks, internships, certifications,
        # soft skills/communication, backlogs, or training status.
        manual_required_cols.append(col)

    return suggested, inferred_notes, manual_required_cols
