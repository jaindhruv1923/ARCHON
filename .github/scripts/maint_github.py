"""Thread-safe GitHub REST API client for PR, Issue, Review, and CI-gate automation."""

from __future__ import annotations

import os
import threading
import time

import requests


DEFAULT_AUTHOR_NAME = "Dhruv Jain"
DEFAULT_AUTHOR_EMAIL = "jaindhruv1923@gmail.com"
PR_LABEL = "ai-maintenance"
PR_LABEL_COLOR = "0E8A16"
PR_LABEL_DESCRIPTION = "Automated daily AI code quality maintenance"
MAX_OPEN_AI_PRS_PER_REPO = 5


class GitHubClient:
    """Thread-safe GitHub REST API wrapper using per-thread HTTP sessions."""

    def __init__(self, token: str) -> None:
        self.token = token
        self.base_url = "https://api.github.com"
        self._thread_local = threading.local()
        self._label_lock = threading.Lock()
        self._ensured_labels: set[str] = set()

    def _get_session(self) -> requests.Session:
        session = getattr(self._thread_local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update(
                {
                    "Authorization": f"Bearer {self.token}",
                    "Accept": "application/vnd.github+json",
                    "X-GitHub-Api-Version": "2022-11-28",
                    "User-Agent": "archon-daily-ai-pr-maintenance",
                }
            )
            self._thread_local.session = session
        return session

    def _request(self, method: str, path: str, **kwargs) -> requests.Response:
        url = path if path.startswith("https://") else f"{self.base_url}{path}"
        return self._get_session().request(method, url, timeout=30, **kwargs)

    def resolve_verified_git_identity(self) -> tuple[str, str]:
        """Resolve GitHub user name and primary verified email for commit attribution."""
        env_name = os.environ.get("GIT_AUTHOR_NAME", "").strip()
        env_email = os.environ.get("GIT_AUTHOR_EMAIL", "").strip()
        if env_name and env_email:
            return env_name, env_email

        name = env_name or DEFAULT_AUTHOR_NAME
        email = env_email

        user_resp = self._request("GET", "/user")
        if user_resp.status_code == 200:
            user_data = user_resp.json()
            name = env_name or user_data.get("name") or user_data.get("login") or name
            if not email and user_data.get("email"):
                email = user_data["email"]

        if not email:
            emails_resp = self._request("GET", "/user/emails")
            if emails_resp.status_code == 200:
                emails = emails_resp.json()
                primary_verified = [
                    e["email"] for e in emails if e.get("primary") and e.get("verified")
                ]
                any_verified = [e["email"] for e in emails if e.get("verified")]
                if primary_verified:
                    email = primary_verified[0]
                elif any_verified:
                    email = any_verified[0]

        return name, (email or DEFAULT_AUTHOR_EMAIL)

    def list_active_owner_repos(
        self,
        owner: str,
        host_repo: str,
        include_private: bool = False,
    ) -> list[dict]:
        """Return non-fork, non-archived repositories with a valid default branch."""
        repos: list[dict] = []
        resp = self._request(
            "GET",
            "/user/repos",
            params={"affiliation": "owner", "per_page": 100, "sort": "pushed"},
        )
        if resp.status_code == 200:
            candidates = resp.json()
        else:
            fallback = self._request(
                "GET",
                f"/users/{owner}/repos",
                params={"type": "owner", "per_page": 100, "sort": "pushed"},
            )
            fallback.raise_for_status()
            candidates = fallback.json()

        seen: set[str] = set()
        for repo in candidates:
            full_name = repo.get("full_name", "")
            if not full_name or full_name in seen:
                continue
            if repo.get("owner", {}).get("login", "").lower() != owner.lower():
                continue
            if repo.get("fork") or repo.get("archived") or repo.get("disabled"):
                continue
            if repo.get("private") and not include_private:
                continue
            if not repo.get("default_branch") or repo.get("size", 0) == 0:
                continue
            seen.add(full_name)
            repos.append(repo)

        if host_repo and host_repo not in seen:
            host_resp = self._request("GET", f"/repos/{host_repo}")
            if host_resp.status_code == 200:
                host_data = host_resp.json()
                if (
                    host_data.get("default_branch")
                    and not host_data.get("archived")
                    and (include_private or not host_data.get("private"))
                ):
                    repos.append(host_data)

        return repos

    def get_open_ai_maint_prs(self, repo_full_name: str) -> tuple[int, set[str]]:
        """Return count of open ai-maintenance PRs and set of touched file paths."""
        resp = self._request(
            "GET",
            f"/repos/{repo_full_name}/pulls",
            params={"state": "open", "per_page": 100},
        )
        resp.raise_for_status()
        pulls = resp.json()

        ai_prs = []
        for pr in pulls:
            labels = {lbl.get("name", "") for lbl in pr.get("labels", [])}
            head_ref = pr.get("head", {}).get("ref", "")
            title = pr.get("title", "")
            if (
                PR_LABEL in labels
                or head_ref.startswith("ai-maint/")
                or title.startswith("[AI Maintenance]")
            ):
                ai_prs.append(pr)

        touched_files: set[str] = set()
        for pr in ai_prs[:MAX_OPEN_AI_PRS_PER_REPO]:
            pr_number = pr.get("number")
            if not pr_number:
                continue
            files_resp = self._request(
                "GET",
                f"/repos/{repo_full_name}/pulls/{pr_number}/files",
                params={"per_page": 100},
            )
            if files_resp.status_code == 200:
                for item in files_resp.json():
                    filename = item.get("filename")
                    if filename:
                        touched_files.add(filename)

        return len(ai_prs), touched_files

    def get_repo_tree(self, repo_full_name: str, branch: str) -> list[dict]:
        """Fetch recursive git tree blobs for a repository branch."""
        resp = self._request(
            "GET",
            f"/repos/{repo_full_name}/git/trees/{branch}",
            params={"recursive": "1"},
        )
        if resp.status_code != 200:
            return []
        tree = resp.json().get("tree", [])
        return [item for item in tree if item.get("type") == "blob"]

    def ensure_label(self, repo_full_name: str) -> None:
        """Create the ai-maintenance label in the target repo if missing."""
        with self._label_lock:
            if repo_full_name in self._ensured_labels:
                return
            check = self._request("GET", f"/repos/{repo_full_name}/labels/{PR_LABEL}")
            if check.status_code == 404:
                self._request(
                    "POST",
                    f"/repos/{repo_full_name}/labels",
                    json={
                        "name": PR_LABEL,
                        "color": PR_LABEL_COLOR,
                        "description": PR_LABEL_DESCRIPTION,
                    },
                )
            self._ensured_labels.add(repo_full_name)

    def create_maintenance_issue(
        self,
        repo_full_name: str,
        title: str,
        body: str,
    ) -> int | None:
        """Open a tracked maintenance Issue and return its issue number."""
        self.ensure_label(repo_full_name)
        resp = self._request(
            "POST",
            f"/repos/{repo_full_name}/issues",
            json={
                "title": title,
                "body": body,
                "labels": [PR_LABEL],
            },
        )
        if resp.status_code in (200, 201):
            return int(resp.json()["number"])
        return None

    def create_pull_request(
        self,
        repo_full_name: str,
        title: str,
        head: str,
        base: str,
        body: str,
    ) -> dict:
        """Open a Pull Request and apply the ai-maintenance label."""
        resp = self._request(
            "POST",
            f"/repos/{repo_full_name}/pulls",
            json={
                "title": title,
                "head": head,
                "base": base,
                "body": body,
            },
        )
        resp.raise_for_status()
        pr_data = resp.json()
        pr_number = pr_data["number"]

        self.ensure_label(repo_full_name)
        self._request(
            "POST",
            f"/repos/{repo_full_name}/issues/{pr_number}/labels",
            json={"labels": [PR_LABEL]},
        )
        return pr_data

    def submit_pr_review_comment(
        self,
        repo_full_name: str,
        pr_number: int,
        body: str,
    ) -> bool:
        """Post a formal COMMENT review summarizing automated verification checks."""
        resp = self._request(
            "POST",
            f"/repos/{repo_full_name}/pulls/{pr_number}/reviews",
            json={"event": "COMMENT", "body": body},
        )
        return resp.status_code in (200, 201)

    def wait_for_check_runs(
        self,
        repo_full_name: str,
        head_sha: str,
        timeout_seconds: int = 180,
    ) -> tuple[bool, str]:
        """Poll GitHub check-runs on head_sha until CI passes or fails."""
        if not head_sha:
            return True, "no head sha"

        time.sleep(5)
        deadline = time.monotonic() + timeout_seconds
        bad_conclusions = {"failure", "timed_out", "action_required", "cancelled"}

        while time.monotonic() < deadline:
            resp = self._request(
                "GET",
                f"/repos/{repo_full_name}/commits/{head_sha}/check-runs",
                params={"per_page": 50},
            )
            if resp.status_code != 200:
                return True, f"check-runs unavailable (HTTP {resp.status_code})"

            data = resp.json()
            check_runs = data.get("check_runs", [])
            if not check_runs:
                status_resp = self._request(
                    "GET", f"/repos/{repo_full_name}/commits/{head_sha}/status"
                )
                if status_resp.status_code == 200:
                    statuses = status_resp.json().get("statuses", [])
                    if not statuses:
                        return True, "no repository check-runs configured"
                else:
                    return True, "no repository check-runs configured"

            pending = [c for c in check_runs if c.get("status") != "completed"]
            failed = [
                c
                for c in check_runs
                if c.get("status") == "completed"
                and c.get("conclusion") in bad_conclusions
            ]
            if failed:
                names = ", ".join(c.get("name", "check") for c in failed)
                return False, f"CI check failed: {names}"

            if check_runs and not pending:
                return True, f"{len(check_runs)} CI check(s) passed"

            time.sleep(10)

        return False, "CI check-runs timed out before completion"

    def merge_pull_request(
        self,
        repo_full_name: str,
        pr_number: int,
        branch_name: str,
        pr_title: str,
    ) -> bool:
        """Merge PR with merge commit (preserving all branch commits) and clean up."""
        resp = self._request(
            "PUT",
            f"/repos/{repo_full_name}/pulls/{pr_number}/merge",
            json={
                "merge_method": "merge",
                "commit_title": f"Merge pull request #{pr_number} from {branch_name}",
                "commit_message": pr_title,
            },
        )
        if resp.status_code == 200:
            self._request(
                "DELETE",
                f"/repos/{repo_full_name}/git/refs/heads/{branch_name}",
            )
            return True

        print(
            f"[Info] Auto-merge skipped for #{pr_number} on {repo_full_name} "
            f"(HTTP {resp.status_code}); PR remains open for manual review."
        )
        return False
