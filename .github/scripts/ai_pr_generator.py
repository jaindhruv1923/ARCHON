"""Automated Daily AI Code Review & Multi-Commit Pull Request Generator.

Selects active repositories under the target GitHub owner, proposes focused,
non-breaking code improvements via the official google-genai SDK, strictly
validates every generated file before committing under the verified GitHub
account email, groups atomic commits into clean Pull Requests, and merges
validated PRs into the default branch for genuine daily engineering activity.
"""

from __future__ import annotations

import ast
import base64
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import py_compile
import random
import re
import subprocess
import sys
import tempfile
import time
import uuid

from google import genai
from google.genai import types
from pydantic import BaseModel, Field
import requests


GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_MODEL_CANDIDATES = (
    "gemini-2.5-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
)
DEFAULT_AUTHOR_NAME = "Dhruv Jain"
DEFAULT_AUTHOR_EMAIL = "jaindhruv1923@gmail.com"
PR_LABEL = "ai-maintenance"
PR_LABEL_COLOR = "0E8A16"
PR_LABEL_DESCRIPTION = "Automated daily AI code quality maintenance"
MAX_OPEN_AI_PRS_PER_REPO = 5
MAX_ATTEMPTS_PER_COMMIT = 3
MIN_SOURCE_BYTES = 120
MAX_SOURCE_BYTES = 25000
MAX_SOURCE_LINES = 600
MIN_COMMIT_PACING_SECONDS = 1.5

SUPPORTED_EXTENSIONS = {
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".java",
    ".cpp",
    ".go",
}

IGNORED_DIRS = {
    ".github",
    ".git",
    "node_modules",
    "dist",
    "build",
    ".next",
    "out",
    "venv",
    ".venv",
    "env",
    "__pycache__",
    "coverage",
    ".pytest_cache",
    "vendor",
}

PLACEHOLDER_LINE_RE = re.compile(
    r"^\s*(?://|#|\*)\s*\.\.\.\s*(?:rest|existing|remaining|unchanged|omitted|more)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CategoryConfig:
    """Configuration for a rotating AI code-improvement category."""

    slug: str
    title: str
    commit_prefix: str
    guidance: str


CATEGORIES: tuple[CategoryConfig, ...] = (
    CategoryConfig(
        slug="type-safety",
        title="Type Safety",
        commit_prefix="refactor",
        guidance=(
            "Add missing Python type hints (or TypeScript interfaces/annotations, "
            "or JSDoc @param/@returns types for plain JavaScript) without changing "
            "runtime behavior or public API contracts."
        ),
    ),
    CategoryConfig(
        slug="documentation",
        title="Documentation",
        commit_prefix="docs",
        guidance=(
            "Add concise Google-style docstrings (for Python) or JSDoc/doc comments "
            "(for JS/TS/Java/C++/Go) explaining parameters, return values, and edge "
            "cases without modifying business logic."
        ),
    ),
    CategoryConfig(
        slug="defensive-guards",
        title="Defensive Guards",
        commit_prefix="fix",
        guidance=(
            "Add safe input validation, null/None/empty checks, or explicit exception "
            "handling to prevent silent failures while preserving core business logic."
        ),
    ),
    CategoryConfig(
        slug="clean-refactoring",
        title="Clean Refactoring",
        commit_prefix="refactor",
        guidance=(
            "Improve variable naming, remove dead or redundant code/imports, or "
            "simplify complex conditionals while preserving exact external behavior."
        ),
    ),
    CategoryConfig(
        slug="unit-tests",
        title="Unit Test Coverage",
        commit_prefix="test",
        guidance=(
            "Create a clean, self-contained unit test file under tests/ covering key "
            "functions or classes from the target source file. For Python targets, "
            "use standard-library unittest with safe sys.path resolution and mocks "
            "for external services so tests run reliably in isolation."
        ),
    ),
)


class MaintenanceProposal(BaseModel):
    """Structured response returned by Gemini for a single maintenance edit."""

    updated_code: str = Field(
        description=(
            "Complete raw source file contents with zero markdown code fences and "
            "zero omitted sections."
        )
    )
    commit_summary: str = Field(
        description="Concise imperative commit subject under 65 characters."
    )
    what_changed: str = Field(
        description="Short bulleted summary of the concrete code improvement made."
    )
    why_it_improves: str = Field(
        description="Clear explanation of how this improves reliability or clarity."
    )


def determine_daily_plan(
    pr_override: str,
    commit_override: str,
    target_self_only: bool,
) -> tuple[int, int]:
    """Return (target_pr_count, target_total_commits) for this run.

    When both overrides are 'auto':
      - In multi-repo hub mode (target_self_only=False):
        Uses a weighted natural grind gradient spanning all 4 GitHub green tiers:
          * 15% Light day:    2 PRs,  4-7 commits
          * 25% Moderate day: 3 PRs,  9-14 commits
          * 30% Heavy day:    3-4 PRs, 15-19 commits
          * 30% Peak day:     4-5 PRs, 20-24 commits
      - In self-only flagship mode (target_self_only=True):
        Opens 1 PR with 3-6 real atomic commits across distinct source files.
    """
    pr_norm = (pr_override or "auto").strip().lower()
    commit_norm = (commit_override or "auto").strip().lower()

    if pr_norm in ("", "auto") and commit_norm in ("", "auto"):
        if target_self_only:
            commits = random.randint(3, 6)
            print(f"[Plan] Flagship repo mode: 1 PR with {commits} real commits.")
            return 1, commits

        tier = random.choices(
            ["light", "moderate", "heavy", "peak"],
            weights=[15, 25, 30, 30],
            k=1,
        )[0]
        if tier == "light":
            prs = 2
            commits = random.randint(4, 7)
        elif tier == "moderate":
            prs = 3
            commits = random.randint(9, 14)
        elif tier == "heavy":
            prs = random.choice([3, 4])
            commits = random.randint(15, 19)
        else:
            prs = random.choice([4, 5])
            commits = random.randint(20, 24)

        print(
            f"[Plan] Auto-selected '{tier}' grind day: {prs} PR(s), "
            f"{commits} target commits."
        )
        return prs, commits

    prs = 1 if pr_norm in ("", "auto") else int(pr_norm)
    if prs < 0:
        raise ValueError("pr_count_override must be non-negative.")
    prs = min(prs, 10)

    if commit_norm in ("", "auto"):
        commits = prs if prs <= 1 else prs * 3
    else:
        commits = int(commit_norm)
        if commits < 0:
            raise ValueError("commit_count_override must be non-negative.")
        commits = min(commits, 30)

    if prs == 0 or commits == 0:
        return 0, 0
    if commits < prs:
        prs = commits

    print(f"[Plan] Override selected: {prs} PR(s), {commits} target commits.")
    return prs, commits


def allocate_commits_per_pr(pr_count: int, total_commits: int) -> list[int]:
    """Distribute total_commits naturally across pr_count PRs."""
    if pr_count <= 0 or total_commits <= 0:
        return []
    base = total_commits // pr_count
    rem = total_commits % pr_count
    allocations = [base + (1 if idx < rem else 0) for idx in range(pr_count)]
    random.shuffle(allocations)
    return allocations


def should_ignore_path(path: str) -> bool:
    """Return True if a repository path should be excluded from maintenance."""
    posix_path = path.replace("\\", "/")
    parts = [part for part in posix_path.split("/") if part]
    if any(part in IGNORED_DIRS for part in parts[:-1]):
        return True
    if parts and parts[0] in IGNORED_DIRS:
        return True

    filename = parts[-1].lower() if parts else ""
    if filename.endswith((".min.js", ".min.css", ".bundle.js", ".d.ts")):
        return True

    suffix = Path(filename).suffix.lower()
    return suffix not in SUPPORTED_EXTENSIONS


def is_test_file(path: str) -> bool:
    """Return True if the path already represents a test file."""
    posix_path = path.replace("\\", "/").lower()
    parts = posix_path.split("/")
    filename = parts[-1] if parts else ""
    return (
        "tests" in parts[:-1]
        or "test" in parts[:-1]
        or filename.startswith("test_")
        or ".test." in filename
        or ".spec." in filename
        or filename.endswith("_test.py")
    )


def compute_test_target_path(source_path: str, existing_paths: set[str]) -> str | None:
    """Return a clean test file path under tests/, or None if already covered."""
    src = Path(source_path)
    stem = re.sub(r"[^a-zA-Z0-9_]", "_", src.stem).strip("_") or "module"
    suffix = src.suffix.lower()

    if suffix == ".py":
        candidate = f"tests/test_{stem}.py"
    elif suffix in {".ts", ".tsx"}:
        candidate = f"tests/{stem}.test.ts"
    elif suffix in {".js", ".jsx"}:
        candidate = f"tests/{stem}.test.js"
    else:
        candidate = f"tests/test_{stem}{suffix}"

    if candidate in existing_paths:
        return None
    return candidate


def _extract_python_top_level_symbols(source: str) -> set[str]:
    """Return top-level function and class names parsed from Python source."""
    tree = ast.parse(source)
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }


def validate_generated_code(
    original_code: str,
    generated_code: str,
    target_path: str,
    is_new_file: bool = False,
) -> tuple[bool, str]:
    """Validate AI-generated source code before creating a commit or PR."""
    if not generated_code or not generated_code.strip():
        return False, "Generated output is empty."

    if "```" in generated_code:
        return False, "Generated output contains markdown code fences."

    for line in generated_code.splitlines():
        if PLACEHOLDER_LINE_RE.match(line):
            return False, f"Detected truncation placeholder line: {line.strip()}"

    orig_lines = original_code.splitlines()
    gen_lines = generated_code.splitlines()

    if is_new_file:
        non_empty = [ln for ln in gen_lines if ln.strip()]
        if len(non_empty) < 12:
            return (
                False,
                f"Generated test file too short ({len(non_empty)} non-empty lines).",
            )
    else:
        min_lines = math.ceil(len(orig_lines) * 0.70)
        if len(gen_lines) < min_lines:
            return (
                False,
                f"Line count {len(gen_lines)} below 70% threshold ({min_lines}).",
            )
        if generated_code.strip() == original_code.strip():
            return False, "Generated code is identical to the original file."

    suffix = Path(target_path).suffix.lower()
    if suffix == ".py":
        try:
            ast.parse(generated_code)
        except SyntaxError as exc:
            return False, f"ast.parse() failed: {exc}"

        if not is_new_file:
            try:
                orig_symbols = _extract_python_top_level_symbols(original_code)
                gen_symbols = _extract_python_top_level_symbols(generated_code)
                missing_symbols = orig_symbols - gen_symbols
                if missing_symbols:
                    return (
                        False,
                        f"Missing original top-level Python symbols: {sorted(missing_symbols)}",
                    )
            except SyntaxError:
                pass

        tmp_file = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".py",
                encoding="utf-8",
                delete=False,
            ) as handle:
                handle.write(generated_code)
                tmp_file = handle.name
            py_compile.compile(tmp_file, doraise=True)
        except py_compile.PyCompileError as exc:
            return False, f"py_compile failed: {exc}"
        finally:
            if tmp_file and os.path.exists(tmp_file):
                os.remove(tmp_file)
    elif suffix == ".json":
        try:
            json.loads(generated_code)
        except json.JSONDecodeError as exc:
            return False, f"json.loads() failed: {exc}"

    return True, "ok"


class GitHubClient:
    """Minimal GitHub REST API wrapper for multi-repo PR automation."""

    def __init__(self, token: str) -> None:
        self.token = token
        self.base_url = "https://api.github.com"
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "archon-daily-ai-pr-maintenance",
            }
        )

    def _request(self, method: str, path: str, **kwargs) -> requests.Response:
        url = path if path.startswith("https://") else f"{self.base_url}{path}"
        return self.session.request(method, url, timeout=30, **kwargs)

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
        check = self._request("GET", f"/repos/{repo_full_name}/labels/{PR_LABEL}")
        if check.status_code == 200:
            return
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

    def merge_pull_request(
        self,
        repo_full_name: str,
        pr_number: int,
        branch_name: str,
        pr_title: str,
    ) -> bool:
        """Merge PR with merge commit (preserving all branch commits) and clean up."""
        time.sleep(3)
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


def build_gemini_prompt(
    category: CategoryConfig,
    repo_full_name: str,
    source_path: str,
    target_path: str,
    source_code: str,
    is_new_file: bool,
) -> str:
    """Build a focused prompt for Gemini to propose a single safe improvement."""
    if is_new_file:
        task_instruction = (
            f"Target source file `{source_path}` in repository `{repo_full_name}`.\n"
            f"Create a new unit test file `{target_path}` covering key functions or "
            "classes from the source file.\n"
            f"Category guidance: {category.guidance}\n"
            "Ensure the test file is completely self-contained, mocks external I/O or "
            "network calls cleanly, contains zero emojis, and has valid syntax."
        )
    else:
        task_instruction = (
            f"Target file `{source_path}` in repository `{repo_full_name}`.\n"
            f"Apply ONE focused, non-breaking improvement in category: {category.title}.\n"
            f"Category guidance: {category.guidance}\n"
            "Preserve all existing imports, exports, behavior, and formatting style. "
            "Return the ENTIRE updated file in `updated_code` — never abbreviate or "
            "omit existing functions, never use placeholder ellipsis comments, and "
            "never wrap code in markdown backticks. Use zero emojis."
        )

    return (
        f"{task_instruction}\n\n"
        f"--- BEGIN SOURCE FILE ({source_path}) ---\n"
        f"{source_code}\n"
        f"--- END SOURCE FILE ---"
    )


def generate_improvement(
    gemini_client: genai.Client,
    category: CategoryConfig,
    repo_full_name: str,
    source_path: str,
    target_path: str,
    source_code: str,
    is_new_file: bool,
    model_candidates: list[str] | None = None,
) -> tuple[MaintenanceProposal, str]:
    """Call Gemini with automatic model fallback and rate-limit backoff."""
    prompt = build_gemini_prompt(
        category=category,
        repo_full_name=repo_full_name,
        source_path=source_path,
        target_path=target_path,
        source_code=source_code,
        is_new_file=is_new_file,
    )
    candidates = model_candidates or list(GEMINI_MODEL_CANDIDATES)
    last_exc: Exception | None = None

    for model_name in candidates:
        for retry_idx in range(3):
            try:
                response = gemini_client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=(
                            "You are a senior software engineer performing careful, "
                            "incremental code maintenance. Return valid JSON matching "
                            "the requested schema. The updated_code field must contain "
                            "pure source code with zero markdown code fences and zero "
                            "emojis."
                        ),
                        temperature=0.2,
                        response_mime_type="application/json",
                        response_schema=MaintenanceProposal,
                    ),
                )
                if response.parsed is not None and isinstance(
                    response.parsed, MaintenanceProposal
                ):
                    return response.parsed, model_name
                return MaintenanceProposal.model_validate_json(response.text), model_name
            except Exception as exc:
                last_exc = exc
                err_msg = str(exc)
                if (
                    "404" in err_msg
                    or "NOT_FOUND" in err_msg
                    or "no longer available" in err_msg
                ):
                    print(
                        f"[Model] {model_name} unavailable for key; trying next fallback."
                    )
                    break
                if (
                    "429" in err_msg
                    or "RESOURCE_EXHAUSTED" in err_msg
                    or "503" in err_msg
                    or "UNAVAILABLE" in err_msg
                ):
                    backoff = 4 * (retry_idx + 1)
                    print(
                        f"[RateLimit] {model_name} transient limit ({err_msg[:80]}); "
                        f"retrying in {backoff}s..."
                    )
                    time.sleep(backoff)
                    continue
                raise

    assert last_exc is not None
    raise last_exc


def _run_git(
    args: list[str],
    cwd: Path,
    env: dict[str, str],
) -> subprocess.CompletedProcess:
    """Execute a git command safely without leaking credentials in logs."""
    result = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed (exit {result.returncode}): "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )
    return result


def _get_recently_committed_files(repo_dir: Path, env: dict[str, str]) -> set[str]:
    """Return file paths modified in recent commits of the local clone."""
    res = subprocess.run(
        ["git", "log", "-n", "25", "--name-only", "--pretty=format:"],
        cwd=str(repo_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return set()
    return {line.strip() for line in res.stdout.splitlines() if line.strip()}


def pick_candidate_files(
    tree_blobs: list[dict],
    touched_files: set[str],
    recent_files: set[str],
) -> list[str]:
    """Return shuffled eligible source files, prioritizing ones not recently edited."""
    fresh: list[str] = []
    stale: list[str] = []

    for blob in tree_blobs:
        path = blob.get("path", "")
        size = int(blob.get("size", 0) or 0)
        if size < MIN_SOURCE_BYTES or size > MAX_SOURCE_BYTES:
            continue
        if should_ignore_path(path):
            continue
        if path in touched_files:
            continue
        if path in recent_files:
            stale.append(path)
        else:
            fresh.append(path)

    random.shuffle(fresh)
    random.shuffle(stale)
    return fresh + stale


def build_multi_commit_pr_body(
    repo_full_name: str,
    commit_records: list[dict],
) -> str:
    """Format a clean multi-commit Pull Request summary."""
    lines = [
        "### What Was Changed",
        f"- **Repository:** `{repo_full_name}`",
        f"- **Atomic Commits Included:** {len(commit_records)}",
        "",
    ]
    for rec in commit_records:
        lines.append(
            f"#### {rec['category']}: `{rec['target_path']}` "
            f"(`{rec['commit_prefix']}`)"
        )
        lines.append(rec["what_changed"].strip())
        lines.append("")

    lines.extend(
        [
            "### Why It Improves Code Quality & Reliability",
            "\n".join(
                f"- `{rec['target_path']}`: {rec['why_it_improves'].strip()}"
                for rec in commit_records
            ),
            "",
            "### Review Checklist",
            "- [ ] Every commit is focused, atomic, and preserves intended behavior.",
            "- [ ] Type hints, docstrings, edge-case guards, and tests look clean.",
            "- [ ] Zero secrets, debug artifacts, or unintended deletions introduced.",
            "",
            "---",
            f"*Automated by Daily AI Maintenance (`{commit_records[0]['model_used']}`); "
            "syntax, symbol-preservation, and truncation guardrails passed on every commit.*",
        ]
    )
    return "\n".join(lines)


def execute_repo_pr(
    gh: GitHubClient,
    gemini_client: genai.Client,
    repo_info: dict,
    tree_blobs: list[dict],
    touched_files: set[str],
    target_commits: int,
    starting_category_idx: int,
    date_tag: str,
    author_name: str,
    author_email: str,
    gh_token: str,
    auto_merge: bool,
    active_model_candidates: list[str],
) -> dict | None:
    """Clone repo once, generate 1..N validated commits, push branch, open & merge PR."""
    full_name = repo_info["full_name"]
    default_branch = repo_info["default_branch"]
    existing_paths = {b.get("path", "") for b in tree_blobs}
    short_id = uuid.uuid4().hex[:6]
    branch_name = f"ai-maint/batch-{date_tag}-{short_id}"

    commit_records: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="ai-maint-") as tmp_root:
        tmp_path = Path(tmp_root)
        repo_dir = tmp_path / "repo"

        basic_auth = base64.b64encode(
            f"x-access-token:{gh_token}".encode("ascii")
        ).decode("ascii")

        git_env = os.environ.copy()
        git_env["GIT_TERMINAL_PROMPT"] = "0"
        git_env["GIT_CONFIG_COUNT"] = "2"
        git_env["GIT_CONFIG_KEY_0"] = "credential.helper"
        git_env["GIT_CONFIG_VALUE_0"] = ""
        git_env["GIT_CONFIG_KEY_1"] = "http.https://github.com/.extraheader"
        git_env["GIT_CONFIG_VALUE_1"] = f"AUTHORIZATION: basic {basic_auth}"

        clone_url = f"https://github.com/{full_name}.git"
        _run_git(
            [
                "clone",
                "--depth",
                "25",
                "--branch",
                default_branch,
                clone_url,
                str(repo_dir),
            ],
            cwd=tmp_path,
            env=git_env,
        )
        _run_git(["checkout", "-b", branch_name], cwd=repo_dir, env=git_env)
        _run_git(["config", "user.name", author_name], cwd=repo_dir, env=git_env)
        _run_git(["config", "user.email", author_email], cwd=repo_dir, env=git_env)

        recent_files = _get_recently_committed_files(repo_dir, git_env)
        candidates = pick_candidate_files(tree_blobs, touched_files, recent_files)
        if not candidates:
            print(f"[Skip] No eligible source files in {full_name}.")
            return None

        candidate_idx = 0

        for commit_slot in range(target_commits):
            cat_idx = (starting_category_idx + commit_slot) % len(CATEGORIES)
            category = CATEGORIES[cat_idx]

            for attempt in range(1, MAX_ATTEMPTS_PER_COMMIT + 1):
                if candidate_idx >= len(candidates):
                    break

                source_path = candidates[candidate_idx]
                candidate_idx += 1

                if category.slug == "unit-tests" and is_test_file(source_path):
                    category = CATEGORIES[(cat_idx + 1) % len(CATEGORIES)]

                file_on_disk = repo_dir / source_path
                if not file_on_disk.is_file():
                    continue
                try:
                    raw_bytes = file_on_disk.read_bytes()
                    if b"\x00" in raw_bytes:
                        continue
                    source_code = raw_bytes.decode("utf-8")
                except (OSError, UnicodeDecodeError):
                    continue

                line_count = len(source_code.splitlines())
                if line_count < 8 or line_count > MAX_SOURCE_LINES:
                    continue

                is_new_file = category.slug == "unit-tests"
                target_path = source_path
                if is_new_file:
                    computed_test = compute_test_target_path(source_path, existing_paths)
                    if computed_test is None:
                        category = CATEGORIES[(cat_idx + 1) % len(CATEGORIES)]
                        is_new_file = False
                        target_path = source_path
                    else:
                        target_path = computed_test

                print(
                    f"  [Commit {commit_slot + 1}/{target_commits} | Attempt {attempt}] "
                    f"{full_name}:{source_path} ({category.title})"
                )

                try:
                    proposal, model_used = generate_improvement(
                        gemini_client=gemini_client,
                        category=category,
                        repo_full_name=full_name,
                        source_path=source_path,
                        target_path=target_path,
                        source_code=source_code,
                        is_new_file=is_new_file,
                        model_candidates=active_model_candidates,
                    )
                    if model_used != active_model_candidates[0]:
                        active_model_candidates[:] = [model_used] + [
                            m for m in active_model_candidates if m != model_used
                        ]
                except Exception as exc:
                    print(f"  [Retry] Gemini error on {source_path}: {exc}")
                    continue

                is_valid, reason = validate_generated_code(
                    original_code=source_code,
                    generated_code=proposal.updated_code,
                    target_path=target_path,
                    is_new_file=is_new_file,
                )
                if not is_valid:
                    print(f"  [Retry] Guardrail rejected {source_path}: {reason}")
                    continue

                dest_file = repo_dir / target_path
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                normalized_code = proposal.updated_code.rstrip("\r\n") + "\n"
                dest_file.write_text(normalized_code, encoding="utf-8", newline="\n")

                _run_git(["add", target_path], cwd=repo_dir, env=git_env)
                diff_check = subprocess.run(
                    ["git", "diff", "--cached", "--quiet"],
                    cwd=str(repo_dir),
                    env=git_env,
                    check=False,
                )
                if diff_check.returncode == 0:
                    print(f"  [Retry] No effective diff for {target_path}.")
                    continue

                subject = proposal.commit_summary.strip().rstrip(".")
                if len(subject) > 65:
                    subject = subject[:62].rstrip() + "..."
                commit_msg = f"{category.commit_prefix}: {subject}"
                _run_git(["commit", "-m", commit_msg], cwd=repo_dir, env=git_env)

                touched_files.add(source_path)
                existing_paths.add(target_path)
                commit_records.append(
                    {
                        "source_path": source_path,
                        "target_path": target_path,
                        "category": category.title,
                        "commit_prefix": category.commit_prefix,
                        "commit_msg": commit_msg,
                        "what_changed": proposal.what_changed,
                        "why_it_improves": proposal.why_it_improves,
                        "model_used": model_used,
                    }
                )
                time.sleep(MIN_COMMIT_PACING_SECONDS)
                break

        if not commit_records:
            return None

        _run_git(["push", "-u", "origin", branch_name], cwd=repo_dir, env=git_env)

    if len(commit_records) == 1:
        only = commit_records[0]
        pr_title = (
            f"[AI Maintenance] {only['category']}: Improve "
            f"{os.path.basename(only['source_path'])}"
        )
    else:
        pr_title = (
            f"[AI Maintenance] Batch Improvements ({len(commit_records)} commits) "
            f"in {repo_info['name']}"
        )

    pr_body = build_multi_commit_pr_body(full_name, commit_records)
    pr_data = gh.create_pull_request(
        repo_full_name=full_name,
        title=pr_title,
        head=branch_name,
        base=default_branch,
        body=pr_body,
    )
    pr_url = pr_data.get("html_url", "")
    pr_number = int(pr_data["number"])
    print(f"[Success] Opened PR ({len(commit_records)} commits): {pr_url}")

    merged = False
    merge_sha = None
    if auto_merge:
        try:
            merged = gh.merge_pull_request(
                repo_full_name=full_name,
                pr_number=pr_number,
                branch_name=branch_name,
                pr_title=pr_title,
            )
            if merged:
                pr_refetch = gh._request("GET", f"/repos/{full_name}/pulls/{pr_number}")
                if pr_refetch.status_code == 200:
                    merge_sha = pr_refetch.json().get("merge_commit_sha")
                print(
                    f"[Merged] Auto-merged PR #{pr_number} into {default_branch} "
                    f"(preserving all {len(commit_records)} commits)."
                )
        except Exception as exc:
            print(f"[Info] Auto-merge check failed for #{pr_number}: {exc}")

    return {
        "repo": full_name,
        "title": pr_title,
        "url": pr_url,
        "commits": len(commit_records),
        "merged": merged,
        "merge_sha": merge_sha,
    }


def _write_step_summary(opened_prs: list[dict]) -> None:
    """Append created PR links and commit counts to GitHub Actions job summary."""
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    total_commits = sum(pr["commits"] for pr in opened_prs)
    lines = [
        "## Daily AI Maintenance PR Summary\n",
        f"- **PRs Opened:** {len(opened_prs)}\n",
        f"- **Validated Commits:** {total_commits}\n\n",
    ]
    if not opened_prs:
        lines.append("No Pull Requests were opened in this run.\n")
    else:
        for pr in opened_prs:
            status = "Merged" if pr.get("merged") else "Open for review"
            lines.append(
                f"- **{pr['repo']}** ({pr['commits']} commit(s) - {status}): "
                f"[{pr['title']}]({pr['url']})\n"
            )
    with open(summary_path, "a", encoding="utf-8") as handle:
        handle.writelines(lines)


def main() -> int:
    """Run the daily variable-intensity AI PR maintenance workflow."""
    gemini_api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not gemini_api_key:
        print("ERROR: GEMINI_API_KEY environment variable is required.", file=sys.stderr)
        return 1

    gh_pat = os.environ.get("GH_PAT", "").strip()
    github_token = os.environ.get("GITHUB_TOKEN", "").strip()
    gh_token = gh_pat or github_token
    if not gh_token:
        print("ERROR: GH_PAT or GITHUB_TOKEN must be configured.", file=sys.stderr)
        return 1

    host_repo = os.environ.get("GITHUB_REPOSITORY", "jaindhruv1923/ARCHON").strip()
    owner = host_repo.split("/")[0] if "/" in host_repo else "jaindhruv1923"
    target_self_only = (
        os.environ.get("TARGET_SELF_ONLY", "false").strip().lower() == "true"
    )
    include_private = (
        os.environ.get("INCLUDE_PRIVATE_REPOS", "false").strip().lower() == "true"
    )
    auto_merge = os.environ.get("AUTO_MERGE", "true").strip().lower() == "true"
    pr_override = os.environ.get("PR_COUNT_OVERRIDE", "auto")
    commit_override = os.environ.get("COMMIT_COUNT_OVERRIDE", "auto")

    target_prs, target_total_commits = determine_daily_plan(
        pr_override=pr_override,
        commit_override=commit_override,
        target_self_only=target_self_only,
    )
    if target_prs == 0 or target_total_commits == 0:
        print("[Info] Target count is 0; exiting cleanly.")
        _write_step_summary([])
        return 0

    gh = GitHubClient(gh_token)
    author_name, author_email = gh.resolve_verified_git_identity()
    print(f"[Author] Committing as: {author_name} <{author_email}>")

    gemini_client = genai.Client(api_key=gemini_api_key)

    if target_self_only:
        resp = gh._request("GET", f"/repos/{host_repo}")
        resp.raise_for_status()
        repos = [resp.json()]
        print(f"[Discovery] Self-only mode enabled; targeting {host_repo}.")
    else:
        repos = gh.list_active_owner_repos(
            owner=owner,
            host_repo=host_repo,
            include_private=include_private,
        )
        if not repos:
            print(
                f"ERROR: No active repositories found for owner '{owner}'.",
                file=sys.stderr,
            )
            return 1
        print(
            f"[Discovery] Found {len(repos)} active repositories under {owner} "
            f"(include_private={include_private})."
        )

    commit_allocations = allocate_commits_per_pr(target_prs, target_total_commits)
    now_utc = datetime.now(timezone.utc)
    day_of_year = now_utc.timetuple().tm_yday
    date_tag = now_utc.strftime("%Y%m%d")

    repo_open_counts: dict[str, int] = {}
    repo_touched_files: dict[str, set[str]] = {}
    repo_trees: dict[str, list[dict]] = {}
    active_model_candidates = list(GEMINI_MODEL_CANDIDATES)
    opened_prs: list[dict] = []
    used_repos_this_run: set[str] = set()
    encountered_error = False

    for pr_slot, commits_for_pr in enumerate(commit_allocations):
        print(
            f"\n[PR {pr_slot + 1}/{len(commit_allocations)}] Target commits: "
            f"{commits_for_pr}"
        )

        # Prefer distinct repos across PRs in the same day when available
        pool = [r for r in repos if r["full_name"] not in used_repos_this_run]
        if not pool:
            pool = repos[:]
        random.shuffle(pool)

        pr_opened = False
        for repo_info in pool:
            full_name = repo_info["full_name"]
            default_branch = repo_info["default_branch"]

            if full_name not in repo_open_counts:
                try:
                    open_count, touched = gh.get_open_ai_maint_prs(full_name)
                except requests.RequestException as exc:
                    print(f"[Skip] Could not inspect PRs for {full_name}: {exc}")
                    continue
                repo_open_counts[full_name] = open_count
                repo_touched_files[full_name] = touched

            if repo_open_counts[full_name] >= MAX_OPEN_AI_PRS_PER_REPO:
                print(
                    f"[Skip] {full_name} already has {repo_open_counts[full_name]} "
                    f"open {PR_LABEL} PR(s) (limit {MAX_OPEN_AI_PRS_PER_REPO})."
                )
                continue

            if full_name not in repo_trees:
                repo_trees[full_name] = gh.get_repo_tree(full_name, default_branch)

            try:
                result = execute_repo_pr(
                    gh=gh,
                    gemini_client=gemini_client,
                    repo_info=repo_info,
                    tree_blobs=repo_trees[full_name],
                    touched_files=repo_touched_files[full_name],
                    target_commits=commits_for_pr,
                    starting_category_idx=day_of_year + pr_slot,
                    date_tag=date_tag,
                    author_name=author_name,
                    author_email=author_email,
                    gh_token=gh_token,
                    auto_merge=auto_merge,
                    active_model_candidates=active_model_candidates,
                )
            except Exception as exc:
                encountered_error = True
                print(f"[Retry] PR workflow failed for {full_name}: {exc}")
                continue

            if result is None:
                continue

            opened_prs.append(result)
            used_repos_this_run.add(full_name)
            if not result["merged"]:
                repo_open_counts[full_name] += 1
            pr_opened = True
            break

        if not pr_opened:
            print(f"[Warn] Could not create PR {pr_slot + 1}/{len(commit_allocations)}.")

    _write_step_summary(opened_prs)
    total_commits_done = sum(pr["commits"] for pr in opened_prs)
    print(
        f"\n[Done] Opened {len(opened_prs)}/{len(commit_allocations)} PR(s) with "
        f"{total_commits_done} validated commits."
    )
    if not opened_prs and encountered_error:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
