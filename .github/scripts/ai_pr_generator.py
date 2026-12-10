"""Automated Daily AI Code Review & Pull Request Generator.

Selects active repositories under the target GitHub owner, proposes focused,
non-breaking code improvements via the official google-genai SDK
(gemini-2.5-flash), strictly validates generated code before committing,
and opens clean Pull Requests for human review and merging.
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
)
BOT_NAME = "github-actions[bot]"
BOT_EMAIL = "41898282+github-actions[bot]@users.noreply.github.com"
PR_LABEL = "ai-maintenance"
PR_LABEL_COLOR = "0E8A16"
PR_LABEL_DESCRIPTION = "Automated daily AI code quality maintenance"
MAX_OPEN_AI_PRS_PER_REPO = 5
MAX_ATTEMPTS_PER_PR = 3
MIN_SOURCE_BYTES = 120
MAX_SOURCE_BYTES = 25000
MAX_SOURCE_LINES = 600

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


def determine_target_pr_count(override: str) -> int:
    """Return the daily PR target count from override or weighted gradient.

    Weighted probabilities when override is 'auto':
      - 50% chance: 1 PR (Light review day)
      - 35% chance: 2 PRs (Moderate review day)
      - 15% chance: 3 PRs (Deep maintenance day)
    """
    normalized = (override or "auto").strip().lower()
    if normalized in ("", "auto"):
        count = random.choices([1, 2, 3], weights=[50, 35, 15], k=1)[0]
        tier = {
            1: "Light review day",
            2: "Moderate review day",
            3: "Deep maintenance day",
        }[count]
        print(f"[Volume] Auto-selected {count} PR(s) ({tier}).")
        return count

    try:
        parsed = int(normalized)
    except ValueError as exc:
        raise ValueError(
            f"Invalid pr_count_override '{override}': expected 'auto' or an integer."
        ) from exc

    if parsed < 0:
        raise ValueError("pr_count_override must be non-negative.")
    clamped = min(parsed, 10)
    print(f"[Volume] Override selected {clamped} PR(s).")
    return clamped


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


def compute_test_target_path(source_path: str, existing_paths: set[str]) -> str:
    """Determine a unique test file path under tests/ for a source file."""
    src = Path(source_path)
    stem = re.sub(r"[^a-zA-Z0-9_]", "_", src.stem).strip("_") or "module"
    suffix = src.suffix.lower()

    if suffix == ".py":
        base_name = f"test_{stem}"
        candidate = f"tests/{base_name}.py"
        if candidate in existing_paths:
            short_hash = uuid.uuid4().hex[:4]
            candidate = f"tests/{base_name}_{short_hash}.py"
        return candidate

    test_ext = ".test.ts" if suffix in {".ts", ".tsx"} else ".test.js"
    if suffix not in {".js", ".jsx", ".ts", ".tsx"}:
        test_ext = suffix

    base_name = f"{stem}{test_ext}"
    candidate = f"tests/{base_name}"
    if candidate in existing_paths:
        short_hash = uuid.uuid4().hex[:4]
        candidate = f"tests/{stem}_{short_hash}{test_ext}"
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
    """Validate AI-generated source code before creating a branch or PR.

    Checks:
      1. Output is non-empty and differs from original.
      2. Output contains no markdown code fences (```).
      3. Output contains no truncation placeholder comments.
      4. Line count is at least 70% of original (for existing files) or >= 12
         non-empty lines (for newly created test files).
      5. Syntax validation via ast.parse() + py_compile for .py files (plus
         preservation of top-level symbols), and json.loads() for .json files.
    """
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
        response = self.session.request(method, url, timeout=30, **kwargs)
        return response

    def list_active_owner_repos(self, owner: str, host_repo: str) -> list[dict]:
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
            if not repo.get("default_branch") or repo.get("size", 0) == 0:
                continue
            seen.add(full_name)
            repos.append(repo)

        if host_repo and host_repo not in seen:
            host_resp = self._request("GET", f"/repos/{host_repo}")
            if host_resp.status_code == 200:
                host_data = host_resp.json()
                if host_data.get("default_branch") and not host_data.get("archived"):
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

    def get_file_text(self, repo_full_name: str, branch: str, path: str) -> str | None:
        """Fetch UTF-8 source text for a repository file."""
        resp = self._request(
            "GET",
            f"/repos/{repo_full_name}/contents/{path}",
            params={"ref": branch},
            headers={"Accept": "application/vnd.github.raw+json"},
        )
        if resp.status_code != 200:
            return None
        if b"\x00" in resp.content:
            return None
        try:
            return resp.content.decode("utf-8")
        except UnicodeDecodeError:
            return None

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
        """Merge a validated AI maintenance PR and delete its temporary branch."""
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
    """Call Gemini to generate a structured maintenance proposal with model fallback."""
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
        try:
            response = gemini_client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=(
                        "You are a senior software engineer performing careful, "
                        "incremental code maintenance. Return valid JSON matching the "
                        "requested schema. The updated_code field must contain pure "
                        "source code with zero markdown code fences and zero emojis."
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
            if "404" in err_msg or "NOT_FOUND" in err_msg or "no longer available" in err_msg:
                print(f"[Model] {model_name} unavailable for key; trying next fallback.")
                continue
            raise

    assert last_exc is not None
    raise last_exc


def _run_git(args: list[str], cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess:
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


def commit_and_push_branch(
    repo_full_name: str,
    default_branch: str,
    branch_name: str,
    target_path: str,
    updated_code: str,
    commit_message: str,
    gh_token: str,
) -> bool:
    """Clone repo into a temp directory, commit as github-actions[bot], and push."""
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

        clone_url = f"https://github.com/{repo_full_name}.git"
        _run_git(
            [
                "clone",
                "--depth",
                "1",
                "--branch",
                default_branch,
                clone_url,
                str(repo_dir),
            ],
            cwd=tmp_path,
            env=git_env,
        )

        _run_git(["checkout", "-b", branch_name], cwd=repo_dir, env=git_env)
        _run_git(["config", "user.name", BOT_NAME], cwd=repo_dir, env=git_env)
        _run_git(["config", "user.email", BOT_EMAIL], cwd=repo_dir, env=git_env)

        dest_file = repo_dir / target_path
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        normalized_code = updated_code.rstrip("\r\n") + "\n"
        dest_file.write_text(normalized_code, encoding="utf-8", newline="\n")

        _run_git(["add", target_path], cwd=repo_dir, env=git_env)
        diff_check = subprocess.run(
            ["git", "diff", "--cached", "--quiet"],
            cwd=str(repo_dir),
            env=git_env,
            check=False,
        )
        if diff_check.returncode == 0:
            print(f"[Git] No effective diff for {target_path}; skipping commit.")
            return False

        _run_git(["commit", "-m", commit_message], cwd=repo_dir, env=git_env)
        _run_git(["push", "-u", "origin", branch_name], cwd=repo_dir, env=git_env)
        return True


def build_pr_body(
    category: CategoryConfig,
    repo_full_name: str,
    source_path: str,
    target_path: str,
    proposal: MaintenanceProposal,
    is_new_file: bool,
    model_used: str = GEMINI_MODEL,
) -> str:
    """Format a clean Pull Request description with review checklist."""
    action_label = (
        f"Added unit test `{target_path}` targeting `{source_path}`"
        if is_new_file
        else f"Updated `{target_path}`"
    )
    return (
        f"### What Was Changed\n"
        f"- **Repository:** `{repo_full_name}`\n"
        f"- **Category:** {category.title}\n"
        f"- **Scope:** {action_label}\n\n"
        f"{proposal.what_changed.strip()}\n\n"
        f"### Why It Improves Code Quality & Reliability\n"
        f"{proposal.why_it_improves.strip()}\n\n"
        f"### Review Checklist\n"
        f"- [ ] Diff is focused, non-breaking, and preserves intended behavior.\n"
        f"- [ ] Naming, docstrings/types, and edge-case handling look clean.\n"
        f"- [ ] No secrets, debug artifacts, or unintended file deletions introduced.\n\n"
        f"---\n"
        f"*Automated by Daily AI Maintenance (`{model_used}`); syntax and truncation "
        f"guardrails passed prior to PR creation.*"
    )


def pick_candidate_files(
    tree_blobs: list[dict],
    touched_files: set[str],
    category: CategoryConfig,
) -> list[str]:
    """Filter eligible source files from a repository git tree."""
    eligible: list[str] = []
    for blob in tree_blobs:
        path = blob.get("path", "")
        size = int(blob.get("size", 0) or 0)
        if size < MIN_SOURCE_BYTES or size > MAX_SOURCE_BYTES:
            continue
        if should_ignore_path(path):
            continue
        if path in touched_files:
            continue
        if category.slug == "unit-tests" and is_test_file(path):
            continue
        eligible.append(path)

    if category.slug == "unit-tests":
        python_files = [p for p in eligible if p.endswith(".py")]
        if python_files:
            random.shuffle(python_files)
            return python_files

    random.shuffle(eligible)
    return eligible


def _write_step_summary(opened_prs: list[dict]) -> None:
    """Append created PR links to GitHub Actions job summary when available."""
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    lines = ["## Daily AI Maintenance PR Summary\n"]
    if not opened_prs:
        lines.append("No Pull Requests were opened in this run.\n")
    else:
        for pr in opened_prs:
            status = "Merged" if pr.get("merged") else "Open for review"
            lines.append(
                f"- **{pr['repo']}** ({pr['category']} - {status}): "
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

    if not gh_pat:
        print(
            "[Warn] GH_PAT is not set; multi-repo PR creation may be limited to "
            "the host repository via GITHUB_TOKEN."
        )

    host_repo = os.environ.get("GITHUB_REPOSITORY", "jaindhruv1923/ARCHON").strip()
    owner = host_repo.split("/")[0] if "/" in host_repo else "jaindhruv1923"
    target_self_only = (
        os.environ.get("TARGET_SELF_ONLY", "false").strip().lower() == "true"
    )
    auto_merge = os.environ.get("AUTO_MERGE", "true").strip().lower() == "true"
    pr_override = os.environ.get("PR_COUNT_OVERRIDE", "auto")

    target_pr_count = determine_target_pr_count(pr_override)
    if target_pr_count == 0:
        print("[Info] Target PR count is 0; exiting cleanly.")
        _write_step_summary([])
        return 0

    gh = GitHubClient(gh_token)
    gemini_client = genai.Client(api_key=gemini_api_key)

    if target_self_only:
        resp = gh._request("GET", f"/repos/{host_repo}")
        resp.raise_for_status()
        repos = [resp.json()]
        print(f"[Discovery] Self-only mode enabled; targeting {host_repo}.")
    else:
        repos = gh.list_active_owner_repos(owner=owner, host_repo=host_repo)
        if not repos:
            print(
                f"ERROR: No active repositories found for owner '{owner}'.",
                file=sys.stderr,
            )
            return 1
        print(
            f"[Discovery] Found {len(repos)} active non-fork repositories under {owner}."
        )

    repo_open_counts: dict[str, int] = {}
    repo_touched_files: dict[str, set[str]] = {}
    repo_trees: dict[str, list[dict]] = {}

    now_utc = datetime.now(timezone.utc)
    day_of_year = now_utc.timetuple().tm_yday
    date_tag = now_utc.strftime("%Y%m%d")

    opened_prs: list[dict] = []
    encountered_generation_failure = False
    active_model_candidates = list(GEMINI_MODEL_CANDIDATES)

    for pr_slot in range(target_pr_count):
        category = CATEGORIES[(day_of_year + pr_slot) % len(CATEGORIES)]
        print(
            f"\n[PR {pr_slot + 1}/{target_pr_count}] Category: {category.title} "
            f"({category.slug})"
        )

        pr_created = False
        used_files_this_attempt: set[tuple[str, str]] = set()

        for attempt in range(1, MAX_ATTEMPTS_PER_PR + 1):
            shuffled_repos = repos[:]
            random.shuffle(shuffled_repos)

            chosen_repo: dict | None = None
            chosen_source_path: str | None = None

            for repo_info in shuffled_repos:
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

                candidates = pick_candidate_files(
                    tree_blobs=repo_trees[full_name],
                    touched_files=repo_touched_files[full_name],
                    category=category,
                )
                candidates = [
                    p for p in candidates if (full_name, p) not in used_files_this_attempt
                ]
                if not candidates:
                    continue

                chosen_repo = repo_info
                chosen_source_path = candidates[0]
                break

            if not chosen_repo or not chosen_source_path:
                print(
                    f"[Attempt {attempt}/{MAX_ATTEMPTS_PER_PR}] No eligible repo/file "
                    "available (open PR limits or file filters reached)."
                )
                break

            full_name = chosen_repo["full_name"]
            default_branch = chosen_repo["default_branch"]
            used_files_this_attempt.add((full_name, chosen_source_path))

            print(
                f"[Attempt {attempt}/{MAX_ATTEMPTS_PER_PR}] Inspecting "
                f"{full_name}:{chosen_source_path}"
            )

            source_code = gh.get_file_text(full_name, default_branch, chosen_source_path)
            if not source_code:
                print("[Retry] Empty or unreadable/binary file; trying another.")
                continue

            line_count = len(source_code.splitlines())
            if line_count < 8 or line_count > MAX_SOURCE_LINES:
                print(
                    f"[Retry] Skipping {chosen_source_path} ({line_count} lines outside "
                    f"8..{MAX_SOURCE_LINES} range)."
                )
                continue

            is_new_file = category.slug == "unit-tests"
            existing_paths = {b.get("path", "") for b in repo_trees[full_name]}
            target_path = (
                compute_test_target_path(chosen_source_path, existing_paths)
                if is_new_file
                else chosen_source_path
            )

            try:
                proposal, model_used = generate_improvement(
                    gemini_client=gemini_client,
                    category=category,
                    repo_full_name=full_name,
                    source_path=chosen_source_path,
                    target_path=target_path,
                    source_code=source_code,
                    is_new_file=is_new_file,
                    model_candidates=active_model_candidates,
                )
                if model_used != active_model_candidates[0]:
                    active_model_candidates = [model_used] + [
                        m for m in active_model_candidates if m != model_used
                    ]
            except Exception as exc:
                encountered_generation_failure = True
                print(f"[Retry] Gemini generation error: {exc}")
                continue

            is_valid, reason = validate_generated_code(
                original_code=source_code,
                generated_code=proposal.updated_code,
                target_path=target_path,
                is_new_file=is_new_file,
            )
            if not is_valid:
                encountered_generation_failure = True
                print(f"[Retry] Guardrail rejected output for {chosen_source_path}: {reason}")
                continue

            short_id = uuid.uuid4().hex[:6]
            branch_name = f"ai-maint/{category.slug}-{date_tag}-{short_id}"
            subject = proposal.commit_summary.strip().rstrip(".")
            if len(subject) > 65:
                subject = subject[:62].rstrip() + "..."
            commit_msg = f"{category.commit_prefix}: {subject}"

            try:
                committed = commit_and_push_branch(
                    repo_full_name=full_name,
                    default_branch=default_branch,
                    branch_name=branch_name,
                    target_path=target_path,
                    updated_code=proposal.updated_code,
                    commit_message=commit_msg,
                    gh_token=gh_token,
                )
                if not committed:
                    continue

                pr_title = (
                    f"[AI Maintenance] {category.title}: Improve "
                    f"{os.path.basename(chosen_source_path)}"
                )
                pr_body = build_pr_body(
                    category=category,
                    repo_full_name=full_name,
                    source_path=chosen_source_path,
                    target_path=target_path,
                    proposal=proposal,
                    is_new_file=is_new_file,
                    model_used=model_used,
                )
                pr_data = gh.create_pull_request(
                    repo_full_name=full_name,
                    title=pr_title,
                    head=branch_name,
                    base=default_branch,
                    body=pr_body,
                )
            except Exception as exc:
                encountered_generation_failure = True
                print(f"[Retry] Git/PR creation failed for {full_name}: {exc}")
                continue

            pr_url = pr_data.get("html_url", "")
            pr_number = int(pr_data["number"])
            print(f"[Success] Opened PR: {pr_url}")

            merged = False
            if auto_merge:
                try:
                    merged = gh.merge_pull_request(
                        repo_full_name=full_name,
                        pr_number=pr_number,
                        branch_name=branch_name,
                        pr_title=pr_title,
                    )
                    if merged:
                        print(f"[Merged] Auto-merged PR #{pr_number} into {default_branch}.")
                except Exception as exc:
                    print(f"[Info] Auto-merge check failed for #{pr_number}: {exc}")

            opened_prs.append(
                {
                    "repo": full_name,
                    "category": category.title,
                    "title": pr_title,
                    "url": pr_url,
                    "merged": merged,
                }
            )
            if not merged:
                repo_open_counts[full_name] += 1
            repo_touched_files[full_name].add(chosen_source_path)
            if is_new_file:
                repo_touched_files[full_name].add(target_path)
            pr_created = True
            break

        if not pr_created:
            print(
                f"[Warn] Could not open PR {pr_slot + 1}/{target_pr_count} after "
                f"{MAX_ATTEMPTS_PER_PR} attempts."
            )

    _write_step_summary(opened_prs)
    print(f"\n[Done] Opened {len(opened_prs)}/{target_pr_count} PR(s).")
    if not opened_prs and encountered_generation_failure:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
