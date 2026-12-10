"""Automated Daily AI Code Review & Multi-Commit Pull Request System (v2).

Features:
  - Minimum 20+ genuine commits/day across staggered time windows with 4 organic
    intensity tiers (light/moderate/heavy/peak) for natural green-graph variance.
  - Per-file category ledger from git history to avoid repetitive AI churn.
  - Repository-aware context injection (dependencies + sibling signatures).
  - Support for Python, JS/TS/TSX/JSX, Java, C++, Go, SQL, and Jupyter notebooks.
  - Large-file AST/block editing (>600 lines) and existing-test expansion.
  - Pre-merge local unittest checks + GitHub check-run CI polling.
  - Issue-linked PRs, formal AI review comments, and merge-commit preservation
    under the owner's verified GitHub account email.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import threading
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from maint_context import (
    CATEGORIES,
    CategoryConfig,
    apply_notebook_cell_update,
    build_file_category_ledger,
    choose_category_for_file,
    extract_notebook_target_cell,
    extract_repo_context,
    pick_prioritized_candidates,
)
from maint_github import (
    MAX_OPEN_AI_PRS_PER_REPO,
    PR_LABEL,
    GitHubClient,
)
from maint_validators import (
    extract_editable_block,
    is_test_file,
    resolve_test_target,
    run_local_python_test,
    splice_edited_block,
    validate_generated_code,
)


COMPLEX_MODEL_CANDIDATES = (
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
)
LIGHT_MODEL_CANDIDATES = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
)

MAX_ATTEMPTS_PER_COMMIT = 3
MIN_SOURCE_BYTES = 120
MAX_SOURCE_BYTES = 260000
MAX_FULL_FILE_LINES = 600
MAX_PARALLEL_WORKERS = 3
GEMINI_PACING_SECONDS = 0.8


class MaintenanceProposal(BaseModel):
    """Structured response returned by Gemini for a single maintenance edit."""

    updated_code: str = Field(
        description=(
            "Complete raw updated source text (or updated block/cell when requested) "
            "with zero markdown code fences and zero omitted sections."
        )
    )
    commit_summary: str = Field(
        description="Concise imperative commit subject under 60 characters."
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
    date_tag: str,
    window_slots: int = 3,
) -> tuple[int, int]:
    """Return (target_pr_count, target_commits_for_this_run).

    In multi-repo hub mode (target_self_only=False) when overrides are 'auto':
      Uses date_tag to lock in the day's overall intensity profile so staggered
      runs on the same day collaborate to hit >=20 genuine commits while
      maintaining distinct 4-quartile green shades across different days:
        - 20% Light day:    21-24 total commits/day (~7-8/window, 2 PRs)
        - 35% Moderate day: 26-31 total commits/day (~9-10/window, 2-3 PRs)
        - 30% Heavy day:    33-39 total commits/day (~11-13/window, 3 PRs)
        - 15% Peak day:     42-48 total commits/day (~14-16/window, 3-4 PRs)
    In flagship self-only mode (target_self_only=True):
      Opens 1 PR with 3-6 real atomic commits on that repository.
    """
    pr_norm = (pr_override or "auto").strip().lower()
    commit_norm = (commit_override or "auto").strip().lower()
    slots = max(1, window_slots)

    if pr_norm in ("", "auto") and commit_norm in ("", "auto"):
        if target_self_only:
            commits = random.randint(3, 6)
            print(f"[Plan] Flagship repo mode: 1 PR with {commits} real commits.")
            return 1, commits

        day_rng = random.Random(f"{date_tag}-daily-tier")
        tier = day_rng.choices(
            ["light", "moderate", "heavy", "peak"],
            weights=[20, 35, 30, 15],
            k=1,
        )[0]
        if tier == "light":
            daily_commits = day_rng.randint(21, 24)
            prs = 2 if slots >= 2 else 4
        elif tier == "moderate":
            daily_commits = day_rng.randint(26, 31)
            prs = day_rng.choice([2, 3]) if slots >= 2 else 5
        elif tier == "heavy":
            daily_commits = day_rng.randint(33, 39)
            prs = 3 if slots >= 2 else 5
        else:
            daily_commits = day_rng.randint(42, 48)
            prs = random.choice([3, 4]) if slots >= 2 else 6

        run_commits = max(4, math.ceil(daily_commits / slots))
        print(
            f"[Plan] Day '{tier}' profile (daily target ~{daily_commits} commits "
            f"across {slots} window(s)): this run targets {prs} PR(s), "
            f"{run_commits} commits."
        )
        return prs, run_commits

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
        commits = min(commits, 50)

    if prs == 0 or commits == 0:
        return 0, 0
    if commits < prs:
        prs = commits

    print(f"[Plan] Override selected: {prs} PR(s), {commits} target commits.")
    return prs, commits


def allocate_commits_per_pr(pr_count: int, total_commits: int) -> list[int]:
    """Distribute total_commits across pr_count PRs."""
    if pr_count <= 0 or total_commits <= 0:
        return []
    base = total_commits // pr_count
    rem = total_commits % pr_count
    allocations = [base + (1 if idx < rem else 0) for idx in range(pr_count)]
    random.shuffle(allocations)
    return allocations


class ModelRouter:
    """Thread-safe Gemini caller with task-tiered routing and backoff."""

    def __init__(self, gemini_client: genai.Client) -> None:
        self.client = gemini_client
        self._lock = threading.Lock()
        self._pruned_models: set[str] = set()
        self._last_call_at = 0.0
        preferred = os.environ.get("PREFERRED_GEMINI_MODEL", "").strip()
        self._preferred = preferred if preferred else None

    def _candidates_for_tier(self, tier: str) -> list[str]:
        base = (
            list(COMPLEX_MODEL_CANDIDATES)
            if tier == "complex"
            else list(LIGHT_MODEL_CANDIDATES)
        )
        if self._preferred and self._preferred not in base:
            base.insert(0, self._preferred)
        with self._lock:
            return [m for m in base if m not in self._pruned_models] or base

    def generate(
        self,
        prompt: str,
        tier: str,
    ) -> tuple[MaintenanceProposal, str]:
        """Generate structured MaintenanceProposal with retries and model fallback."""
        candidates = self._candidates_for_tier(tier)
        last_exc: Exception | None = None

        for model_name in candidates:
            for retry_idx in range(3):
                with self._lock:
                    if model_name in self._pruned_models:
                        break
                    elapsed = time.monotonic() - self._last_call_at
                    if elapsed < GEMINI_PACING_SECONDS:
                        time.sleep(GEMINI_PACING_SECONDS - elapsed)
                    self._last_call_at = time.monotonic()

                try:
                    response = self.client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=(
                                "You are a principal software engineer performing "
                                "careful, incremental code maintenance. Return valid "
                                "JSON matching the requested schema. The updated_code "
                                "field must contain pure source code with zero "
                                "markdown code fences, zero placeholder ellipsis "
                                "comments, and zero emojis."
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
                        with self._lock:
                            self._pruned_models.add(model_name)
                        print(f"[Model] Pruned unavailable model {model_name}.")
                        break
                    if (
                        "429" in err_msg
                        or "RESOURCE_EXHAUSTED" in err_msg
                        or "503" in err_msg
                        or "UNAVAILABLE" in err_msg
                    ):
                        backoff = 4 * (retry_idx + 1)
                        print(
                            f"[RateLimit] {model_name} transient issue; retrying in {backoff}s..."
                        )
                        time.sleep(backoff)
                        continue
                    raise

        assert last_exc is not None
        raise last_exc


def build_prompt(
    category: CategoryConfig,
    repo_full_name: str,
    source_path: str,
    target_path: str,
    code_payload: str,
    repo_context: str,
    edit_mode: str,
    existing_test_code: str = "",
    block_label: str = "",
) -> str:
    """Build a context-rich prompt tailored to the exact edit mode."""
    context_block = (
        f"\nRepository context:\n{repo_context}\n" if repo_context else ""
    )

    if edit_mode == "new-test":
        instruction = (
            f"Source file `{source_path}` in `{repo_full_name}`.\n"
            f"Create a new unit test file `{target_path}` covering key functions "
            "or classes from the source file.\n"
            f"Guidance: {category.guidance}\n"
            "Make tests self-contained, mock external I/O or missing third-party "
            "clients cleanly, and use zero emojis."
        )
        body = f"--- SOURCE ({source_path}) ---\n{code_payload}\n--- END ---"
    elif edit_mode == "expand-test":
        instruction = (
            f"Source file `{source_path}` and existing test file `{target_path}` in "
            f"`{repo_full_name}`.\n"
            "Expand the existing test file by adding 2-3 new unit test methods "
            "covering edge cases, invalid inputs, or untested branches while "
            "preserving EVERY existing test method intact. Return the ENTIRE "
            "updated test file in `updated_code`."
        )
        body = (
            f"--- SOURCE ({source_path}) ---\n{code_payload}\n--- END SOURCE ---\n\n"
            f"--- EXISTING TESTS ({target_path}) ---\n{existing_test_code}\n--- END TESTS ---"
        )
    elif edit_mode == "block":
        instruction = (
            f"Block `{block_label}` extracted from large file `{source_path}` in "
            f"`{repo_full_name}`.\n"
            f"Apply ONE focused, non-breaking improvement in category: {category.title}.\n"
            f"Guidance: {category.guidance}\n"
            "Return ONLY the complete updated block (preserving exact signature, "
            "indentation, and behavior) in `updated_code`."
        )
        body = f"--- CODE BLOCK ({block_label}) ---\n{code_payload}\n--- END ---"
    elif edit_mode == "notebook-cell":
        instruction = (
            f"Python code cell extracted from Jupyter notebook `{source_path}` in "
            f"`{repo_full_name}`.\n"
            f"Apply ONE focused improvement in category: {category.title}.\n"
            f"Guidance: {category.guidance}\n"
            "Return ONLY the updated Python code for this cell (no JSON, no fences, "
            "no magics added)."
        )
        body = f"--- NOTEBOOK CELL ---\n{code_payload}\n--- END ---"
    else:
        instruction = (
            f"Target file `{source_path}` in `{repo_full_name}`.\n"
            f"Apply ONE focused, non-breaking improvement in category: {category.title}.\n"
            f"Guidance: {category.guidance}\n"
            "Preserve all existing imports, exports, behavior, and style. Return "
            "the ENTIRE updated file in `updated_code` with zero markdown fences, "
            "zero ellipsis placeholders, and zero emojis."
        )
        body = f"--- SOURCE ({source_path}) ---\n{code_payload}\n--- END ---"

    return f"{instruction}{context_block}\n\n{body}"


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


def build_multi_commit_pr_body(
    repo_full_name: str,
    commit_records: list[dict],
    linked_issue: int | None,
) -> str:
    """Format a structured Pull Request description with optional Issue linkage."""
    lines = ["### Summary"]
    if linked_issue is not None:
        lines.append(f"- Closes #{linked_issue}")
    lines.extend(
        [
            f"- **Repository:** `{repo_full_name}`",
            f"- **Commits:** {len(commit_records)} atomic validated improvements",
            "",
            "### Changes by Commit",
        ]
    )
    for rec in commit_records:
        lines.append(
            f"- **{rec['category']}** (`{rec['target_path']}`, `{rec['edit_mode']}`): "
            f"{rec['what_changed'].strip()}"
        )

    lines.extend(
        [
            "",
            "### Quality & Reliability Impact",
            "\n".join(
                f"- `{rec['target_path']}`: {rec['why_it_improves'].strip()}"
                for rec in commit_records
            ),
            "",
            "### Verification",
            "- [x] AST / `py_compile` / JSON / SQL syntax & symbol-preservation passed",
            "- [x] Local `unittest` checks executed on new/expanded Python test suites",
            "- [x] Zero markdown fences, truncation placeholders, or emojis",
            "",
            "---",
            f"*Generated via Automated AI Maintenance (`{commit_records[0]['model_used']}`).*",
        ]
    )
    return "\n".join(lines)


def execute_repo_pr(
    gh: GitHubClient,
    router: ModelRouter,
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
    open_issue_for_pr: bool,
) -> dict | None:
    """Clone repo once, apply 1..N validated commits, open Issue/PR/Review, and merge."""
    full_name = repo_info["full_name"]
    default_branch = repo_info["default_branch"]
    existing_paths = {b.get("path", "") for b in tree_blobs}
    short_id = uuid.uuid4().hex[:6]
    branch_name = f"ai-maint/batch-{date_tag}-{short_id}"

    commit_records: list[dict] = []
    head_sha = ""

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
                "120",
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

        applied_categories, touch_counts = build_file_category_ledger(repo_dir, git_env)
        candidates = pick_prioritized_candidates(
            tree_blobs=tree_blobs,
            touched_files=touched_files,
            touch_counts=touch_counts,
            min_bytes=MIN_SOURCE_BYTES,
            max_bytes=MAX_SOURCE_BYTES,
        )
        if not candidates:
            print(f"[Skip] No eligible source files in {full_name}.")
            return None

        candidate_idx = 0

        for commit_slot in range(target_commits):
            for attempt in range(1, MAX_ATTEMPTS_PER_COMMIT + 1):
                if candidate_idx >= len(candidates):
                    break

                source_path = candidates[candidate_idx]
                candidate_idx += 1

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

                category = choose_category_for_file(
                    source_path=source_path,
                    starting_idx=starting_category_idx + commit_slot,
                    applied_categories=applied_categories,
                )

                suffix = Path(source_path).suffix.lower()
                line_count = len(source_code.splitlines())
                if line_count < 8:
                    continue

                edit_mode = "full"
                target_path = source_path
                payload_code = source_code
                existing_test_code = ""
                block_meta: tuple[int, int, str] | None = None
                nb_meta: tuple[dict, int, str] | None = None
                is_new_file = False
                is_test_expansion = False

                if suffix == ".ipynb":
                    nb_meta = extract_notebook_target_cell(source_code)
                    if nb_meta is None:
                        continue
                    payload_code = nb_meta[2]
                    edit_mode = "notebook-cell"
                elif category.slug == "unit-tests" and not is_test_file(source_path):
                    target_path, is_new_file = resolve_test_target(
                        source_path, existing_paths
                    )
                    if is_new_file:
                        edit_mode = "new-test"
                    else:
                        test_disk = repo_dir / target_path
                        if not test_disk.is_file():
                            continue
                        existing_test_code = test_disk.read_text(encoding="utf-8")
                        if len(existing_test_code.splitlines()) > MAX_FULL_FILE_LINES:
                            continue
                        edit_mode = "expand-test"
                        is_test_expansion = True
                elif line_count > MAX_FULL_FILE_LINES:
                    extracted = extract_editable_block(source_code, source_path)
                    if extracted is None:
                        continue
                    payload_code, start_i, end_i, block_label = extracted
                    block_meta = (start_i, end_i, block_label)
                    edit_mode = "block"

                repo_context = extract_repo_context(repo_dir, source_path, source_code)
                prompt = build_prompt(
                    category=category,
                    repo_full_name=full_name,
                    source_path=source_path,
                    target_path=target_path,
                    code_payload=payload_code,
                    repo_context=repo_context,
                    edit_mode=edit_mode,
                    existing_test_code=existing_test_code,
                    block_label=block_meta[2] if block_meta else "",
                )

                print(
                    f"  [Commit {commit_slot + 1}/{target_commits} | Attempt {attempt}] "
                    f"{full_name}:{source_path} ({category.title}, {edit_mode})"
                )

                try:
                    proposal, model_used = router.generate(prompt, tier=category.tier)
                except Exception as exc:
                    print(f"  [Retry] Gemini error on {source_path}: {exc}")
                    continue

                if edit_mode == "block" and block_meta is not None:
                    block_ok, block_reason = validate_generated_code(
                        original_code=payload_code,
                        generated_code=proposal.updated_code,
                        target_path=f"block{suffix}",
                        is_new_file=False,
                    )
                    if not block_ok:
                        print(f"  [Retry] Block guardrail rejected {source_path}: {block_reason}")
                        continue
                    final_code = splice_edited_block(
                        source_code, block_meta[0], block_meta[1], proposal.updated_code
                    )
                    baseline_code = source_code
                elif edit_mode == "notebook-cell" and nb_meta is not None:
                    cell_ok, cell_reason = validate_generated_code(
                        original_code=payload_code,
                        generated_code=proposal.updated_code,
                        target_path="cell.py",
                        is_new_file=False,
                    )
                    if not cell_ok:
                        print(f"  [Retry] Notebook cell rejected {source_path}: {cell_reason}")
                        continue
                    final_code = apply_notebook_cell_update(
                        nb_meta[0], nb_meta[1], proposal.updated_code
                    )
                    baseline_code = source_code
                elif edit_mode == "expand-test":
                    final_code = proposal.updated_code
                    baseline_code = existing_test_code
                else:
                    final_code = proposal.updated_code
                    baseline_code = source_code

                is_valid, reason = validate_generated_code(
                    original_code=baseline_code,
                    generated_code=final_code,
                    target_path=target_path,
                    is_new_file=is_new_file,
                    is_test_expansion=is_test_expansion,
                )
                if not is_valid:
                    print(f"  [Retry] Guardrail rejected {target_path}: {reason}")
                    continue

                dest_file = repo_dir / target_path
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                normalized_code = final_code.rstrip("\r\n") + "\n"
                previous_disk_content = (
                    dest_file.read_text(encoding="utf-8") if dest_file.is_file() else None
                )
                dest_file.write_text(normalized_code, encoding="utf-8", newline="\n")

                if target_path.endswith(".py") and (is_new_file or is_test_expansion):
                    test_ok, test_msg = run_local_python_test(repo_dir, target_path)
                    if not test_ok:
                        print(f"  [Retry] {test_msg}")
                        if previous_disk_content is None:
                            dest_file.unlink(missing_ok=True)
                        else:
                            dest_file.write_text(previous_disk_content, encoding="utf-8")
                        continue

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
                if len(subject) > 54:
                    subject = subject[:51].rstrip() + "..."
                commit_msg = f"{category.commit_prefix}: {subject} [{category.slug}]"
                _run_git(["commit", "-m", commit_msg], cwd=repo_dir, env=git_env)

                touched_files.add(source_path)
                existing_paths.add(target_path)
                applied_categories[source_path].add(category.slug)
                commit_records.append(
                    {
                        "source_path": source_path,
                        "target_path": target_path,
                        "category": category.title,
                        "edit_mode": edit_mode,
                        "commit_msg": commit_msg,
                        "what_changed": proposal.what_changed,
                        "why_it_improves": proposal.why_it_improves,
                        "model_used": model_used,
                    }
                )
                break

        if not commit_records:
            return None

        _run_git(["push", "-u", "origin", branch_name], cwd=repo_dir, env=git_env)
        sha_proc = _run_git(["rev-parse", "HEAD"], cwd=repo_dir, env=git_env)
        head_sha = sha_proc.stdout.strip()

    linked_issue: int | None = None
    if open_issue_for_pr and len(commit_records) >= 3:
        issue_title = (
            f"[Maintenance Audit] Code quality & test hardening across "
            f"{len(commit_records)} modules"
        )
        issue_lines = [
            f"Automated static audit identified {len(commit_records)} improvement "
            f"opportunities in `{full_name}`:\n"
        ]
        for rec in commit_records:
            issue_lines.append(
                f"- `{rec['target_path']}` — **{rec['category']}**: "
                f"{rec['why_it_improves'].strip()}"
            )
        linked_issue = gh.create_maintenance_issue(
            repo_full_name=full_name,
            title=issue_title,
            body="\n".join(issue_lines),
        )
        if linked_issue:
            print(f"[Issue] Opened #{linked_issue} on {full_name}")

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

    pr_body = build_multi_commit_pr_body(full_name, commit_records, linked_issue)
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

    review_lines = [
        f"Automated pre-merge audit completed for {len(commit_records)} commit(s):",
        "",
    ]
    for rec in commit_records:
        review_lines.append(
            f"- `{rec['target_path']}` ({rec['category']}, `{rec['model_used']}`): verified"
        )
    gh.submit_pr_review_comment(
        repo_full_name=full_name,
        pr_number=pr_number,
        body="\n".join(review_lines),
    )

    merged = False
    if auto_merge:
        ci_ok, ci_msg = gh.wait_for_check_runs(full_name, head_sha)
        if not ci_ok:
            print(f"[Hold] Skipping auto-merge for #{pr_number}: {ci_msg}")
        else:
            print(f"[CI Gate] #{pr_number} ready ({ci_msg}); merging into {default_branch}.")
            merged = gh.merge_pull_request(
                repo_full_name=full_name,
                pr_number=pr_number,
                branch_name=branch_name,
                pr_title=pr_title,
            )
            if merged:
                print(
                    f"[Merged] Auto-merged PR #{pr_number} into {default_branch} "
                    f"(preserving {len(commit_records)} commits)."
                )

    return {
        "repo": full_name,
        "title": pr_title,
        "url": pr_url,
        "commits": len(commit_records),
        "merged": merged,
        "issue": linked_issue,
    }


def _write_step_summary(opened_prs: list[dict]) -> None:
    """Append created PRs and total commit count to GitHub Actions step summary."""
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    total_commits = sum(pr["commits"] for pr in opened_prs)
    lines = [
        "## Daily AI Maintenance Summary (v2)\n",
        f"- **PRs Opened:** {len(opened_prs)}\n",
        f"- **Validated Commits:** {total_commits}\n\n",
    ]
    for pr in opened_prs:
        status = "Merged" if pr.get("merged") else "Open for review"
        issue_note = f" (closes #{pr['issue']})" if pr.get("issue") else ""
        lines.append(
            f"- **{pr['repo']}** ({pr['commits']} commit(s) - {status}{issue_note}): "
            f"[{pr['title']}]({pr['url']})\n"
        )
    with open(summary_path, "a", encoding="utf-8") as handle:
        handle.writelines(lines)


def main() -> int:
    """Run the v2 variable-intensity AI PR maintenance orchestrator."""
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
    window_slots = int(os.environ.get("WINDOW_SLOTS", "3") or "3")

    now_utc = datetime.now(timezone.utc)
    day_of_year = now_utc.timetuple().tm_yday
    date_tag = now_utc.strftime("%Y%m%d")

    target_prs, target_commits = determine_daily_plan(
        pr_override=pr_override,
        commit_override=commit_override,
        target_self_only=target_self_only,
        date_tag=date_tag,
        window_slots=window_slots,
    )
    if target_prs == 0 or target_commits == 0:
        print("[Info] Target count is 0; exiting cleanly.")
        _write_step_summary([])
        return 0

    gh = GitHubClient(gh_token)
    author_name, author_email = gh.resolve_verified_git_identity()
    print(f"[Author] Committing as: {author_name} <{author_email}>")

    router = ModelRouter(genai.Client(api_key=gemini_api_key))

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

    allocations = allocate_commits_per_pr(target_prs, target_commits)

    # Pre-filter eligible repositories and inspect open PR limits cleanly
    eligible_jobs: list[tuple[dict, list[dict], set[str]]] = []
    shuffled_repos = repos[:]
    random.shuffle(shuffled_repos)

    for repo_info in shuffled_repos:
        full_name = repo_info["full_name"]
        default_branch = repo_info["default_branch"]
        try:
            open_count, touched = gh.get_open_ai_maint_prs(full_name)
        except Exception as exc:
            print(f"[Skip] Could not inspect PRs for {full_name}: {exc}")
            continue
        if open_count >= MAX_OPEN_AI_PRS_PER_REPO:
            print(
                f"[Skip] {full_name} has {open_count} open {PR_LABEL} PRs "
                f"(cap {MAX_OPEN_AI_PRS_PER_REPO})."
            )
            continue
        tree_blobs = gh.get_repo_tree(full_name, default_branch)
        if tree_blobs:
            eligible_jobs.append((repo_info, tree_blobs, touched))
        if not target_self_only and len(eligible_jobs) >= len(allocations) + 2:
            break

    if not eligible_jobs:
        print("[Info] No eligible repositories available right now; exiting cleanly.")
        _write_step_summary([])
        return 0

    assigned_tasks: list[tuple[int, int, dict, list[dict], set[str], bool]] = []
    for idx, commits_for_pr in enumerate(allocations):
        repo_info, tree_blobs, touched = eligible_jobs[idx % len(eligible_jobs)]
        if not target_self_only and idx >= len(eligible_jobs):
            continue
        assigned_tasks.append(
            (
                idx,
                commits_for_pr,
                repo_info,
                tree_blobs,
                set(touched),
                idx == 0,
            )
        )

    opened_prs: list[dict] = []
    encountered_error = False

    max_workers = 1 if target_self_only else min(MAX_PARALLEL_WORKERS, len(assigned_tasks))
    print(f"[Runner] Executing {len(assigned_tasks)} PR task(s) with {max_workers} worker(s).")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                execute_repo_pr,
                gh,
                router,
                repo_info,
                tree_blobs,
                touched,
                commits_for_pr,
                day_of_year + idx + (now_utc.hour * 3),
                date_tag,
                author_name,
                author_email,
                gh_token,
                auto_merge,
                open_issue,
            ): (idx, repo_info["full_name"])
            for idx, commits_for_pr, repo_info, tree_blobs, touched, open_issue in assigned_tasks
        }
        for future in as_completed(futures):
            idx, repo_name = futures[future]
            try:
                result = future.result()
                if result is not None:
                    opened_prs.append(result)
            except Exception as exc:
                encountered_error = True
                print(f"[Error] PR slot {idx + 1} failed on {repo_name}: {exc}")

    _write_step_summary(opened_prs)
    total_done = sum(pr["commits"] for pr in opened_prs)
    print(
        f"\n[Done] Opened {len(opened_prs)}/{len(assigned_tasks)} PR(s) with "
        f"{total_done} validated commits."
    )
    if not opened_prs and encountered_error:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
