from __future__ import annotations

import base64
import os
from typing import Any
import requests

from src.config import get_settings

def get_github_api_base() -> str:
    """Resolve the configured GitHub REST API base URL from active Settings."""
    return get_settings().github_api_base


def _validate_owner_repo(owner: str, repo: str) -> tuple[str, str]:
    """Validate and normalize GitHub repository owner and name."""
    clean_owner = owner.strip() if isinstance(owner, str) else ""
    clean_repo = repo.strip() if isinstance(repo, str) else ""
    if not clean_owner:
        raise ValueError("Repository owner cannot be empty.")
    if not clean_repo:
        raise ValueError("Repository name cannot be empty.")
    return clean_owner, clean_repo


def get_auth_headers(token: str | None = None) -> dict[str, str]:
    tok = token or get_settings().github_token
    if not tok:
        return {}
    if tok.startswith("github_pat_"):
        return {"Authorization": f"Bearer {tok}"}
    return {"Authorization": f"token {tok}"}


def get_repo_tree(
    owner: str,
    repo: str,
    token: str | None = None,
    branch: str = "main",
) -> list[dict[str, Any]]:
    """
    Fetch the full recursive file tree for a GitHub repo.

    Returns a list of dicts like:
        {"path": "app/routes.py", "type": "blob", "sha": "..."}
    """
    clean_owner, clean_repo = _validate_owner_repo(owner, repo)
    clean_branch = branch.strip() if isinstance(branch, str) and branch.strip() else "main"
    url = f"{get_github_api_base()}/repos/{clean_owner}/{clean_repo}/git/trees/{clean_branch}"
    params = {"recursive": "1"}
    headers = get_auth_headers(token)

    response = requests.get(url, headers=headers, params=params)

    if response.status_code == 404:
        raise ValueError(f"Repo or branch not found: {clean_owner}/{clean_repo}@{clean_branch}")
    if response.status_code == 403:
        raise RuntimeError("Rate limit hit or access forbidden")
    response.raise_for_status()  # catches any other unexpected error

    data = response.json()

    # Only keep files ("blob"), not folders ("tree")
    files = [item for item in data["tree"] if item["type"] == "blob"]
    return files



def get_file_content(
    owner: str,
    repo: str,
    path: str,
    token: str | None = None,
    ref: str | None = None,
) -> str | None:
    """
    Fetch and decode the raw text content of a single file in a repo.

    Args:
        owner: GitHub repository owner.
        repo: GitHub repository name.
        path: File path within the repository.
        token: Optional GitHub personal access token.
        ref: Optional Git ref (branch name, tag, or commit SHA) to fetch from.
            Defaults to the repository's default branch when omitted.

    Returns the file content as a string, or None if it's binary/undecodable.
    """
    clean_owner, clean_repo = _validate_owner_repo(owner, repo)
    clean_path = path.strip() if isinstance(path, str) else ""
    if not clean_path:
        raise ValueError("File path cannot be empty.")
    url = f"{get_github_api_base()}/repos/{clean_owner}/{clean_repo}/contents/{clean_path}"
    headers = get_auth_headers(token)
    clean_ref = ref.strip() if isinstance(ref, str) and ref.strip() else None

    if clean_ref:
        response = requests.get(url, headers=headers, params={"ref": clean_ref})
    else:
        response = requests.get(url, headers=headers)

    if response.status_code == 404:
        raise ValueError(f"File not found: {clean_path}")
    if response.status_code == 403:
        raise RuntimeError("Rate limit hit or access forbidden")
    response.raise_for_status()

    data = response.json()

    # GitHub returns file content base64-encoded
    raw_bytes = base64.b64decode(data["content"])

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        # It's binary (image, compiled file, etc.) - can't treat as text
        return None


def get_default_branch(owner: str, repo: str, token: str | None = None) -> str:
    """
    Fetch the default branch for a GitHub repository.
    Returns the branch name (e.g., 'main' or 'master').
    """
    clean_owner, clean_repo = _validate_owner_repo(owner, repo)
    url = f"{get_github_api_base()}/repos/{clean_owner}/{clean_repo}"
    headers = get_auth_headers(token)

    response = requests.get(url, headers=headers)
    if response.status_code == 404:
        raise ValueError(f"Repo not found: {clean_owner}/{clean_repo}")
    if response.status_code == 403:
        raise RuntimeError("Rate limit hit or access forbidden")
    response.raise_for_status()

    data = response.json()
    return data.get("default_branch", "main")


def get_latest_commit_sha(owner: str, repo: str, token: str | None = None, branch: str = "main") -> str:
    """
    Fetch the latest commit SHA for a specific branch of a GitHub repository.
    """
    clean_owner, clean_repo = _validate_owner_repo(owner, repo)
    clean_branch = branch.strip() if isinstance(branch, str) and branch.strip() else "main"
    url = f"{get_github_api_base()}/repos/{clean_owner}/{clean_repo}/commits/{clean_branch}"
    headers = get_auth_headers(token)

    response = requests.get(url, headers=headers)
    if response.status_code == 404:
        raise ValueError(f"Repo or branch not found: {clean_owner}/{clean_repo}@{clean_branch}")
    if response.status_code == 403:
        raise RuntimeError("Rate limit hit or access forbidden")
    response.raise_for_status()

    data = response.json()
    return data["sha"]


def __getattr__(name: str) -> Any:
    """Support lazy lookup of legacy module-level GITHUB_API_BASE constant."""
    if name == "GITHUB_API_BASE":
        return get_github_api_base()
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


if __name__ == "__main__":
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        raise RuntimeError("Set GITHUB_TOKEN environment variable first")

    files = get_repo_tree("miguelgrinberg", "microblog", token)
    print(f"Found {len(files)} files")

    # Test fetching one specific file's content
    content = get_file_content("miguelgrinberg", "microblog", "app/auth/routes.py", token)
    if content is None:
        print("File was binary, could not decode")
    else:
        print(content[:500])  # print first 500 characters only