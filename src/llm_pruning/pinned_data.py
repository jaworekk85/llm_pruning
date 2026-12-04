"""Resolve files of pinned Hugging Face dataset revisions to local paths.

Lookup order: ``<local_root>/<repo>/<revision>/<filename>`` (e.g. a resumable curl
download into an ignored directory), then the Hugging Face cache/download at the same
revision. The revision must be a full 40-hex commit, never a branch name.
"""
from __future__ import annotations

import re
from pathlib import Path


def pinned_file(repo, revision, filename, *, local_root=None, local_files_only=False):
    if not re.fullmatch(r"[0-9a-f]{40}", str(revision)):
        raise ValueError("Pin a full 40-character commit revision")
    if local_root is not None:
        candidate = Path(local_root) / repo / revision / filename
        if candidate.is_file():
            return candidate
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision,
                                local_files_only=local_files_only))
