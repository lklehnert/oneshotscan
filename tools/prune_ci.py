"""Preview or remove temporary release builds and older automatic releases."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import re
import subprocess

VERSION = re.compile(r"[0-9a-f]{10}-\d{4}-\d{2}-\d{2}")
PACKAGE = re.compile(r"release-(x86_64|aarch64)-(unknown-linux-gnu|apple-darwin|pc-windows-msvc)")


def list_items(repo, path, key=None):
    # Finish pagination before deleting anything or subsequent pages shift.
    pages = json.loads(subprocess.check_output([
        "gh", "api", f"repos/{repo}/{path}?per_page=100", "--paginate", "--slurp",
    ]))
    items = {}
    for page in pages:
        if key:
            page = page[key]
        for item in page:
            items[item["id"]] = item
    return items.values()


def automatic_release(release):
    tag = release["tag_name"]
    return (
        not release["draft"] and not release["prerelease"] and release["published_at"]
        and (release.get("author") or {}).get("login") == "github-actions[bot]"
        and release["name"] == f"oneshotscan {tag}"
        and VERSION.fullmatch(tag) is not None
    )


def release_artifact(artifact):
    run = artifact.get("workflow_run")
    if artifact["expired"] or not run or not run.get("head_sha"):
        return False
    sha = run["head_sha"]
    name = artifact["name"]
    if name.startswith("oneshotscan-"):
        # Older Linux-only builds used the version instead of the Rust target.
        tag = name.removeprefix("oneshotscan-")
        return tag.startswith(sha[:10]) and VERSION.fullmatch(tag) is not None
    prefix, _, suffix = name.rpartition("-")
    return suffix == sha and (
        prefix in {"trained-models", "release-android", "release-ios"}
        or PACKAGE.fullmatch(prefix) is not None
    )


def stale_artifacts(repo, published):
    by_run = {}
    for artifact in list_items(repo, "actions/artifacts", "artifacts"):
        if release_artifact(artifact):
            by_run.setdefault(artifact["workflow_run"]["id"], []).append(artifact)

    cutoff = datetime.now(timezone.utc) - timedelta(days=1)
    for run_id, artifacts in by_run.items():
        run = json.loads(subprocess.check_output(["gh", "api", f"repos/{repo}/actions/runs/{run_id}"]))
        if run["status"] != "completed":
            continue
        released = run["conclusion"] == "success" and run["head_sha"] in published
        if released or datetime.fromisoformat(run["updated_at"]) < cutoff:
            yield from artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="GitHub OWNER/REPO")
    parser.add_argument("--releases", action="store_true", help="Also keep only the three newest CI releases")
    parser.add_argument("--apply", action="store_true", help="Delete the selected items (default: preview)")
    args = parser.parse_args()
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repo):
        parser.error("Expected OWNER/REPO")

    releases = [item for item in list_items(args.repo, "releases") if automatic_release(item)]
    releases.sort(key=lambda item: (item["published_at"], item["id"]), reverse=True)
    artifacts = list(stale_artifacts(args.repo, {item["target_commitish"] for item in releases}))
    size = sum(item["size_in_bytes"] for item in artifacts)
    print(f"{args.repo}: {len(artifacts)} Actions artifacts ({size / 2**30:.2f} GiB)")
    candidates = [("actions/artifacts", item) for item in artifacts]
    if args.releases:
        candidates.extend(("releases", item) for item in releases[3:] if not item.get("immutable"))

    for path, item in candidates:
        endpoint = f"repos/{args.repo}/{path}/{item['id']}"
        print("Delete" if args.apply else "Would delete", endpoint, item["name"], flush=True)
        if args.apply:
            subprocess.run(["gh", "api", "--method", "DELETE", endpoint], check=True)


if __name__ == "__main__":
    main()
