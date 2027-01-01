"""Exercise retention against simulated GitHub API pages without credentials."""

import io
import json
import unittest
from unittest.mock import call, patch

import prune_ci


def release(number, **changes):
    sha = str(number) * 40
    tag = f"{sha[:10]}-2026-01-01"
    return {
        "id": number, "name": f"oneshotscan {tag}", "tag_name": tag, "target_commitish": sha,
        "author": {"login": "github-actions[bot]"}, "draft": False, "prerelease": False,
        "published_at": f"2026-01-0{number}T12:00:00Z", **changes,
    }


def artifact(number, name, run_id=1):
    return {
        "id": number, "name": name, "expired": False, "size_in_bytes": 1024,
        "workflow_run": {"id": run_id, "head_sha": "1" * 40},
    }


class RetentionTest(unittest.TestCase):
    def cleanup(self, responses, *options):
        output = io.StringIO()
        with (
            patch("sys.argv", ["prune_ci.py", "owner/repo", *options]),
            patch("sys.stdout", output),
            patch("subprocess.check_output", side_effect=map(json.dumps, responses)),
            patch("subprocess.run") as write,
        ):
            prune_ci.main()
        return output.getvalue(), write.call_args_list

    def test_release_order_across_pages_and_protected_entries(self):
        pages = [
            [release(3), release(7, draft=True), release(1), release(6, prerelease=True)],
            [release(3), release(2), release(5, author={"login": "maintainer"}), release(4)],
        ]
        responses = [pages, [{"artifacts": []}]]
        preview, writes = self.cleanup(responses, "--releases")
        self.assertIn("Would delete repos/owner/repo/releases/1 ", preview)
        self.assertEqual(writes, [])
        self.assertEqual(self.cleanup(responses, "--apply")[1], [])
        _, writes = self.cleanup(responses, "--apply", "--releases")
        self.assertEqual(writes, [call(["gh", "api", "--method", "DELETE", "repos/owner/repo/releases/1"], check=True)])

    def test_protect_active_jobs_retries_and_unrelated_uploads(self):
        package = "release-x86_64-unknown-linux-gnu-" + "1" * 40
        artifacts = [
            {"artifacts": [artifact(1, package), artifact(2, "trained-models-" + "1" * 40)]},
            {"artifacts": [
                artifact(3, package, 2), artifact(4, package, 3), artifact(5, "oneshotscan-ios-10"),
                artifact(6, "oneshotscan-1111111111-2026-01-01", 4), artifact(7, package + "-debug"),
                artifact(8, "oneshotscan-android-10"), artifact(9, package.replace("1", "2")),
                artifact(10, "release-android-" + "1" * 40), artifact(11, "release-ios-" + "1" * 40),
                artifact(12, "release-ios-" + "2" * 40), artifact(13, "release-ios-" + "1" * 40, 2),
            ]},
        ]
        recent = {"status": "completed", "conclusion": "failure", "updated_at": "2099-01-01T00:00:00Z"}
        _, writes = self.cleanup([
            [[release(1)]], artifacts,
            {**recent, "head_sha": "1" * 40, "conclusion": "success"},
            {"status": "in_progress"}, recent, {**recent, "updated_at": "2000-01-01T00:00:00Z"},
        ], "--apply")
        self.assertEqual(writes, [
            call(["gh", "api", "--method", "DELETE", f"repos/owner/repo/actions/artifacts/{number}"], check=True)
            for number in (1, 2, 10, 11, 6)
        ])


if __name__ == "__main__":
    unittest.main()
