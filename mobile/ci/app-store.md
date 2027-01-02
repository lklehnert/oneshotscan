# TestFlight and App Review

Open **Actions → App Store → Run workflow** on `master`. Start with
**Store status** and leave the identifier blank. This checks the editable
iOS version, recent builds, TestFlight status and missing fields without
changing anything. Only a manual [App Store run](../../.github/workflows/app-store.yml)
can submit a build from this repository.

[Setup](#set-up-app-store-connect) · [Upload](#upload-a-signed-build) ·
[Internal testing](#invite-an-internal-tester) · [Listing](#prepare-the-listing) ·
[Review](#submit-for-review)

## Set up App Store Connect

1. In [Apps](https://appstoreconnect.apple.com/apps), select or create
   `de.oneshotscan.app`. Match the draft version to the [signed IPA](../README.md#signed-builds).
2. In [Users and Access → Integrations](https://appstoreconnect.apple.com/access/integrations/api),
   create a team API key with the App Manager role. Store the key securely.
3. Restrict the GitHub `app-store` environment to `master`. Add the following
   Actions secrets there or at repository level.

| Secret | Value |
| --- | --- |
| `ASC_KEY_ID` | API key ID |
| `ASC_ISSUER_ID` | Issuer ID on the team keys page |
| `ASC_PRIVATE_KEY` | Complete multiline `.p8` file, including the PEM header and footer |

## Upload a signed build

If Apple already has the build, skip to [internal testing](#invite-an-internal-tester)
or [review](#submit-for-review). Otherwise choose a source and leave
**Submit for review** off for an upload only.

| Source | Identifier |
| --- | --- |
| GitHub Release | Tag such as `0123456789-2026-12-30`. The release must include the IPA and its SHA-256 file. |
| Release run | Numeric [Check](../../.github/workflows/check.yml) run ID from a push to `master`. Use the iOS artifact if another platform blocked publication. It expires after one day and may disappear after publication. |
| Signed mobile apps | Numeric run ID from a manual [mobile build](../../.github/workflows/mobile.yml) on `master` or `deploy` while its artifact is available. |

Find the run ID at the end of the Actions run URL. Wait for Apple to
process the upload, then resolve any export compliance questions in
App Store Connect.

## Invite an internal tester

Set `TESTFLIGHT_INTERNAL_EMAIL` in the `app-store` environment to the team
member's Apple Account email. Choose **Internal TestFlight**, enter the
processed version and build number (for example `1.0/1`) and leave
**Submit for review** off.

The workflow checks the build and membership of a dedicated internal
group. Apple emails the invitation. There is no public link.

## Prepare the listing

1. Run [iPhone screenshots](../../.github/workflows/store-screenshots.yml)
   on `master`. Inspect `review.png` and `edit.png` in `iphone-en-US`.
   The simulator uses three fictional pages. This tests neither the camera
   nor text recognition and requires no signing or store secrets.
2. Choose **Prepare listing** with the version and successful screenshot
   run ID, such as `1.0/123456`. Leave **Submit for review** off.
3. Check the existing en-US draft in App Store Connect. The workflow fills
   empty fields from the [listing text](../fastlane/listing/en-US) and
   [copyright notice](../../LICENSE). It selects Productivity if the category
   is empty and adds support and privacy URLs if both pages are public.

The workflow uploads the two images only if the locale has no screenshots.
If one upload fails, add the missing image in App Store Connect. This step
leaves release settings unchanged.

## Submit for review

Complete the listing, screenshots, privacy details, content rights, age
rating, pricing, availability and review contact in App Store Connect.
Check [Apple's submission instructions](https://developer.apple.com/help/app-store-connect/manage-submissions-to-app-review/submit-an-app/)
for the remaining requirements.

Select **App Store Connect**, enter the processed version and build
(`1.0/1` for version 1.0, build 1) and enable **Submit for review**.
You can also enable the checkbox during a new upload if the draft is ready.

The workflow keeps the listing and screenshots, sets manual release and
checks that Apple accepted the selected build for review. If the run fails
after upload, check **Store status** before retrying with **App Store
Connect**. Release the app manually in App Store Connect after approval.
