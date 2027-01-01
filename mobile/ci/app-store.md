# Submit a signed iOS build

The [App Store workflow](../../.github/workflows/app-store.yml) runs manually on
`master`. It reuses a signed build. Normal pushes and releases never submit to Apple.

## Set up App Store Connect

1. Open [Apps](https://appstoreconnect.apple.com/apps) and find or create the iOS
   record for `de.oneshotscan.app`. Prepare the version matching the signed IPA.
2. In [Users and Access → Integrations](https://appstoreconnect.apple.com/access/integrations/api),
   create a team API key with the App Manager role. Store the downloaded key securely.
3. Add the following GitHub Actions secrets to the `app-store` environment or
   the repository. Restrict deployment to `master` in the environment settings.
   The distribution certificate and provisioning profile are used for signing only.

| Secret | Value |
| --- | --- |
| `ASC_KEY_ID` | Key ID of the App Store Connect API key |
| `ASC_ISSUER_ID` | Issuer ID shown on the team keys page |
| `ASC_PRIVATE_KEY` | Full multiline contents of the downloaded `.p8`, including both PEM delimiters |

## Run the workflow

Choose **Actions → App Store → Run workflow** on `master`. Pick the source and
enter the matching identifier. Choose **Store status** to check the editable
iOS version, recent build processing and TestFlight states, and common missing
listing fields. This read-only option ignores the review checkbox and requires
no identifier. It does not replace Apple's submission checks.

| Source | Identifier |
| --- | --- |
| Store status | Leave blank. No IPA upload or change to App Store Connect. |
| Prepare listing | Version and **iPhone screenshots** run ID, for example `1.0/123456`. Use a successful run on `master` after inspecting its PNGs. Leave **Submit for review** off. |
| GitHub Release | Release tag in the form `0123456789-2026-12-30`. Both the IPA and its SHA-256 file must be present. |
| Release run | Numeric run ID of a `master` push to [Check](../../.github/workflows/check.yml). Uses the signed iOS artifact directly, even if another platform blocked the release. Artifacts expire after one day and may be removed after publication. |
| Signed mobile apps | Numeric run ID from the URL of a manual [mobile build](../../.github/workflows/mobile.yml) on `master` or `deploy`. Use the run while its artifact is available. |
| App Store Connect | Exact version and processed build number, for example `0.1.0/123`. Select **Submit for review** to reuse this build without another upload. |
| Internal TestFlight | Exact version and build, for example `1.0/123`. Leave **Submit for review** off. Use a valid build with export compliance resolved. |

For **Internal TestFlight**, set `TESTFLIGHT_INTERNAL_EMAIL` in the `app-store`
environment to the invited team member's Apple Account email. The workflow
uses a separate internal group for the selected build and checks membership.
Apple emails the invitation. No public TestFlight link is created.

Leave **Submit for review** off for an upload only. After Apple processes the
build, resolve any export compliance questions and complete the store listing,
screenshots, privacy details, age rating and review information in App Store
Connect. See Apple's [submission instructions](https://developer.apple.com/help/app-store-connect/manage-submissions-to-app-review/submit-an-app/).

Select **Submit for review** to send the chosen build to App Review. The workflow
requires a matching editable iOS version and sets its release to manual. It
keeps the existing screenshots and listing. Release the app in App Store Connect
after approval. If an upload succeeded but submission failed, check the review
status first and use **App Store Connect** to retry only the submission.

## Prepare iPhone screenshots

Run **Actions → iPhone screenshots** to capture the page review and editing views
in an iPhone simulator. The workflow loads three fictional pages in place of
camera input in a temporary project. It uses no signing or App Store secrets.
Inspect the two PNGs in the `iphone-en-US` artifact before adding them to the
listing. They show page handling only and do not test camera or OCR quality.

**Prepare listing** fills empty fields in an existing en-US draft. It uses
[the English text](../fastlane/listing/en-US), the copyright line in the root
license, and Productivity as the primary category. It sets the GitHub support
and privacy URLs only if both pages are publicly readable.
It adds the two PNGs only if the locale has no screenshots. It never submits
the version or changes release settings. If a partial upload leaves just one
image, inspect the set in App Store Connect and add the missing PNG there.
