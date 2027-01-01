#!/usr/bin/env bash
# Resolve a user-selected build before exposing any App Store credentials.
set -euo pipefail

fail() { echo "::error::$*" >&2; exit 1; }
listing="$PWD/fastlane/listing/en-US"
license="$PWD/../LICENSE"
cd "$(mktemp -d "$RUNNER_TEMP/app-store.XXXXXXXX")"
case "$SOURCE" in
    'Prepare listing')
        [[ $SUBMIT_FOR_REVIEW == false ]] || fail "Do not select review when preparing a draft."
        [[ $IDENTIFIER =~ ^([0-9]+\.[0-9]+(\.[0-9]+)?)/([1-9][0-9]*)$ ]] || fail "Expected version/screenshots-run-ID."
        version=${BASH_REMATCH[1]}
        run=${BASH_REMATCH[3]}
        valid=$(gh api "repos/$GH_REPO/actions/runs/$run" --jq '
            .path == ".github/workflows/store-screenshots.yml" and .event == "workflow_dispatch"
            and .head_branch == "master" and .conclusion == "success"')
        [[ $valid == true ]] || fail "Expected a successful iPhone screenshots run on master."
        gh run download "$run" --name iphone-en-US
        for file in review.png edit.png; do
            [[ -f $file && ! -L $file ]] || fail "Missing $file"
            sips -g pixelWidth -g pixelHeight "$file"
        done
        cp "$listing"/{description,keywords}.txt .
        cp "$license" LICENSE
        # Verify public access without a GitHub token. The signing repository
        # can be private even when the support and privacy pages are public.
        web=https://github.com/lklehnert/oneshotscan/blob/master
        if curl -fsSL --max-time 30 "$web/SUPPORT.md" -o /dev/null &&
           curl -fsSL --max-time 30 "$web/PRIVACY.md" -o /dev/null; then
            echo "STORE_PUBLIC_DOCS=$web" >> "$GITHUB_ENV"
        else
            echo "::warning::Support and privacy pages are not public. Leaving URLs unchanged."
        fi
        printf 'STORE_LISTING=%s\nSTORE_VERSION=%s\n' "$PWD" "$version" >> "$GITHUB_ENV"
        exit 0
        ;;
    'GitHub Release')
        [[ $IDENTIFIER =~ ^[0-9a-f]{10}-[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] || fail "Expected a release tag."
        file="oneshotscan-ios-$IDENTIFIER.ipa"
        gh release download "$IDENTIFIER" --pattern "$file" --pattern "$file.sha256"
        ;;
    'Release run')
        [[ $IDENTIFIER =~ ^[1-9][0-9]*$ ]] || fail "Expected the run ID from the Actions URL."
        sha=$(gh api "repos/$GH_REPO/actions/runs/$IDENTIFIER" --jq '
            select(.path == ".github/workflows/check.yml" and .event == "push"
                and .head_branch == "master") | .head_sha')
        [[ $sha =~ ^[0-9a-f]{40}$ ]] || fail "Expected a Check run from a push to master."
        gh run download "$IDENTIFIER" --name "release-ios-$sha"
        files=(oneshotscan-ios-"${sha:0:10}"-*.ipa)
        [[ ${#files[@]} == 1 && -f ${files[0]} ]] || fail "Expected one signed iOS release build."
        file=${files[0]}
        ;;
    'Signed mobile apps')
        [[ $IDENTIFIER =~ ^[1-9][0-9]*$ ]] || fail "Expected the run ID from the Actions URL."
        number=$(gh api "repos/$GH_REPO/actions/runs/$IDENTIFIER" --jq '
            select(.path == ".github/workflows/mobile.yml" and .event == "workflow_dispatch"
                and (.head_branch == "master" or .head_branch == "deploy")) | .run_number')
        [[ $number =~ ^[1-9][0-9]*$ ]] || fail "Expected a standalone Signed mobile apps run."
        gh run download "$IDENTIFIER" --name "oneshotscan-ios-$number"
        ;;
    'App Store Connect'|'Internal TestFlight')
        if [[ $SOURCE == 'Internal TestFlight' ]]; then
            [[ $SUBMIT_FOR_REVIEW == false ]] || fail "Internal testing cannot submit for review."
            echo 'STORE_INTERNAL_TEST=true' >> "$GITHUB_ENV"
        else
            [[ $SUBMIT_FOR_REVIEW == true ]] || fail "Select Submit for review for an existing Apple build."
        fi
        [[ $IDENTIFIER == */* ]] || fail "Expected version/build, e.g. 0.1.0/123."
        version=${IDENTIFIER%/*}
        build=${IDENTIFIER##*/}
        ;;
    *) fail "Unknown build source." ;;
esac

if [[ $SOURCE == 'GitHub Release' || $SOURCE == 'Release run' ]]; then
    # Verify only the selected IPA. Never follow filenames in the checksum file.
    [[ $(shasum -a 256 "$file") == "$(cat "$file.sha256")" ]] || fail "IPA checksum mismatch."
    mv "$file" oneshotscan.ipa
fi

if [[ $SOURCE != 'App Store Connect' && $SOURCE != 'Internal TestFlight' ]]; then
    unzip -q oneshotscan.ipa -d archive
    apps=(archive/Payload/*.app)
    [[ ${#apps[@]} == 1 && -d ${apps[0]} ]] || fail "Expected one app in the IPA."
    codesign --verify --deep --strict "${apps[0]}"
    info="${apps[0]}/Info.plist"
    [[ $(plutil -extract CFBundleIdentifier raw "$info") == de.oneshotscan.app ]] || fail "Unexpected bundle ID."
    version=$(plutil -extract CFBundleShortVersionString raw "$info")
    build=$(plutil -extract CFBundleVersion raw "$info")
    echo "STORE_IPA=$PWD/oneshotscan.ipa" >> "$GITHUB_ENV"
fi
[[ $version =~ ^[0-9]+(\.[0-9]+){1,2}$ && $build =~ ^[0-9]+$ ]] || fail "Invalid app version or build number."
echo "Selected de.oneshotscan.app $version ($build)"
printf 'STORE_VERSION=%s\nSTORE_BUILD=%s\n' "$version" "$build" >> "$GITHUB_ENV"
