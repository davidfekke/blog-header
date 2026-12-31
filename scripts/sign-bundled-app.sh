#!/bin/bash
# Sign a local build and optionally prepare a notarized ZIP for distribution.
set -euo pipefail

usage() {
  echo "Usage: $0 [--notarize] <path-to-bundled-app>"
  echo "Set MACOS_SIGNING_IDENTITY to a local signing identity."
  echo "--notarize uploads the signed app to Apple using MACOS_NOTARIZATION_PROFILE (default: blog-header)."
  echo "If that profile is missing, run in Terminal to set it up with an Apple app-specific password."
}

notarize=false
case "${1:-}" in
  --notarize) notarize=true; shift ;;
  -h|--help) usage; exit 0 ;;
esac

if [[ $# -ne 1 || -z "$1" ]]; then
  usage >&2
  exit 2
fi

app=${1%/}
if [[ ! -f "$app/Contents/Info.plist" ]]; then
  echo "Error: Expected a macOS app bundle at $app (missing Contents/Info.plist)" >&2
  exit 1
fi

if [[ -z "${MACOS_SIGNING_IDENTITY:-}" ]]; then
  echo "Set MACOS_SIGNING_IDENTITY to a signing identity from 'security find-identity -v -p codesigning'." >&2
  exit 1
fi

timestamp=--timestamp
if [[ "$MACOS_SIGNING_IDENTITY" == - ]]; then
  if [[ "$notarize" == true ]]; then
    echo "Error: Notarization requires a Developer ID Application identity. Ad hoc signing is local only." >&2
    exit 1
  fi
  echo "Using an ad hoc signature for local testing only."
  timestamp=--timestamp=none
fi

codesign --force --options runtime "$timestamp" --verbose \
  --sign "$MACOS_SIGNING_IDENTITY" -- "$app"
codesign --verify --deep --strict --verbose=2 -- "$app"
echo "Signed and verified $app"

if [[ "$notarize" == false ]]; then
  exit 0
fi

signature=$(codesign --display --verbose=2 -- "$app" 2>&1)
if ! grep -q '^Authority=Developer ID Application:' <<< "$signature"; then
  echo "Error: Sign with a Developer ID Application identity before submitting to Apple." >&2
  exit 1
fi

profile=${MACOS_NOTARIZATION_PROFILE:-blog-header}
output="${app%.app}-notarized.zip"
work=$(mktemp -d "$(dirname "$app")/.notarize.XXXXXX")
trap 'rm -rf "$work"' EXIT

setup_notary_profile() {
  local team apple_id
  team=$(awk -F= '/^TeamIdentifier=/ {print $2}' <<< "$signature")
  echo "No notarytool profile named '$profile' was found in Keychain." >&2
  echo "To use an existing profile, set MACOS_NOTARIZATION_PROFILE to its name and rerun." >&2
  if [[ ! -t 0 || ! "$team" =~ ^[A-Z0-9]{10}$ ]]; then
    printf 'To create a profile in Terminal, run\n  xcrun notarytool store-credentials %q\n' "$profile" >&2
    exit 1
  fi

  echo "To create '$profile', have an app-specific password ready from https://account.apple.com/." >&2
  read -r -p "Apple Account email for team $team (press Return to cancel): " apple_id
  if [[ -z "$apple_id" ]]; then
    exit 1
  fi
  # Let Apple's secure prompt handle the password and validate it before saving.
  xcrun notarytool store-credentials "$profile" --apple-id "$apple_id" --team-id "$team"
}

submit_zip() {
  xcrun notarytool submit "$work/submission.zip" --keychain-profile "$profile" \
    --wait --output-format json | tee "$work/result.json"
}

echo "Submitting $app to Apple for notarization using Keychain profile '$profile'..."
ditto -c -k --sequesterRsrc --keepParent "$app" "$work/submission.zip"
# Only a missing profile guarantees the upload never started. Retry that case once.
submit_status=0
submit_zip 2>"$work/submit.err" || submit_status=$?
if (( submit_status != 0 )) && grep -Fq 'No Keychain password item found for profile:' "$work/submit.err"; then
  setup_notary_profile
  submit_zip
else
  cat "$work/submit.err" >&2
  if (( submit_status != 0 )); then
    exit "$submit_status"
  fi
fi

if ! status=$(plutil -extract status raw -o - "$work/result.json"); then
  echo "Error: No notarization status in the response from Apple." >&2
  exit 1
fi
if [[ "$status" != Accepted ]]; then
  echo "Error: Notarization status was '$status'." >&2
  id=$(plutil -extract id raw -o - "$work/result.json")
  xcrun notarytool log "$id" --keychain-profile "$profile" >&2
  exit 1
fi

# Apple returns a ticket for the app. Repackage it after attaching the ticket.
xcrun stapler staple "$app"
ditto -c -k --sequesterRsrc --keepParent "$app" "$work/distribution.zip"

# Check the copy users will extract before replacing a previous release.
ditto -x -k "$work/distribution.zip" "$work/check"
extracted="$work/check/${app##*/}"
xcrun stapler validate "$extracted"
if command -v syspolicy_check >/dev/null; then
  syspolicy_check distribution "$extracted"
else
  spctl --assess --type execute --verbose=2 "$extracted"
fi
mv "$work/distribution.zip" "$output"
echo "Verified notarized ZIP: $output"
