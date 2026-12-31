#!/bin/bash
# Run after build-mac-app.sh on the macOS release runner.
set -euo pipefail
cd "$(dirname "$0")/.."
dmg=${1:?Pass the output DMG path}
work=$(mktemp -d "$RUNNER_TEMP/blog-header.XXXXXX")
keychain="$work/signing.keychain-db"
cleanup() {
    security delete-keychain "$keychain" 2>/dev/null || true
    rm -rf "$work"
}
trap cleanup EXIT

password=$(openssl rand -hex 32)
printf '%s' "$MACOS_CERTIFICATE" | base64 -D > "$work/signing.p12"
security create-keychain -p "$password" "$keychain"
security unlock-keychain -p "$password" "$keychain"
security list-keychains -d user -s "$keychain"
security default-keychain -d user -s "$keychain"
security import "$work/signing.p12" -k "$keychain" -P "$MACOS_CERTIFICATE_PASSWORD" -T /usr/bin/codesign
security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$password" "$keychain" >/dev/null
identities=$(security find-identity -p codesigning -v "$keychain" \
    | awk '$1 ~ /^[0-9]+\)$/ && $2 ~ /^[0-9A-Fa-f]{40}$/ { print $2 }')
if [[ -z "$identities" || "$identities" == *$'\n'* ]]; then
    echo "Error: Expected exactly one codesigning identity in MACOS_CERTIFICATE." >&2
    exit 1
fi

stage="$work/volume"
app="$stage/Blog Header.app"
mkdir "$stage"
ditto "target/release/Blog Header.app" "$app"
ln -s /Applications "$stage/Applications"
sign=(--sign "$identities" --timestamp)
codesign "${sign[@]}" --force --options runtime "$app"
codesign --verify --deep --strict --verbose=2 "$app"

hdiutil create -volname "Blog Header" -srcfolder "$stage" -format UDZO "$dmg"
codesign "${sign[@]}" --identifier com.davidfekke.blog-header.dmg "$dmg"
codesign --verify --strict --verbose=2 "$dmg"

# Apple notarizes the app inside the signed DMG in the same submission.
notarization_key=$(printf '%b' "$MACOS_NOTARIZATION_KEY")
if [[ "$notarization_key" == *"-----BEGIN "* && "$notarization_key" == *"PRIVATE KEY-----"* ]]; then
    printf '%s\n' "$notarization_key" > "$work/AuthKey.p8"
else
    printf '%s' "$MACOS_NOTARIZATION_KEY" | base64 -D > "$work/AuthKey.p8"
fi
xcrun notarytool submit "$dmg" --wait --output-format json \
    --key "$work/AuthKey.p8" --key-id "$MACOS_NOTARIZATION_KEY_ID" \
    --issuer "$MACOS_NOTARIZATION_TEAM_ID" | tee "$work/result.json"
jq -e '.status == "Accepted"' "$work/result.json" >/dev/null
xcrun stapler staple "$dmg"
xcrun stapler validate "$dmg"
spctl --assess --type open --context context:primary-signature --verbose=2 "$dmg"
