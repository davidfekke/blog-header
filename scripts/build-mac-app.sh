#!/bin/sh
# Package the same executable used by the CLI for launch from Finder.
set -eu
cd "$(dirname "$0")/.."
build_number=${BUILD_NUMBER:-1}
case "$build_number" in
    0*|*[!0-9]*) echo "BUILD_NUMBER must be a positive integer" >&2; exit 1 ;;
esac
version=$(cargo metadata --no-deps --format-version 1 | plutil -extract packages.0.version raw -o - -)
# Apple's short version is numeric, even for a Cargo prerelease.
short_version=${version%%[-+]*}

cargo build --release
release="${CARGO_TARGET_DIR:-target}/release"
app="$release/Blog Header.app"
iconset="$release/AppIcon.iconset"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources" "$iconset"
for size in 16 32 128 256 512; do
    base="$iconset/icon_${size}x${size}"
    sips -Z "$size" assets/AppIcon.png --out "$base.png" >/dev/null
    sips -Z "$((size * 2))" assets/AppIcon.png --out "$base@2x.png" >/dev/null
done
iconutil -c icns "$iconset" -o "$app/Contents/Resources/AppIcon.icns"
install -m 755 "$release/blog-header" "$app/Contents/MacOS/blog-header"
cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key><string>blog-header</string>
    <key>CFBundleIconFile</key><string>AppIcon.icns</string>
    <key>CFBundleIdentifier</key><string>com.davidfekke.blog-header</string>
    <key>CFBundleName</key><string>Blog Header</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>$short_version</string>
    <key>CFBundleVersion</key><string>$build_number</string>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST
plutil -lint "$app/Contents/Info.plist"
printf 'Built %s\n' "$app"
