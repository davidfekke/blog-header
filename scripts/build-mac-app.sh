#!/bin/sh
# Package the same executable used by the CLI for launch from Finder.
set -eu
cd "$(dirname "$0")/.."
cargo build --release
release="${CARGO_TARGET_DIR:-target}/release"
app="$release/Blog Header.app"
mkdir -p "$app/Contents/MacOS"
install -m 755 "$release/blog-header" "$app/Contents/MacOS/blog-header"
cat > "$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key><string>blog-header</string>
    <key>CFBundleIdentifier</key><string>com.davidfekke.blog-header</string>
    <key>CFBundleName</key><string>Blog Header</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>0.1.0</string>
    <key>CFBundleVersion</key><string>1</string>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST
printf 'Built %s\n' "$app"
