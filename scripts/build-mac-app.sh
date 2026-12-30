#!/bin/sh
# Package the same executable used by the CLI for launch from Finder.
set -eu
cd "$(dirname "$0")/.."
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
cat > "$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key><string>blog-header</string>
    <key>CFBundleIconFile</key><string>AppIcon.icns</string>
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
