# blog-header

Turn a headline or article into a wide PNG on your Mac. The GPUI window and command line share one Rust executable. Qwen3 writes and encodes an illustration prompt, FLUX.2 Klein generates the artwork, and an autoencoder decodes it into RGB pixels. Inference runs locally. The program has no web service, API key, Python environment, or external inference command.

## Use the Mac app

Double-click **Blog Header.app** in `target/release`. To build or refresh the Finder app from the project folder, run

```sh
./scripts/build-mac-app.sh
open "target/release/Blog Header.app"
```

1. Enter a **Headline** and an optional **Body**, or [import a Markdown file](#import-a-markdown-file).
2. Keep the default **Width** and **Height** of 1024 × 512 pixels or enter a [custom size](#image-settings). Tab and Shift Tab move between fields. Size changes apply to the next generation.
3. Click **Generate header** or press **⌘ Return**. If prompted, choose a folder for the [model files](#set-up-the-model-directory). An empty folder works. The app remembers your selection. Use **Model folder** to change it.
4. Follow the progress bar through prompt writing, denoising and decoding. With **Live previews** enabled, the frame shows the model’s current prediction after each of the first three Euler steps. The fourth step produces the final image. Early previews can be blurry. Turn previews off before generating to skip three extra decoder passes and use less memory.
5. Click **Save PNG…** or press **⌘ S** to choose a destination. Save before generating another image or closing the window. The app keeps the image in memory until you save it.

You can also run `cargo run --release` or `./target/release/blog-header --gui`. Use `--gui` with `--models-dir`, `--seed`, `--width` or `--height` to override the defaults for that session. For example,

```sh
./target/release/blog-header --gui --width 512 --height 256 --seed 137
```

### Import a Markdown file

Click **Open or drop Markdown…** beside **Article** or press **⌘ O** to choose a file. You can also drag one `.md`, `.markdown` or `.mdx` file from Finder onto the button.

The app fills **Headline** from the top-level `title` in the YAML frontmatter and copies everything after the closing `---` into **Body**, including blank lines and Markdown formatting. Both fields stay editable. If the file cannot be read or the frontmatter lacks a valid title, your existing text stays in place.

Try [this example post](examples/first-flight.md).

## Set up the model directory

When you start generation, the Mac app and CLI download any missing files from Hugging Face into your chosen folder. Allow about 5.44 GB for all three files or 2.50 GB for `--prompt-only`. Downloads use the system curl and show progress for each file. Your article and prompt stay on your Mac.

The app checks the size and SHA-256 checksum of each download before saving it under its final name. If a download fails, generate again to retry that file. Existing files are reused as-is, so you can work offline once the required files are in place. To replace a damaged file, move it out of the folder and generate again.

| File | Use |
| --- | --- |
| [`Qwen3-4B-Q4_K_M.gguf`](https://huggingface.co/unsloth/Qwen3-4B-GGUF/blob/main/Qwen3-4B-Q4_K_M.gguf) | Quantized writer, tokenizer and text encoder |
| [`flux-2-klein-4b-Q4_K_M.gguf`](https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF/blob/main/flux-2-klein-4b-Q4_K_M.gguf) | Distilled FLUX.2 Klein 4B transformer |
| [`flux2_ae.safetensors`](https://huggingface.co/nvidia/PiD/blob/main/checkpoints/flux2_ae.safetensors) | FLUX.2 autoencoder |

For the CLI, set `GGUF_HOME` to the folder where you want the files. The CLI creates the folder if needed.

```sh
export GGUF_HOME="$HOME/Models"
```

If your files are already in another folder, use that directory instead. For example, you can reuse an existing stable-diffusion.cpp installation without copying the models.

```sh
export GGUF_HOME="$HOME/Documents/cplusplus/stable-diffusion.cpp/models"
```

To keep the setting across Terminal sessions on macOS with zsh, add the appropriate `export` line to `~/.zshrc`. For scheduled jobs, set `GGUF_HOME` in the job's environment.

Use `--models-dir /path/to/models` to override `GGUF_HOME` for a single run. The CLI requires one of these settings. Only `Qwen3-4B-Q4_K_M.gguf` is needed for `--prompt-only`. The Mac window falls back to the last folder selected in the app when neither setting is available.

## Use the command line

From Terminal, use the release build already in the project.

```sh
cd ~/Documents/rust/blog-header
./target/release/blog-header \
  --headline "Flying through a solar eclipse" \
  --body-file examples/eclipse.md \
  --seed 137 \
  --output ./images/eclipse.png
open ./images/eclipse.png
```

Omit `--seed` for new artwork. Give each post its own output filename. The tool creates missing parent folders and refuses to overwrite an existing file unless you pass `--force`. It writes to a temporary file and moves the finished PNG into place. The image contains no embedded article or prompt metadata.

Use `--body` for a short passage. With neither body flag, pipe UTF-8 text to standard input. Markdown is passed through as text, including any front matter.

```sh
./target/release/blog-header \
  --headline "Tiny print shop" \
  --body "A printmaker unrolls a vivid blue paper river across my laptop keyboard." \
  -o ./images/river.png

cat examples/print-shop.md | ./target/release/blog-header \
  -t "A print shop in my Mac" -o ./images/print-shop.png
```

## Review the prompt first

This is optional. You can redirect the prompt to a text file, edit it, then reuse it with a new image seed.

```sh
./target/release/blog-header \
  --headline "A print shop in my Mac" \
  --body-file examples/print-shop.md \
  --seed 756 --prompt-only > idea.txt

./target/release/blog-header \
  --prompt "$(cat idea.txt)" --seed 756 \
  --output ./images/print-shop-reviewed.png
```

To change the writing instructions permanently, edit [src/art-director.txt](src/art-director.txt) and rebuild. The text is compiled into the executable.

## Progress and automation

- Progress, the seed, the generated description and errors go to **stderr**. Keep logs private if your article is sensitive.
- **stdout** contains just the destination path on success, or the description with `--prompt-only`. Errors produce a nonzero exit status.
- In Terminal a live bar advances on each of 25 transformer blocks in each of four Euler steps. The percentage refers to denoising. The decoder then reports four resolutions before saving. Redirected stderr uses ordinary lines.
- A fixed seed controls both prompt sampling and initial image noise. Reuse the same inputs, weights and build for repeatability. Different inference engines or versions can give different pixels for the same seed.
- For long articles the input budget is 4,096 tokens including the headline and instructions. If needed, the program reports that it is keeping approximately three quarters of the available article tokens from the start and one quarter from the end. Send an excerpt if the key idea is in the middle. The writer can generate up to 192 tokens. The FLUX prompt fits in 512 tokens including the chat wrapper.
- The instructions discourage visible text. Review generated images before publishing, since a model can still produce lettering or artifacts.

## Image settings

The model layouts are specific to these weights. The defaults are 1024 × 512 pixels, four Euler steps, the FLUX.2 schedule, CFG 1.0 (one conditional pass), and a fresh random seed. `--seed -1` also randomizes. In both the app and the CLI, width and height must be multiples of 16 from 128 through 2048 with a total limit of 1,048,576 pixels. The writing instructions assume a wide header.

Inference uses Rust, Candle and Apple Accelerate on the CPU. The Mac window uses Metal for display. Qwen weights are released before loading the diffusion model. With live previews on, the decoder stays in memory alongside FLUX. With previews off and on the CLI, the program releases FLUX before loading the decoder. Use the release build for inference.

## Build and verify

Install the macOS developer tools and Rust via rustup. The project selects Rust 1.100.1 for GPUI 0.3. Cargo may download dependencies and create a local lockfile during the first build.

```sh
cargo build --release
cargo test --release --locked
cargo clippy --release --all-targets --locked -- -D warnings
./target/release/blog-header --help
```

The regular tests use small synthetic tensors and temporary files. With `GGUF_HOME` set, you can also check that the live previews arrive in order and that enabling them leaves the final pixels unchanged.

```sh
cargo test --release --locked live_previews_preserve_final_pixels -- --ignored
```

## Create a notarized ZIP on your Mac

After running `./scripts/build-mac-app.sh`, use your Developer ID Application certificate name from `security find-identity -v -p codesigning` to sign the app and submit it to Apple.

```sh
export MACOS_SIGNING_IDENTITY="Developer ID Application: Example Inc (TEAMID)"
./scripts/sign-bundled-app.sh --notarize "target/release/Blog Header.app"
```

Signing uses your certificate. Apple's notary service also needs a Keychain profile. Set `MACOS_NOTARIZATION_PROFILE` to reuse an existing profile or use the default `blog-header`.

If the profile is missing, the script offers to create it in Terminal. Enter your Apple Account email, then enter an [app-specific password](https://support.apple.com/en-us/102654) at Apple's secure prompt. The script gets the team ID from the signed app. Once `notarytool` validates and saves the profile, the script retries the same ZIP automatically.

For a noninteractive run, first [save the profile](https://developer.apple.com/documentation/technotes/tn3147-migrating-to-the-latest-notarization-tool) in Terminal using your email and developer team ID.

```sh
xcrun notarytool store-credentials "blog-header" \
  --apple-id "you@example.com" --team-id "TEAMID"
```

The script waits for acceptance, staples the ticket to the app, then checks the ticket and distribution policy on a copy extracted from the new ZIP. Share `target/release/Blog Header-notarized.zip` after the script succeeds.

Omit `--notarize` to sign and verify locally without submitting the app. For ad hoc local testing, set `MACOS_SIGNING_IDENTITY=-`.

## Publish a macOS release

The [Release macOS workflow](.github/workflows/release.yml) builds an Apple silicon DMG. To set it up, add these [Actions secrets](https://github.com/davidfekke/blog-header/settings/secrets/actions) from the original signing files and credentials. The names match the `playmidi` workflow. GitHub keeps repository secrets separate.

| Secret | Value |
| --- | --- |
| `MACOS_CERTIFICATE` | Base64-encoded Developer ID Application `.p12` including the private key |
| `MACOS_CERTIFICATE_PASSWORD` | Password used when exporting the `.p12` |
| `MACOS_SIGNING_IDENTITY` | Full certificate name, such as `Developer ID Application: Example Inc (TEAMID)` |
| `MACOS_NOTARIZATION_KEY` | Base64-encoded App Store Connect team API private key (`.p8`) |
| `MACOS_NOTARIZATION_KEY_ID` | API key ID for that `.p8` |
| `MACOS_NOTARIZATION_TEAM_ID` | App Store Connect **issuer ID** (UUID) used by `notarytool --issuer`. The ten-character developer team ID will fail here. |

1. Set `[package].version` in `Cargo.toml` and push the commit you want to release. For example, `0.1.0` produces the tag `v0.1.0`.
2. Open **Actions → Release macOS → Run workflow**, select the release branch and run it. Each new run uses the workflow run number plus one for `CFBundleVersion`. Local builds default to 1. Retrying the same run keeps its build number.
3. Find the DMG under **Releases**. The workflow tests the build, signs the app and DMG, submits the DMG to Apple, staples the notarization ticket and verifies it before pushing the tag and publishing the release.

The workflow reuses an existing tag on the same commit and leaves an existing release untouched. If the tag points to another commit, increment the version in `Cargo.toml` before releasing again.

## Implementation notes

- [src/gui.rs](src/gui.rs) runs inference in the background and sends updates to the GPUI window. [src/gui/fields.rs](src/gui/fields.rs) embeds AppKit text editors. [src/generation.rs](src/generation.rs) coordinates the shared model pipeline.
- [src/qwen.rs](src/qwen.rs) handles causal attention, cached decoding and sampling. A separate pass concatenates hidden states from layers 9, 18 and 27 for Klein.
- [src/flux.rs](src/flux.rs) implements four-axis rotary positions, the double and single stream blocks, and the Euler update. [src/vae.rs](src/vae.rs) unpacks the latent patches and decodes the RGB image.
- [src/weights.rs](src/weights.rs) loads GGUF data with Candle. It keeps the large matrices quantized between projections.
- The model architecture and schedule follow Black Forest Labs’ [FLUX.2 reference implementation](https://github.com/black-forest-labs/flux2/tree/main/src/flux2). See also the [Klein 4B model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), [Qwen3 4B GGUF](https://huggingface.co/unsloth/Qwen3-4B-GGUF) and [Candle](https://github.com/huggingface/candle). Model weights are separate from this project.
