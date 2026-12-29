# blog-header

Turn an article into a wide PNG on your Mac. One Rust executable loads Qwen3 to write an illustration prompt, uses Qwen3 again to encode it, runs FLUX.2 Klein, and decodes the result into RGB pixels. Inference runs locally. The program has no web service, API key, Python environment, or external inference command.

## Set up the model directory

Store all three files together in any folder. Set `GGUF_HOME` to the folder that directly contains them, including the `.safetensors` file. The app reads the files locally and does not download them.

| File | Use |
| --- | --- |
| `Qwen3-4B-Q4_K_M.gguf` | Quantized writer, tokenizer and text encoder |
| `flux-2-klein-4b-Q4_K_M.gguf` | Distilled FLUX.2 Klein 4B transformer |
| `flux2_ae.safetensors` | FLUX.2 autoencoder |

For example, if you store the files in `~/Models`, run this in your terminal before starting the app.

```sh
export GGUF_HOME="$HOME/Models"
```

If your files are already in another folder, use that directory instead. For example, you can reuse an existing stable-diffusion.cpp installation without copying the models.

```sh
export GGUF_HOME="$HOME/Documents/cplusplus/stable-diffusion.cpp/models"
```

To keep the setting across Terminal sessions on macOS with zsh, add the appropriate `export` line to `~/.zshrc`. For scheduled jobs, set `GGUF_HOME` in the job's environment.

Use `--models-dir /path/to/models` to override `GGUF_HOME` for a single run. The app requires one of these settings. Only `Qwen3-4B-Q4_K_M.gguf` is needed for `--prompt-only`.

## Try it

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

The model layouts are specific to these weights. The defaults are 1024 × 512 pixels, four Euler steps, the FLUX.2 schedule, CFG 1.0 (one conditional pass), and a fresh random seed. `--seed -1` also randomizes. `--width` and `--height` accept multiples of 16 from 128 through 2048 with a total limit of 1,048,576 pixels. The writing instructions assume a wide header.

The macOS build uses Rust, Candle and Apple Accelerate on the CPU. Qwen weights are released before loading the diffusion model, and diffusion weights are released before loading the decoder. It does not require Metal. Use the release build for inference.

## Build and verify

Rust with edition 2024 support and the macOS developer tools are required to rebuild. Cargo may download dependencies during the first build.

```sh
cargo build --release --locked
cargo test --release --locked
cargo clippy --release --all-targets --locked -- -D warnings
./target/release/blog-header --help
```

The regular tests use small synthetic tensors and temporary files. For a full test with the local weights, run the first example above.

## Implementation notes

- [src/qwen.rs](src/qwen.rs) handles causal attention, cached decoding and sampling. A separate pass concatenates hidden states from layers 9, 18 and 27 for Klein.
- [src/flux.rs](src/flux.rs) implements four-axis rotary positions, the double and single stream blocks, and the Euler update. [src/vae.rs](src/vae.rs) unpacks the latent patches and decodes the RGB image.
- [src/weights.rs](src/weights.rs) loads GGUF data with Candle. It keeps the large matrices quantized between projections.
- The model architecture and schedule follow Black Forest Labs’ [FLUX.2 reference implementation](https://github.com/black-forest-labs/flux2/tree/main/src/flux2). See also the [Klein 4B model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), [Qwen3 4B GGUF](https://huggingface.co/unsloth/Qwen3-4B-GGUF) and [Candle](https://github.com/huggingface/candle). Model weights are separate from this project.
