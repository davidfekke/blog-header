//! The CLI and the Mac window share the same local inference pipeline.
use crate::{flux, qwen, vae};
use anyhow::{Context, Result, ensure};
use std::{
    fs,
    path::{Path, PathBuf},
};

const QWEN: &str = "Qwen3-4B-Q4_K_M.gguf";
const KLEIN: &str = "flux-2-klein-4b-Q4_K_M.gguf";
const VAE: &str = "flux2_ae.safetensors";

pub struct Job {
    pub dir: PathBuf,
    pub width: usize,
    pub height: usize,
    pub seed: u64,
}

pub enum Input {
    Article { headline: String, body: String },
    Prompt(String),
}

pub enum Event {
    Loading,
    Writing,
    UsingPrompt,
    Encoding(String),
    Rendering,
    Block(usize, usize),
    Previewing(usize),
    Preview(usize, Vec<u8>),
    Decoding,
    Decoder(usize, usize, usize),
}

pub enum Output {
    Prompt(String),
    Image(Vec<u8>),
}

pub fn check_models(dir: &Path, prompt_only: bool) -> Result<()> {
    for name in [QWEN, KLEIN, VAE] {
        if prompt_only && name != QWEN {
            continue;
        }
        let path = dir.join(name);
        ensure!(
            path.is_file(),
            "missing model {}. Check GGUF_HOME or --models-dir",
            path.display()
        );
        fs::File::open(&path).with_context(|| format!("opening {}", path.display()))?;
    }
    Ok(())
}

impl Job {
    pub fn run(
        &self,
        input: Input,
        prompt_only: bool,
        previews: bool,
        mut notify: impl FnMut(Event),
    ) -> Result<Output> {
        notify(Event::Loading);
        let model = qwen::Qwen::load(&self.dir.join(QWEN)).context("loading Qwen3")?;
        let prompt = match input {
            Input::Article { headline, body } => {
                notify(Event::Writing);
                model
                    .write_prompt(headline.trim(), body.trim(), self.seed)
                    .context("writing the description")?
            }
            Input::Prompt(text) => {
                notify(Event::UsingPrompt);
                ensure!(!text.trim().is_empty(), "empty prompt");
                text
            }
        };
        if prompt_only {
            return Ok(Output::Prompt(prompt));
        }
        notify(Event::Encoding(prompt.clone()));
        let context = model
            .condition(&prompt)
            .context("encoding image description")?;
        drop(model);

        notify(Event::Rendering);
        let load_decoder =
            || vae::Decoder::load(&self.dir.join(VAE)).context("loading the FLUX.2 decoder");
        // Only live previews need the decoder resident alongside the transformer.
        let decoder = previews.then(load_decoder).transpose()?;
        let latent = flux::generate(
            &self.dir.join(KLEIN),
            &context,
            self.width,
            self.height,
            self.seed,
            previews,
            |update| match update {
                flux::Update::Block(step, block) => notify(Event::Block(step, block)),
                flux::Update::Prediction(step, latent) => {
                    if let Some(decoder) = &decoder {
                        notify(Event::Previewing(step));
                        // A bad intermediate prediction must not discard the final render.
                        if let Ok(rgb) = decoder.decode(&latent, |_, _, _| {}) {
                            notify(Event::Preview(step, rgb));
                        }
                    }
                }
            },
        )
        .context("running FLUX.2 Klein")?;

        notify(Event::Decoding);
        let decoder = match decoder {
            Some(decoder) => decoder,
            None => load_decoder()?,
        };
        let rgb = decoder
            .decode(&latent, |level, w, h| notify(Event::Decoder(level, w, h)))
            .context("decoding FLUX.2 latents")?;
        Ok(Output::Image(rgb))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires all three local model files in GGUF_HOME"]
    fn live_previews_preserve_final_pixels() -> Result<()> {
        let job = Job {
            dir: std::env::var_os("GGUF_HOME")
                .context("set GGUF_HOME")?
                .into(),
            width: 256,
            height: 128,
            seed: 137,
        };
        check_models(&job.dir, false)?;
        let render = |previews| -> Result<Vec<u8>> {
            let mut steps = Vec::new();
            let mut blocks = 0;
            let input = Input::Prompt("A white sailboat on a deep blue sea, watercolor.".into());
            let result = job.run(input, false, previews, |event| match event {
                Event::Block(_, block) if block > 0 => blocks += 1,
                Event::Preview(step, rgb) => {
                    assert_eq!(rgb.len(), job.width * job.height * 3);
                    steps.push(step);
                }
                _ => (),
            })?;
            assert_eq!(blocks, flux::STEPS * flux::BLOCKS);
            if previews {
                assert!(steps.into_iter().eq(1..flux::STEPS));
            } else {
                assert!(steps.is_empty());
            }
            let Output::Image(pixels) = result else {
                anyhow::bail!("expected an image");
            };
            assert_eq!(pixels.len(), job.width * job.height * 3);
            Ok(pixels)
        };
        assert!(
            render(true)? == render(false)?,
            "previews changed the final image"
        );
        Ok(())
    }
}
