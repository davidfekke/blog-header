mod flux;
mod generation;
#[cfg(target_os = "macos")]
mod gui;
mod models;
mod qwen;
mod vae;
mod weights;

use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use generation::{Event, Input, Job, Output};
use std::{
    fs,
    io::{self, IsTerminal, Read, Write},
    path::{Path, PathBuf},
    time::Instant,
};
use tempfile::NamedTempFile;

/// Turn a post into a PNG using local Qwen3 and FLUX.2 Klein weights.
#[derive(Parser, Debug)]
#[command(
    version,
    after_help = "Examples:
  blog-header --gui
  blog-header --headline 'Learning to fly' --body-file post.md -o flight.png
  blog-header --headline 'Building in Rust' --body 'A small print shop on my Mac.' -o rust.png
  cat post.md | blog-header --headline 'Island hopping' --prompt-only
  blog-header --prompt 'A watercolor of a seaplane at sunrise' --seed 42 -o island.png"
)]
struct Args {
    /// Open the Mac window (also the default on macOS with no arguments)
    #[arg(long, conflicts_with_all = ["headline", "body", "body_file", "output", "force", "prompt", "prompt_only"])]
    gui: bool,

    /// Article title. Pass the body inline, from a file, or through stdin
    #[arg(short = 't', long, required_unless_present_any = ["prompt", "gui"])]
    headline: Option<String>,

    /// Inline article text
    #[arg(short, long, conflicts_with = "body_file")]
    body: Option<String>,

    /// UTF-8 article or Markdown file, or - for stdin
    #[arg(short = 'f', long, value_name = "FILE")]
    body_file: Option<PathBuf>,

    /// Destination PNG. Parent directories are created as needed
    #[arg(
        short,
        long,
        required_unless_present_any = ["prompt_only", "gui"],
        value_name = "PNG"
    )]
    output: Option<PathBuf>,

    /// Print the generated description to stdout and skip rendering
    #[arg(long,conflicts_with_all=["output","force"])]
    prompt_only: bool,

    /// Render a prepared description directly, skipping the writing pass
    #[arg(long,conflicts_with_all=["headline","body","body_file","prompt_only"])]
    prompt: Option<String>,

    /// Folder for existing models and automatic downloads (overrides GGUF_HOME)
    #[arg(long, value_name = "DIR")]
    models_dir: Option<PathBuf>,

    /// Fix the seed for both generation stages. Omit or pass -1 to randomize
    #[arg(long,allow_negative_numbers=true, default_value_t=-1,value_parser=clap::value_parser!(i64).range(-1..))]
    seed: i64,

    /// Image width in pixels, a multiple of 16
    #[arg(long, default_value_t = 1024)]
    width: usize,

    /// Image height in pixels, a multiple of 16
    #[arg(long, default_value_t = 512)]
    height: usize,

    /// Replace an existing PNG only after successful generation
    #[arg(long)]
    force: bool,
}

fn read_body(args: &Args) -> Result<String> {
    let body = match (&args.body, &args.body_file) {
        (Some(text), _) => text.clone(),
        (_, Some(file)) if file != Path::new("-") => {
            fs::read_to_string(file).with_context(|| format!("reading {}", file.display()))?
        }
        _ => {
            ensure!(
                args.body_file.is_some() || !io::stdin().is_terminal(),
                "provide --body, --body-file or pipe the article to stdin"
            );
            let mut text = String::new();
            io::stdin()
                .read_to_string(&mut text)
                .context("reading article from stdin")?;
            text
        }
    };
    ensure!(!body.trim().is_empty(), "article body is empty");
    Ok(body)
}

fn validate_dimensions(w: usize, h: usize) -> Result<()> {
    ensure!(
        [w, h]
            .into_iter()
            .all(|d| (128..=2048).contains(&d) && d.is_multiple_of(16))
            && w * h <= 1_048_576,
        "use multiples of 16 from 128 to 2048, up to 1,048,576 pixels total"
    );
    Ok(())
}

fn check_destination(path: &Path, force: bool) -> Result<()> {
    ensure!(
        path.extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("png")),
        "output must have a .png extension"
    );
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            ensure!(meta.is_file(), "{} is not a regular file", path.display());
            ensure!(
                force,
                "{} already exists. Use --force to replace it",
                path.display()
            );
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => (),
        Err(e) => return Err(e.into()),
    }
    Ok(())
}

fn png_file(path: &Path) -> Result<NamedTempFile> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    NamedTempFile::new_in(parent).with_context(|| format!("writing in {}", parent.display()))
}

fn save_png(
    mut tmp: NamedTempFile,
    path: &Path,
    force: bool,
    width: usize,
    height: usize,
    rgb: &[u8],
) -> Result<()> {
    {
        let mut encoder = png::Encoder::new(tmp.as_file_mut(), width as u32, height as u32);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header()?;
        writer.write_image_data(rgb)?;
        writer.finish()?;
    }
    tmp.as_file_mut().sync_all()?;
    if force {
        tmp.persist(path)?;
    } else {
        tmp.persist_noclobber(path)?;
    }
    Ok(())
}

fn render_progress(step: usize, block: usize, start: Instant) {
    let pct = ((step - 1) * flux::BLOCKS + block) * 100 / (flux::STEPS * flux::BLOCKS);
    if io::stderr().is_terminal() {
        let filled = pct / 4;
        eprint!(
            "\r      Euler {step}/{}  [{}{}] {pct:3}%  ·  {:.0}s   ",
            flux::STEPS,
            "█".repeat(filled),
            "░".repeat(25 - filled),
            start.elapsed().as_secs_f32()
        );
        if pct == 100 {
            eprintln!();
        }
        let _ = io::stderr().flush();
    } else if block == 0 || block == flux::BLOCKS {
        eprintln!(
            "      Euler {step}/{} · {pct}% denoised · {:.1}s",
            flux::STEPS,
            start.elapsed().as_secs_f32()
        );
    }
}

impl Args {
    fn model_dir(&self) -> Option<PathBuf> {
        self.models_dir
            .clone()
            .or_else(|| std::env::var_os("GGUF_HOME").map(PathBuf::from))
            .filter(|path| !path.as_os_str().is_empty())
    }

    fn job(&self, dir: PathBuf) -> Job {
        Job {
            dir,
            width: self.width,
            height: self.height,
            seed: if self.seed < 0 {
                rand::random::<u32>() as u64
            } else {
                self.seed as u64
            },
        }
    }
}

fn run(args: Args) -> Result<()> {
    let start = Instant::now();
    validate_dimensions(args.width, args.height)?;
    if args.gui {
        #[cfg(target_os = "macos")]
        return gui::open(args);
        #[cfg(not(target_os = "macos"))]
        bail!("the GUI requires macOS");
    }
    let job = args.job(
        args.model_dir()
            .context("set GGUF_HOME or pass --models-dir to specify the model directory")?,
    );
    let input = if let Some(title) = &args.headline {
        ensure!(!title.trim().is_empty(), "empty headline");
        Input::Article {
            headline: title.clone(),
            body: read_body(&args)?,
        }
    } else {
        Input::Prompt(args.prompt.context("missing --prompt or --headline")?)
    };
    if let Some(path) = &args.output {
        check_destination(path, args.force)?;
        if let Some(file) = args.body_file.as_ref().filter(|f| f.is_file()) {
            ensure!(
                path.canonicalize().ok().as_ref() != Some(&file.canonicalize()?),
                "output would overwrite the input article"
            );
        }
    }
    let destination = args.output.as_deref().map(png_file).transpose()?;
    eprintln!("blog-header · seed {} · Apple Accelerate", job.seed);
    let total = if args.prompt_only { 2 } else { 6 };
    let stage = |n: usize, description: &str| {
        eprintln!(
            "[{n}/{total}] {description}  ({:.1}s)",
            start.elapsed().as_secs_f32()
        )
    };

    let output = job.run(input, args.prompt_only, false, |event| match event {
        Event::Downloading(name, percent) => eprintln!("Downloading {name} · {percent}%"),
        Event::Loading => stage(1, "Loading Qwen3 4B"),
        Event::Writing => stage(2, "Writing the image prompt"),
        Event::UsingPrompt => stage(2, "Using supplied prompt"),
        Event::Encoding(prompt) => {
            eprintln!("      {prompt}");
            stage(3, "Encoding the prompt for FLUX");
        }
        Event::Rendering => stage(
            4,
            &format!(
                "Rendering {}×{} with FLUX.2 Klein 4B",
                args.width, args.height
            ),
        ),
        Event::Block(step, block) => render_progress(step, block, start),
        Event::Previewing(_) | Event::Preview(..) => (),
        Event::Decoding => stage(5, "Decoding the image"),
        Event::Decoder(level, w, h) => eprintln!("      Decoder {level}/4 · {w}×{h}"),
    })?;
    let rgb = match output {
        Output::Prompt(prompt) => {
            println!("{prompt}");
            return Ok(());
        }
        Output::Image(rgb) => rgb,
    };
    stage(6, "Saving the PNG");
    let (Some(output), Some(tmp)) = (args.output, destination) else {
        bail!("missing --output")
    };
    save_png(tmp, &output, args.force, args.width, args.height, &rgb)
        .with_context(|| format!("saving {}", output.display()))?;
    eprintln!("Done in {:.1}s", start.elapsed().as_secs_f32());
    println!("{}", output.display());
    Ok(())
}

fn main() -> Result<()> {
    if cfg!(target_os = "macos") && std::env::args_os().len() == 1 {
        return run(Args::parse_from(["blog-header", "--gui"]));
    }
    run(Args::parse())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gui_accepts_render_settings_without_cli_input_or_output() -> Result<()> {
        let args = Args::try_parse_from([
            "blog-header",
            "--gui",
            "--models-dir",
            "test models",
            "--width",
            "512",
            "--height",
            "256",
            "--seed",
            "137",
        ])?;
        assert!(args.gui && args.headline.is_none() && args.output.is_none());
        let job = args.job(args.model_dir().unwrap());
        assert_eq!(job.dir, Path::new("test models"));
        assert_eq!((job.width, job.height, job.seed), (512, 256, 137));
        assert!(Args::try_parse_from(["blog-header", "--gui", "--prompt-only"]).is_err());
        assert!(Args::try_parse_from(["blog-header", "--gui", "-o", "out.png"]).is_err());
        Ok(())
    }

    #[test]
    fn cli_defaults_and_sources() -> Result<()> {
        use clap::CommandFactory;
        Args::command().debug_assert();
        let a = Args::try_parse_from([
            "blog-header",
            "-t",
            "New post",
            "-b",
            "Some text",
            "-o",
            "art.png",
        ])?;
        assert_eq!((a.width, a.height, a.seed), (1024, 512, -1));
        assert_eq!(read_body(&a)?, "Some text");
        let tmp = tempfile::tempdir()?;
        let file = tmp.path().join("A post.md");
        fs::write(&file, "Café ✈\n\nSea breeze")?;
        let a = Args::try_parse_from([
            "blog-header",
            "-t",
            "Café",
            "-f",
            file.to_str().unwrap(),
            "--prompt-only",
        ])?;
        assert_eq!(read_body(&a)?, "Café ✈\n\nSea breeze");
        Ok(())
    }

    #[test]
    fn invalid_invocations() {
        for flags in [
            vec!["-o", "test.png"],
            vec!["--headline", "A", "--body", "B"],
            vec![
                "--headline",
                "A",
                "--body",
                "B",
                "--body-file",
                "c.md",
                "-o",
                "a.png",
            ],
            vec!["--prompt", "Hello", "--headline", "Hi", "-o", "a.png"],
            vec!["--prompt", "Hello", "--prompt-only"],
            vec!["--prompt", "Hello", "-o", "a.png", "--seed", "-55"],
        ] {
            assert!(Args::try_parse_from(std::iter::once("blog-header").chain(flags)).is_err());
        }
        assert!(validate_dimensions(1024, 512).is_ok());
        for (w, h) in [(512, 0), (1025, 512), (2048, 2048), (usize::MAX, 512)] {
            assert!(validate_dimensions(w, h).is_err());
        }
        assert!(check_destination(Path::new("img.jpg"), false).is_err());
    }

    #[test]
    fn png_writes_are_atomic_and_do_not_clobber() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("new folder/header.png");
        let temp = png_file(&path)?;
        fs::write(&path, b"existing content")?;
        assert!(save_png(temp, &path, false, 1, 1, &[1, 2, 3]).is_err());
        assert!(check_destination(&path, false).is_err());
        assert!(save_png(png_file(&path)?, &path, true, 2, 2, &[1]).is_err());
        assert_eq!(fs::read(&path)?, b"existing content");
        save_png(png_file(&path)?, &path, true, 1, 1, &[8, 42, 120])?;
        let mut reader =
            png::Decoder::new(io::BufReader::new(fs::File::open(&path)?)).read_info()?;
        let mut rgb = [0u8; 3];
        let info = reader.next_frame(&mut rgb)?;
        assert_eq!((info.width, info.height, rgb), (1, 1, [8, 42, 120]));
        Ok(())
    }
}
