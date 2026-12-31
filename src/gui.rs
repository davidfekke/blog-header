mod fields;
mod markdown;
mod view;

use crate::{
    Args, Event, Input, Output, check_destination, flux, png_file, save_png, validate_dimensions,
};
use anyhow::{Context as _, Result};
use fields::Fields;
use gpui::{
    Bounds, Context, Focusable, KeyBinding, Menu, MenuItem, OsAction, PathPromptOptions,
    RenderImage, Window, WindowBounds, WindowOptions, actions, prelude::*, px, size,
};
use objc2::{AnyThread, MainThreadMarker};
use objc2_app_kit::{
    NSAboutPanelOptionApplicationIcon, NSAboutPanelOptionApplicationName,
    NSAboutPanelOptionApplicationVersion, NSAboutPanelOptionCredits, NSApplication, NSFont,
    NSFontAttributeName, NSImage, NSLinkAttributeName, NSMutableParagraphStyle,
    NSParagraphStyleAttributeName, NSTextAlignment,
};
use objc2_foundation::{
    NSBundle, NSData, NSMutableAttributedString, NSMutableDictionary, NSRange, NSString, NSURL,
    NSUserDefaults, ns_string,
};
use std::{path::PathBuf, sync::Arc};

actions!(
    blog_header,
    [
        About,
        OpenMarkdown,
        Generate,
        Save,
        SwitchField,
        Quit,
        Cut,
        Copy,
        Paste,
        SelectAll,
        Undo,
        Redo
    ]
);

// Finder uses the bundle icon. Direct launches (cargo run or --gui) have no bundle.
fn set_unbundled_dock_icon() {
    if NSBundle::mainBundle().bundleIdentifier().is_some() {
        return;
    }
    let data = NSData::with_bytes(include_bytes!("../assets/AppIcon.png"));
    if let Some(icon) = NSImage::initWithData(NSImage::alloc(), &data) {
        let main = MainThreadMarker::new().expect("GPUI runs on the main thread");
        // SAFETY: AppKit receives a non-null image on the main thread.
        unsafe { NSApplication::sharedApplication(main).setApplicationIconImage(Some(&icon)) };
    }
}

fn show_about() {
    let main = MainThreadMarker::new().expect("GPUI runs on the main thread");
    let app = NSApplication::sharedApplication(main);
    // Direct launches have no bundle metadata for the standard panel.
    let options = NSMutableDictionary::<NSString, objc2::runtime::AnyObject>::new();
    let website = ns_string!("https://fek.io");
    let text = NSString::from_str(&format!("David Fekke LLC\n{website}"));
    let credits =
        NSMutableAttributedString::initWithString(NSMutableAttributedString::alloc(), &text);
    let paragraph = NSMutableParagraphStyle::new();
    paragraph.setAlignment(NSTextAlignment::Center);
    let all = NSRange::new(0, text.length());
    // SAFETY: The attributes use AppKit's expected value types and UTF-16 ranges
    // from the same string. The panel accepts attributed credits, strings and an image.
    unsafe {
        credits.addAttribute_value_range(NSParagraphStyleAttributeName, &paragraph, all);
        credits.addAttribute_value_range(NSFontAttributeName, &NSFont::systemFontOfSize(13.), all);
        credits.addAttribute_value_range(NSLinkAttributeName, website, text.rangeOfString(website));
        options.insert(NSAboutPanelOptionCredits, &credits);
        options.insert(NSAboutPanelOptionApplicationName, ns_string!("Blog Header"));
        options.insert(
            NSAboutPanelOptionApplicationVersion,
            &NSString::from_str(env!("CARGO_PKG_VERSION")),
        );
        if let Some(icon) = app.applicationIconImage() {
            options.insert(NSAboutPanelOptionApplicationIcon, &icon);
        }
        app.orderFrontStandardAboutPanelWithOptions(&options);
    }
}

pub fn open(args: Args) -> Result<()> {
    gpui_platform::application().run(move |cx| {
        set_unbundled_dock_icon();
        cx.on_action(|_: &About, _| show_about());
        cx.on_action(|_: &Quit, cx| cx.quit());
        cx.on_window_closed(|cx, _| cx.quit()).detach();
        cx.bind_keys([
            KeyBinding::new("cmd-q", Quit, None),
            KeyBinding::new("cmd-w", Quit, None),
            KeyBinding::new("cmd-o", OpenMarkdown, None),
            KeyBinding::new("cmd-enter", Generate, None),
            KeyBinding::new("cmd-s", Save, None),
            KeyBinding::new("tab", SwitchField, None),
            KeyBinding::new("shift-tab", SwitchField, None),
            KeyBinding::new("cmd-x", Cut, None),
            KeyBinding::new("cmd-c", Copy, None),
            KeyBinding::new("cmd-v", Paste, None),
            KeyBinding::new("cmd-a", SelectAll, None),
            KeyBinding::new("cmd-z", Undo, None),
            KeyBinding::new("cmd-shift-z", Redo, None),
        ]);
        cx.set_menus([
            Menu::new("Blog Header").items([
                MenuItem::action("About Blog Header", About),
                MenuItem::separator(),
                MenuItem::action("Quit Blog Header", Quit),
            ]),
            Menu::new("File").items([
                MenuItem::action("Open Markdown…", OpenMarkdown),
                MenuItem::action("Generate Header", Generate),
                MenuItem::action("Save PNG…", Save),
            ]),
            Menu::new("Edit").items([
                MenuItem::action("Undo", Undo),
                MenuItem::action("Redo", Redo),
                MenuItem::separator(),
                MenuItem::os_action("Cut", Cut, OsAction::Cut),
                MenuItem::os_action("Copy", Copy, OsAction::Copy),
                MenuItem::os_action("Paste", Paste, OsAction::Paste),
                MenuItem::os_action("Select All", SelectAll, OsAction::SelectAll),
            ]),
        ]);
        let bounds = Bounds::centered(None, size(px(1080.), px(650.)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            window_min_size: Some(size(px(830.), px(510.))),
            ..Default::default()
        };
        let window = cx.open_window(options, move |window, cx| {
            window.set_window_title("Blog Header");
            cx.new(|cx| Editor::new(args, window, cx))
        });
        cx.spawn(async move |cx| {
            if let Err(error) = window.await {
                eprintln!("Could not open Blog Header: {error:#}");
                cx.update(|cx| cx.quit());
            }
        })
        .detach();
        cx.activate(true);
    });
    Ok(())
}

struct Editor {
    args: Args,
    fields: Fields,
    models: Option<PathBuf>,
    previews: bool,
    importing: bool,
    running: bool,
    saving: bool,
    progress: f32,
    status: String,
    error: Option<String>,
    image_prompt: Option<String>,
    frame: Option<Arc<RenderImage>>,
    preview_step: Option<usize>,
    // Only the finished image can be exported.
    final_rgb: Option<Arc<Vec<u8>>>,
    seed: Option<u64>,
}

impl Editor {
    fn new(args: Args, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let models = args.model_dir().or_else(|| {
            NSUserDefaults::standardUserDefaults()
                .URLForKey(ns_string!("BlogHeaderModels"))
                .and_then(|url| url.to_file_path())
        });
        Self {
            fields: Fields::new(window, cx, args.width, args.height),
            args,
            models,
            previews: true,
            importing: false,
            running: false,
            saving: false,
            progress: 0.,
            status: "Ready to generate".into(),
            error: None,
            image_prompt: None,
            frame: None,
            preview_step: None,
            final_rgb: None,
            seed: None,
        }
    }

    fn busy(&self) -> bool {
        self.importing || self.running || self.saving
    }

    fn choose_markdown(&mut self, cx: &mut Context<Self>) {
        if self.busy() {
            return;
        }
        let dialog = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Open Markdown".into()),
        });
        cx.spawn(async move |this, cx| {
            let selection = dialog
                .await
                .context("Opening the Markdown picker")
                .and_then(|r| r);
            _ = this.update(cx, |this, cx| match selection {
                Ok(Some(paths)) => this.import_markdown(paths, cx),
                Ok(None) => (),
                Err(e) => {
                    this.error = Some(format!("{e:#}"));
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn import_markdown(&mut self, paths: Vec<PathBuf>, cx: &mut Context<Self>) {
        if self.busy() {
            return;
        }
        self.importing = true;
        cx.notify();
        let import = cx.background_spawn(async move { markdown::read(&paths) });
        cx.spawn(async move |this, cx| {
            let result = import.await;
            _ = this.update(cx, |this, cx| {
                this.importing = false;
                match result {
                    Ok(article) => {
                        this.fields.headline.replace(&article.headline);
                        this.fields.body.replace(&article.body);
                        this.error = None;
                    }
                    Err(e) => this.error = Some(format!("{e:#}")),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn choose_models(&mut self, generate: bool, cx: &mut Context<Self>) {
        let dialog = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Use model folder".into()),
        });
        cx.spawn(async move |this, cx| {
            let selection = dialog
                .await
                .context("Opening the model folder picker")
                .and_then(|r| r);
            _ = this.update_in(cx, |this, window, cx| {
                match selection {
                    Ok(Some(paths)) => {
                        let Some(dir) = paths.into_iter().next() else {
                            return;
                        };
                        let url = NSURL::from_directory_path(&dir);
                        NSUserDefaults::standardUserDefaults()
                            .setURL_forKey(url.as_deref(), ns_string!("BlogHeaderModels"));
                        this.models = Some(dir);
                        this.error = None;
                        if generate {
                            this.generate(window, cx);
                        }
                    }
                    Ok(None) => (),
                    Err(e) => this.error = Some(format!("{e:#}")),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn generate(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.busy() {
            return;
        }
        let headline = self.fields.headline.value();
        if headline.trim().is_empty() {
            self.error = Some("Enter a headline to generate a header.".into());
            window.focus(&self.fields.headline.view.focus_handle(cx), cx);
            cx.notify();
            return;
        }
        let dimensions =
            match parse_dimensions(&self.fields.width.value(), &self.fields.height.value()) {
                Ok(size) => size,
                Err(error) => {
                    self.error = Some(error.to_string());
                    cx.notify();
                    return;
                }
            };
        let Some(dir) = self.models.clone() else {
            self.choose_models(true, cx);
            return;
        };
        let body = self.fields.body.value();
        // Keep previews and PNG export tied to this render even if the fields change.
        (self.args.width, self.args.height) = dimensions;
        let job = self.args.job(dir);
        self.running = true;
        self.seed = Some(job.seed);
        self.error = None;
        self.image_prompt = None;
        self.final_rgb = None;
        self.preview_step = None;
        if let Some(old) = self.frame.take() {
            cx.drop_image(old, Some(window));
        }
        self.update_progress(Event::Loading, cx);

        let previews = self.previews;
        let (tx, rx) = async_channel::unbounded();
        let render = cx.background_spawn(async move {
            job.run(
                Input::Article { headline, body },
                false,
                previews,
                |event| {
                    _ = tx.try_send(event);
                },
            )
        });
        cx.spawn(async move |this, cx| {
            while let Ok(event) = rx.recv().await {
                if this
                    .update(cx, |this, cx| this.update_progress(event, cx))
                    .is_err()
                {
                    return;
                }
            }
            let result = render.await;
            _ = this.update(cx, |this, cx| {
                this.running = false;
                match result {
                    Ok(Output::Image(rgb)) => {
                        this.display(&rgb, cx);
                        this.final_rgb = Some(Arc::new(rgb));
                        this.preview_step = None;
                        this.progress = 1.;
                        this.status = "Header ready".into();
                    }
                    Ok(Output::Prompt(_)) => unreachable!("GUI always renders an image"),
                    Err(e) => {
                        this.error = Some(format!("{e:#}"));
                        this.status = "Generation failed".into();
                        this.progress = 0.;
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn update_progress(&mut self, event: Event, cx: &mut Context<Self>) {
        // Reserve the ends of the bar for prompt preparation and final decoding.
        // The middle tracks all transformer blocks, not a simulated timer.
        match event {
            Event::Downloading(name, percent) => {
                self.progress = f32::from(percent) / 100.;
                self.status = format!("Downloading {name} · {percent}%");
            }
            Event::Loading => (self.progress, self.status) = (0.01, "Loading Qwen3".into()),
            Event::Writing | Event::UsingPrompt => {
                (self.progress, self.status) = (0.05, "Writing the image prompt".into())
            }
            Event::Encoding(prompt) => {
                self.image_prompt = Some(prompt);
                (self.progress, self.status) = (0.12, "Encoding the prompt".into())
            }
            Event::Rendering => {
                (self.progress, self.status) = (0.16, "Loading FLUX.2 Klein".into())
            }
            Event::Block(step, block) => {
                let completed = (step - 1) * flux::BLOCKS + block;
                self.progress =
                    0.16 + 0.72 * completed as f32 / (flux::STEPS * flux::BLOCKS) as f32;
                self.status = format!(
                    "Denoising  ·  Step {step} of {}  ·  Block {block} of {}",
                    flux::STEPS,
                    flux::BLOCKS
                );
            }
            Event::Previewing(step) => self.status = format!("Decoding preview {step}"),
            Event::Preview(step, rgb) => {
                self.display(&rgb, cx);
                self.preview_step = Some(step);
            }
            Event::Decoding => self.status = "Decoding the final image".into(),
            Event::Decoder(level, w, h) => {
                self.progress = 0.88 + 0.03 * (level - 1) as f32;
                self.status = format!("Decoding  ·  Stage {level} of 4  ·  {w} × {h}");
            }
        }
        cx.notify();
    }

    fn display(&mut self, rgb: &[u8], cx: &mut Context<Self>) {
        let image = render_image(self.args.width, self.args.height, rgb);
        if let Some(old) = self.frame.replace(Arc::new(image)) {
            cx.drop_image(old, None);
        }
    }

    fn save(&mut self, cx: &mut Context<Self>) {
        let Some(rgb) = self.final_rgb.clone() else {
            return;
        };
        if self.busy() {
            return;
        }
        let (width, height) = (self.args.width, self.args.height);
        let home = std::env::home_dir().unwrap_or_default();
        let name = format!("header-{}.png", self.seed.unwrap());
        let dialog = cx.prompt_for_new_path(&home.join("Pictures"), Some(&name));
        self.saving = true;
        self.error = None;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let result = match dialog
                .await
                .context("Opening the save dialog")
                .and_then(|r| r)
            {
                Ok(Some(path)) => {
                    cx.background_spawn(async move { export(path, width, height, &rgb).map(Some) })
                        .await
                }
                other => other,
            };
            _ = this.update(cx, |this, cx| {
                this.saving = false;
                match result {
                    Ok(Some(path)) => this.status = format!("Saved {}", path.display()),
                    Ok(None) => (),
                    Err(e) => this.error = Some(format!("{e:#}")),
                }
                cx.notify();
            });
        })
        .detach();
    }
}

fn parse_dimensions(width: &str, height: &str) -> Result<(usize, usize)> {
    let width = width
        .trim()
        .parse()
        .context("Enter a whole number for width.")?;
    let height = height
        .trim()
        .parse()
        .context("Enter a whole number for height.")?;
    validate_dimensions(width, height)?;
    Ok((width, height))
}

fn render_image(width: usize, height: usize, rgb: &[u8]) -> RenderImage {
    // GPUI's sprite atlas accepts BGRA bytes in an image::Frame.
    let pixels = image::RgbaImage::from_fn(width as u32, height as u32, |x, y| {
        let i = 3 * (y as usize * width + x as usize);
        image::Rgba([rgb[i + 2], rgb[i + 1], rgb[i], 255])
    });
    RenderImage::new([image::Frame::new(pixels)])
}

fn export(mut path: PathBuf, width: usize, height: usize, rgb: &[u8]) -> Result<PathBuf> {
    // Only an exact path from NSSavePanel has gone through its replace prompt.
    let confirmed = path.extension().is_some() && path.exists();
    if path.extension().is_none() {
        path.set_extension("png");
    }
    check_destination(&path, confirmed)?;
    save_png(png_file(&path)?, &path, confirmed, width, height, rgb)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_fields_accept_valid_pixel_sizes() -> Result<()> {
        assert_eq!(parse_dimensions("1024", "512")?, (1024, 512));
        assert_eq!(parse_dimensions(" 640 ", "960\n")?, (640, 960));
        assert_eq!(parse_dimensions("2048", "512")?, (2048, 512));
        for (width, height) in [
            ("", "512"),
            ("512", "abc"),
            ("512.5", "512"),
            ("64", "512"),
            ("1024", "513"),
            ("2048", "1024"),
        ] {
            assert!(parse_dimensions(width, height).is_err());
        }
        Ok(())
    }

    #[test]
    fn frame_preserves_rgb_colors_in_gpui_byte_order() {
        let frame = render_image(2, 1, &[255, 32, 0, 1, 2, 3]);
        assert_eq!(frame.as_bytes(0).unwrap(), [0, 32, 255, 255, 3, 2, 1, 255]);
    }

    #[test]
    fn adding_png_extension_does_not_overwrite_an_unconfirmed_file() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let name = tmp.path().join("my header");
        let png = export(name.clone(), 1, 1, &[255, 32, 0])?;
        assert_eq!(png, name.with_extension("png"));
        let first = std::fs::read(&png)?;
        assert!(export(name.clone(), 1, 1, &[0; 3]).is_err());
        assert_eq!(std::fs::read(png)?, first);
        assert!(export(name.with_extension("jpg"), 1, 1, &[0; 3]).is_err());
        Ok(())
    }
}
