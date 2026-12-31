use super::{Editor, Generate, OpenMarkdown, Redo, Save, SwitchField, Undo, fields::Field};
use gpui::{
    Context, Div, ExternalPaths, FontWeight, ObjectFit, PlatformInput, PromptLevel, Role, Stateful,
    Toggled, Window, div, img, prelude::*, px, relative, rgb, white,
};

const INK: u32 = 0x192538;
const MUTED: u32 = 0x617087;
const LINE: u32 = 0xd7dfe9;
const BLUE: u32 = 0x235ccc;
const SIDEBAR: f32 = 330.;

fn row() -> Div {
    div().flex().items_center()
}

fn heading(text: &'static str) -> Div {
    div()
        .text_size(px(21.))
        .font_weight(FontWeight::SEMIBOLD)
        .child(text)
}

fn button(id: &'static str, label: &'static str) -> Stateful<Div> {
    row()
        .id(id)
        .role(Role::Button)
        .aria_label(label)
        .px(px(14.))
        .h(px(33.))
        .rounded(px(8.))
        .border_1()
        .border_color(rgb(LINE))
        .bg(white())
        .font_weight(FontWeight::MEDIUM)
        .child(label)
}

fn field(input: &Field) -> Div {
    input
        .view
        .clone()
        .into_element()
        .bg(white())
        .border_1()
        .border_color(rgb(LINE))
        .rounded(px(8.))
        .focus(|s| s.border_color(rgb(BLUE)))
}

fn dimension(label: &'static str, input: &Field) -> Div {
    div()
        .flex()
        .flex_col()
        .flex_1()
        .gap_2()
        .child(div().font_weight(FontWeight::MEDIUM).child(label))
        .child(field(input).h(px(36.)).px(px(6.)).py(px(7.)))
}

impl Editor {
    fn sidebar(&self, cx: &mut Context<Self>) -> Div {
        let busy = self.busy();
        let open = button(
            "open-markdown",
            if self.importing {
                "Opening…"
            } else {
                "Open or drop Markdown…"
            },
        )
        .when(busy, |d| d.opacity(0.5))
        .when(!busy, |d| {
            d.cursor_pointer()
                .hover(|s| s.border_color(rgb(BLUE)).text_color(rgb(BLUE)))
                .on_drag_move::<ExternalPaths>(|drag, window, cx| {
                    // GPUI 0.3 suppresses hover and drops after a keystroke until
                    // it sees a mouse move. File drags don't switch modes themselves.
                    if window.last_input_was_keyboard()
                        && drag.bounds.contains(&drag.event.position)
                    {
                        let movement = drag.event.clone();
                        window.defer(cx, move |window, cx| {
                            window.dispatch_event(PlatformInput::MouseMove(movement), cx);
                        });
                    }
                })
                .drag_over::<ExternalPaths>(|s, _, _, _| {
                    s.bg(rgb(0xe4efff))
                        .border_color(rgb(BLUE))
                        .text_color(rgb(BLUE))
                })
                .on_click(cx.listener(|this, _, _, cx| this.choose_markdown(cx)))
                .on_drop(cx.listener(|this, files: &ExternalPaths, _, cx| {
                    this.import_markdown(files.paths().to_vec(), cx)
                }))
        });
        let models = self
            .models
            .as_ref()
            .and_then(|path| path.file_name())
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "Choose folder…".into());
        let checkbox = row()
            .justify_center()
            .size(px(16.))
            .rounded(px(4.))
            .border_1()
            .border_color(rgb(LINE))
            .when(self.previews, |d| {
                d.bg(rgb(BLUE))
                    .border_color(rgb(BLUE))
                    .text_color(white())
                    .font_weight(FontWeight::BOLD)
                    .child("✓")
            });
        let generate = row()
            .id("generate")
            .role(Role::Button)
            .aria_label("Generate header")
            .justify_center()
            .gap_2()
            .h(px(42.))
            .rounded(px(9.))
            .bg(rgb(BLUE))
            .text_color(white())
            .font_weight(FontWeight::SEMIBOLD)
            .text_size(px(14.))
            .when(busy, |d| d.opacity(0.58))
            .when(!busy, |d| {
                d.cursor_pointer()
                    .hover(|s| s.bg(rgb(0x194eb5)))
                    .on_click(cx.listener(|this, _, window, cx| this.generate(window, cx)))
            })
            .child(if self.running {
                "Generating…"
            } else {
                "Generate header"
            })
            .when(!busy, |d| {
                d.child(div().opacity(0.8).text_size(px(12.)).child("⌘↩"))
            });

        div()
            .flex()
            .flex_col()
            .flex_none()
            .w(px(SIDEBAR))
            .h_full()
            .bg(white())
            .border_r_1()
            .border_color(rgb(LINE))
            .p(px(24.))
            .gap(px(16.))
            .child(
                row()
                    .justify_between()
                    .child(heading("Article"))
                    .child(open),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(div().font_weight(FontWeight::MEDIUM).child("Headline"))
                    .child(
                        field(&self.fields.headline)
                            .h(px(59.))
                            .px(px(6.))
                            .py(px(10.)),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .flex_1()
                    .gap_2()
                    .child(
                        row()
                            .justify_between()
                            .child(div().font_weight(FontWeight::MEDIUM).child("Body"))
                            .child(div().text_color(rgb(MUTED)).child("Optional")),
                    )
                    .child(field(&self.fields.body).flex_1().py(px(9.)).px(px(6.))),
            )
            .child(
                row()
                    .gap_3()
                    .child(dimension("Width (px)", &self.fields.width))
                    .child(dimension("Height (px)", &self.fields.height)),
            )
            .child(
                row()
                    .id("previews")
                    .role(Role::CheckBox)
                    .aria_label("Live previews")
                    .aria_toggled(if self.previews {
                        Toggled::True
                    } else {
                        Toggled::False
                    })
                    .gap_2()
                    .when(!busy, |d| {
                        d.cursor_pointer().on_click(cx.listener(|this, _, _, cx| {
                            this.previews = !this.previews;
                            cx.notify();
                        }))
                    })
                    .when(busy, |d| d.opacity(0.6))
                    .child(checkbox)
                    .child("Live previews"),
            )
            .child(generate)
            .child(
                row()
                    .justify_between()
                    .gap_3()
                    .border_t_1()
                    .border_color(rgb(LINE))
                    .pt(px(15.))
                    .child(div().text_color(rgb(MUTED)).child("Model folder"))
                    .child(
                        div()
                            .id("models")
                            .role(Role::Button)
                            .aria_label("Choose model folder")
                            .truncate()
                            .text_color(rgb(BLUE))
                            .when(!busy, |d| {
                                d.cursor_pointer().hover(|s| s.underline()).on_click(
                                    cx.listener(|this, _, _, cx| this.choose_models(false, cx)),
                                )
                            })
                            .child(models),
                    ),
            )
    }

    fn preview(&self, window: &Window, cx: &mut Context<Self>) -> Div {
        let ratio = self.args.width as f32 / self.args.height as f32;
        let available = window.viewport_size();
        let width = (f32::from(available.width) - SIDEBAR - 66.)
            .min((f32::from(available.height) - 196.) * ratio);
        let can_save = self.final_rgb.is_some() && !self.busy();
        let save = button(
            "save",
            if self.saving {
                "Saving…"
            } else {
                "Save PNG…"
            },
        )
        .when(!can_save, |d| d.opacity(0.5))
        .when(can_save, |d| {
            d.cursor_pointer()
                .hover(|s| s.border_color(rgb(BLUE)).text_color(rgb(BLUE)))
                .on_click(cx.listener(|this, _, _, cx| this.save(cx)))
        });
        let actions = row()
            .gap_2()
            .when(self.image_prompt.is_some(), |d| {
                d.child(
                    button("view-prompt", "View Prompt")
                        .cursor_pointer()
                        .hover(|s| s.border_color(rgb(BLUE)).text_color(rgb(BLUE)))
                        .on_click(cx.listener(|this, _, window, cx| {
                            if let Some(prompt) = &this.image_prompt {
                                _ = window.prompt(
                                    PromptLevel::Info,
                                    "Image Prompt",
                                    Some(prompt),
                                    &["OK"],
                                    cx,
                                );
                            }
                        })),
                )
            })
            .child(save);
        let frame = div()
            .flex()
            .items_center()
            .justify_center()
            .w(px(width))
            .h(px(width / ratio))
            .rounded(px(10.))
            .shadow_sm()
            .overflow_hidden()
            .border_1()
            .border_color(rgb(LINE))
            .bg(white())
            .map(|d| match &self.frame {
                Some(image) => d.child(
                    img(image.clone())
                        .size_full()
                        .rounded(px(9.))
                        .object_fit(ObjectFit::Contain),
                ),
                None => d.child(placeholder(self.running, self.previews)),
            });
        let label = match self.preview_step {
            Some(step) => format!("Step {step} of {}", crate::flux::STEPS),
            None => format!("{} × {}  ·  PNG", self.args.width, self.args.height),
        };
        let footer = div()
            .flex()
            .flex_col()
            .gap_2()
            .child(
                row()
                    .gap_3()
                    .justify_between()
                    .child(
                        div()
                            .truncate()
                            .font_weight(FontWeight::MEDIUM)
                            .child(self.status.clone()),
                    )
                    .child(
                        div()
                            .text_color(rgb(MUTED))
                            .child(format!("{:.0}%", self.progress * 100.)),
                    ),
            )
            .child(
                div()
                    .id("progress")
                    .role(Role::ProgressIndicator)
                    .aria_label(self.status.clone())
                    .aria_min_numeric_value(0.)
                    .aria_max_numeric_value(1.)
                    .aria_numeric_value(self.progress as f64)
                    .w_full()
                    .h(px(6.))
                    .rounded_full()
                    .bg(rgb(0xdce3ee))
                    .child(
                        div()
                            .h_full()
                            .w(relative(self.progress))
                            .rounded_full()
                            .bg(rgb(BLUE)),
                    ),
            )
            .child(
                row()
                    .justify_between()
                    .text_color(rgb(MUTED))
                    .text_size(px(12.))
                    .child("FLUX.2 Klein 4B")
                    .child(
                        self.seed
                            .map_or_else(|| "Local generation".into(), |s| format!("Seed {s}")),
                    ),
            );

        div()
            .flex()
            .flex_col()
            .flex_1()
            .min_w_0()
            .h_full()
            .px(px(32.))
            .py(px(24.))
            .child(
                row()
                    .justify_between()
                    .child(
                        row()
                            .gap_3()
                            .child(heading("Preview"))
                            .child(div().text_color(rgb(MUTED)).child(label)),
                    )
                    .child(actions),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_center()
                    .flex_1()
                    .min_h_0()
                    .child(frame),
            )
            .when_some(self.error.as_ref(), |d, error| {
                d.child(div().mb_3().text_color(rgb(0xb0292e)).child(error.clone()))
            })
            .child(footer)
    }
}

fn placeholder(running: bool, previews: bool) -> Div {
    let caption = match (running, previews) {
        (true, true) => "The first preview appears after step 1",
        (true, false) => "Generating your header…",
        _ => "Your header will appear here",
    };
    // A small landscape mark drawn with GPUI primitives.
    let landscape = div()
        .relative()
        .overflow_hidden()
        .w(px(72.))
        .h(px(48.))
        .rounded(px(9.))
        .bg(rgb(0xe4efff))
        .child(
            div()
                .absolute()
                .right(px(12.))
                .top(px(8.))
                .size(px(12.))
                .rounded_full()
                .bg(rgb(0xf5b746)),
        )
        .child(
            div()
                .absolute()
                .right(px(-9.))
                .top(px(24.))
                .size(px(56.))
                .rounded_full()
                .bg(rgb(0x92b9fb)),
        )
        .child(
            div()
                .absolute()
                .left(px(-16.))
                .top(px(19.))
                .size(px(71.))
                .rounded_full()
                .bg(rgb(0x507fdd)),
        );
    div()
        .flex()
        .flex_col()
        .items_center()
        .gap_3()
        .text_color(rgb(MUTED))
        .child(landscape)
        .child(caption)
}

impl Render for Editor {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .size_full()
            .bg(rgb(0xf4f6fa))
            .text_color(rgb(INK))
            .text_size(px(13.))
            .on_action(cx.listener(|this, _: &OpenMarkdown, _, cx| this.choose_markdown(cx)))
            .on_action(cx.listener(|this, _: &Generate, window, cx| this.generate(window, cx)))
            .on_action(cx.listener(|this, _: &Save, _, cx| this.save(cx)))
            .on_action(cx.listener(|this, _: &Undo, window, cx| {
                if let Some(manager) = this.fields.undo_manager(window, cx) {
                    manager.undo();
                }
            }))
            .on_action(cx.listener(|this, _: &Redo, window, cx| {
                if let Some(manager) = this.fields.undo_manager(window, cx) {
                    manager.redo();
                }
            }))
            .on_action(cx.listener(|this, _: &SwitchField, window, cx| {
                this.fields.switch_field(window, cx);
            }))
            .child(self.sidebar(cx))
            .child(self.preview(window, cx))
    }
}
