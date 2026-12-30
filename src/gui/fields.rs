//! Give each input its own NSTextView. This keeps keyboard focus inside
//! GPUI's embedded views instead of moving into the window's shared editor.
use gpui::{App, Focusable, NativeView, Window, white};
use objc2::{MainThreadMarker, rc::Retained};
use objc2_app_kit::{
    NSAppearance, NSAppearanceCustomization, NSAppearanceNameAqua, NSFont, NSTextView,
};
use objc2_foundation::NSUndoManager;
use std::ptr::NonNull;

pub struct Fields {
    pub headline: NativeView,
    pub body: NativeView,
    title: Retained<NSTextView>,
    article: Retained<NSTextView>,
}

impl Fields {
    pub fn new(window: &mut Window, cx: &mut App) -> Self {
        let main = MainThreadMarker::new().expect("GPUI runs on the main thread");
        let mut editor = |font_size| {
            let scroll = NSTextView::scrollableTextView(main);
            let text = scroll
                .documentView()
                .unwrap()
                .downcast::<NSTextView>()
                .unwrap();
            text.setRichText(false);
            text.setAllowsUndo(true);
            text.setFont(Some(&NSFont::systemFontOfSize(font_size)));
            scroll.setAutohidesScrollers(true);

            // SAFETY: The scroll view was just created on the main thread and has
            // no superview. NativeView retains it for the entire attachment.
            let handle = unsafe {
                scroll
                    .setAppearance(NSAppearance::appearanceNamed(NSAppearanceNameAqua).as_deref());
                NativeView::new(NonNull::from(&*scroll).cast(), window, cx)
            }
            .expect("macOS supports embedded AppKit views");
            handle.set_background(white(), cx);
            handle.reserve_action::<super::Generate>();
            handle.reserve_action::<super::Save>();
            handle.reserve_action::<super::SwitchField>();
            handle.reserve_action::<super::Undo>();
            handle.reserve_action::<super::Redo>();
            (handle, text)
        };
        let (headline, title) = editor(15.);
        let (body, article) = editor(14.);
        window.focus(&headline.focus_handle(cx), cx);
        Self {
            headline,
            body,
            title,
            article,
        }
    }

    pub fn values(&self) -> (String, String) {
        (
            self.title.string().to_string(),
            self.article.string().to_string(),
        )
    }

    pub fn undo_manager(&self, window: &Window, cx: &App) -> Option<Retained<NSUndoManager>> {
        if self.headline.focus_handle(cx).is_focused(window) {
            self.title.undoManager()
        } else {
            self.article.undoManager()
        }
    }
}
