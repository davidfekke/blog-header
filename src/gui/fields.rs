//! Give each input its own NSTextView. This keeps keyboard focus inside
//! GPUI's embedded views instead of moving into the window's shared editor.
use gpui::{App, Focusable, NativeView, Window, white};
use objc2::{MainThreadMarker, rc::Retained};
use objc2_app_kit::{
    NSAppearance, NSAppearanceCustomization, NSAppearanceNameAqua, NSFont, NSTextView,
};
use objc2_foundation::{NSRange, NSString, NSUndoManager};
use std::ptr::NonNull;

pub struct Field {
    pub view: NativeView,
    text: Retained<NSTextView>,
}

impl Field {
    pub fn value(&self) -> String {
        self.text.string().to_string()
    }

    pub fn replace(&self, value: &str) {
        let range = NSRange::new(0, self.text.string().length());
        let replacement = NSString::from_str(value);
        // Use AppKit's editing notifications so an import participates in Undo.
        self.text.breakUndoCoalescing();
        if self
            .text
            .shouldChangeTextInRange_replacementString(range, Some(&replacement))
        {
            self.text
                .replaceCharactersInRange_withString(range, &replacement);
            self.text.didChangeText();
            let start = NSRange::new(0, 0);
            self.text.setSelectedRange(start);
            self.text.scrollRangeToVisible(start);
        }
    }
}

pub struct Fields {
    pub headline: Field,
    pub body: Field,
    pub width: Field,
    pub height: Field,
}

impl Fields {
    pub fn new(window: &mut Window, cx: &mut App, width: usize, height: usize) -> Self {
        let main = MainThreadMarker::new().expect("GPUI runs on the main thread");
        let mut editor = |font_size, dimension: Option<usize>| {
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
            if let Some(pixels) = dimension {
                text.setFieldEditor(true);
                text.setString(&NSString::from_str(&pixels.to_string()));
                scroll.setHasVerticalScroller(false);
            }

            // SAFETY: The scroll view was just created on the main thread and has
            // no superview. NativeView retains it for the entire attachment.
            let handle = unsafe {
                scroll
                    .setAppearance(NSAppearance::appearanceNamed(NSAppearanceNameAqua).as_deref());
                NativeView::new(NonNull::from(&*scroll).cast(), window, cx)
            }
            .expect("macOS supports embedded AppKit views");
            handle.set_background(white(), cx);
            handle.reserve_action::<super::OpenMarkdown>();
            handle.reserve_action::<super::Generate>();
            handle.reserve_action::<super::Save>();
            handle.reserve_action::<super::SwitchField>();
            handle.reserve_action::<super::Undo>();
            handle.reserve_action::<super::Redo>();
            Field { view: handle, text }
        };
        let fields = Self {
            headline: editor(15., None),
            body: editor(14., None),
            width: editor(14., Some(width)),
            height: editor(14., Some(height)),
        };
        window.focus(&fields.headline.view.focus_handle(cx), cx);
        fields
    }

    fn in_order(&self) -> [&Field; 4] {
        [&self.headline, &self.body, &self.width, &self.height]
    }

    pub fn switch_field(&self, window: &mut Window, cx: &mut App) {
        let mut fields = self.in_order();
        if window.modifiers().shift {
            fields.reverse();
        }
        let next = fields
            .iter()
            .position(|field| field.view.focus_handle(cx).is_focused(window))
            .map_or(0, |i| (i + 1) % fields.len());
        window.focus(&fields[next].view.focus_handle(cx), cx);
    }

    pub fn undo_manager(&self, window: &Window, cx: &App) -> Option<Retained<NSUndoManager>> {
        self.in_order()
            .into_iter()
            .find(|field| field.view.focus_handle(cx).is_focused(window))?
            .text
            .undoManager()
    }
}
