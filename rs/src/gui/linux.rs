//! GTK4 layer-shell surfaces on the overlay layer (Hyprland and other
//! wlroots compositors): they float over everything, full-screen windows
//! included.

use std::cell::{Cell, RefCell};
use std::io::BufRead;
use std::rc::Rc;
use std::time::{Duration, Instant};

use gtk4::prelude::*;
use gtk4::{cairo, gdk, glib, pango};
use gtk4_layer_shell::{Edge, KeyboardMode, Layer, LayerShell};

use super::{role_rgb, ConfirmSpec, Drawing, Ghost, Hud, TrackBox, INK, TRACKS_STALE_S};
use crate::count::SignOff;

fn app() -> gtk4::Application {
    gtk4::Application::builder().flags(gtk4::gio::ApplicationFlags::NON_UNIQUE).build()
}

fn style(css: &str) {
    let provider = gtk4::CssProvider::new();
    provider.load_from_string(css);
    if let Some(display) = gdk::Display::default() {
        gtk4::style_context_add_provider_for_display(&display, &provider, gtk4::STYLE_PROVIDER_PRIORITY_APPLICATION);
    }
}

fn layer_window(app: &gtk4::Application, namespace: &str, keyboard: KeyboardMode) -> gtk4::ApplicationWindow {
    let win = gtk4::ApplicationWindow::new(app);
    win.set_decorated(false);
    win.init_layer_shell();
    win.set_layer(Layer::Overlay);
    win.set_namespace(Some(namespace));
    win.set_keyboard_mode(keyboard);
    win.set_exclusive_zone(-1);
    win
}

fn hex(color: &str) -> Option<(u8, u8, u8)> {
    let h = color.trim().trim_start_matches('#');
    if h.len() != 6 {
        return None;
    }
    let part = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).ok();
    Some((part(0)?, part(2)?, part(4)?))
}

type Rgb = (u8, u8, u8);

/// Background, text, accent and border from the Omarchy theme, when there is one.
fn theme() -> (Rgb, Rgb, Rgb, Rgb) {
    let (mut bg, mut fg, mut accent, mut border) = ((11, 27, 43), (235, 236, 240), (99, 143, 146), (122, 168, 171));
    let out = std::process::Command::new("omarchy-theme-color").arg("--all").output();
    if let Ok(out) = out {
        let text = String::from_utf8_lossy(&out.stdout).to_string();
        let get = |key: &str| {
            text.lines()
                .filter_map(|l| l.split_once('\t'))
                .find(|(k, _)| k.trim() == key)
                .and_then(|(_, v)| hex(v))
        };
        bg = get("darker_bg").or(get("bg")).unwrap_or(bg);
        fg = get("bright_fg").or(get("fg")).unwrap_or(fg);
        accent = get("bright_cyan").or(get("accent")).unwrap_or(accent);
        border = get("accent").unwrap_or(border);
    }
    (bg, fg, accent, border)
}

/// One toast at a time: a new one ends the one before it.
fn replace_toast() {
    let Some(dir) = std::env::var_os("XDG_RUNTIME_DIR") else { return };
    let file = std::path::Path::new(&dir).join("sankalpa-toast.pid");
    if let Ok(old) = std::fs::read_to_string(&file) {
        if old.trim().parse::<u32>().is_ok_and(|pid| pid != std::process::id()) {
            let _ = std::process::Command::new("kill").arg(old.trim()).status();
        }
    }
    let _ = std::fs::write(&file, std::process::id().to_string());
}

pub fn toast(title: &str, seconds: f64, opacity: f64, text: &str) -> i32 {
    if text.is_empty() {
        return 0;
    }
    replace_toast();
    let (title, text) = (title.to_uppercase(), text.to_string());
    let opacity = opacity.clamp(0.25, 0.85);
    let app = app();
    app.connect_activate(move |app| {
        let ((br, bg, bb), (fr, fg, fb), (ar, ag, ab), (dr, dg, db)) = theme();
        let font = super::font_px(&text);
        style(&format!(
            "window.sankalpa-toast-window {{ background: none; background-color: transparent; }}
             box.sankalpa-card {{ background-color: rgba({br},{bg},{bb},{opacity:.2}); border: 1.5px solid rgba({dr},{dg},{db},0.72);
               border-radius: 26px; padding: 36px 56px 28px 56px; box-shadow: 0 18px 48px rgba(0,0,0,0.35); }}
             label.sankalpa-badge {{ color: rgba({ar},{ag},{ab},0.96); font-size: 13px; font-weight: 700; letter-spacing: 3px;
               text-shadow: 0 1px 6px rgba(0,0,0,0.75); }}
             label.sankalpa-body {{ color: rgba({fr},{fg},{fb},0.98); font-size: {font}px; font-weight: 700;
               text-shadow: 0 2px 14px rgba(0,0,0,0.85); }}
             progressbar.sankalpa-timer trough {{ min-height: 3px; border-radius: 99px; background-color: rgba({fr},{fg},{fb},0.16); }}
             progressbar.sankalpa-timer progress {{ min-height: 3px; border-radius: 99px; background-color: rgba({ar},{ag},{ab},0.90); }}"
        ));
        let win = layer_window(app, "sankalpa-toast", KeyboardMode::None);
        win.add_css_class("sankalpa-toast-window");
        win.set_opacity(0.0);
        let card = gtk4::Box::new(gtk4::Orientation::Vertical, 18);
        card.add_css_class("sankalpa-card");
        card.set_halign(gtk4::Align::Center);
        card.set_valign(gtk4::Align::Center);
        let badge = gtk4::Label::new(Some(&format!("✦  {title}")));
        badge.add_css_class("sankalpa-badge");
        card.append(&badge);
        let body = gtk4::Label::new(Some(&text));
        body.add_css_class("sankalpa-body");
        body.set_wrap(true);
        body.set_wrap_mode(pango::WrapMode::WordChar);
        body.set_justify(gtk4::Justification::Center);
        body.set_max_width_chars(if font <= 34 { 38 } else { 22 });
        card.append(&body);
        let progress = gtk4::ProgressBar::new();
        progress.add_css_class("sankalpa-timer");
        progress.set_fraction(1.0);
        progress.set_margin_top(10);
        card.append(&progress);
        let closing: Rc<Cell<Option<Instant>>> = Rc::new(Cell::new(None));
        let click = gtk4::GestureClick::new();
        click.connect_pressed({
            let closing = closing.clone();
            move |_, _, _, _| closing.set(closing.get().or(Some(Instant::now())))
        });
        card.add_controller(click);
        win.set_child(Some(&card));
        win.present();
        let started = Instant::now();
        let app = app.clone();
        glib::timeout_add_local(Duration::from_millis(16), move || {
            if let Some(since) = closing.get() {
                let fade = 1.0 - since.elapsed().as_secs_f64() / 0.35;
                win.set_opacity(fade.max(0.0));
                if fade <= 0.0 {
                    app.quit();
                    return glib::ControlFlow::Break;
                }
                return glib::ControlFlow::Continue;
            }
            let elapsed = started.elapsed().as_secs_f64();
            win.set_opacity((elapsed / 0.18).min(1.0));
            progress.set_fraction((1.0 - elapsed / seconds).max(0.0));
            if elapsed >= seconds {
                closing.set(Some(Instant::now()));
            }
            glib::ControlFlow::Continue
        });
    });
    i32::from(app.run_with_args::<&str>(&[]).get())
}

/// A question, on top of everything (the brain's Allow / Deny, a tray
/// count's confirmation). Enter allows, Esc denies, and so does no answer
/// in `seconds`. Some(initials typed, maybe "") only when allowed; with an
/// initials field, Allow needs initials that pass the sign-off rule.
pub fn confirm(spec: &ConfirmSpec) -> Option<String> {
    let spec = spec.clone();
    let question = spec.question.clone();
    let seconds = spec.seconds;
    let allowed = Rc::new(Cell::new(false));
    let typed = Rc::new(RefCell::new(String::new()));
    let app = app();
    app.connect_activate({
        let (allowed, typed) = (allowed.clone(), typed.clone());
        move |app| {
            style(
                "window.sankalpa-confirm-window { background: none; background-color: transparent; }
                 box.sankalpa-confirm { background-color: rgba(13,20,31,0.95); border: 2px solid rgb(255,115,13);
                   border-radius: 18px; padding: 28px 36px; box-shadow: 0 18px 48px rgba(0,0,0,0.5); }
                 label.sankalpa-confirm-title { color: rgb(255,115,13); font-size: 14px; font-weight: 700; letter-spacing: 2px; }
                 label.sankalpa-confirm-body { color: #f2f2f2; font-size: 20px; font-weight: 600; }
                 label.sankalpa-confirm-hint { color: rgba(242,242,242,0.7); font-size: 13px; }
                 label.sankalpa-confirm-error { color: rgb(255,191,0); font-size: 14px; font-weight: 600; }
                 entry.sankalpa-confirm-initials { font-size: 20px; min-height: 40px; }",
            );
            let win = layer_window(app, "sankalpa-confirm", KeyboardMode::Exclusive);
            win.add_css_class("sankalpa-confirm-window");
            let card = gtk4::Box::new(gtk4::Orientation::Vertical, 16);
            card.add_css_class("sankalpa-confirm");
            card.set_halign(gtk4::Align::Center);
            card.set_valign(gtk4::Align::Center);
            let title = gtk4::Label::new(Some(&spec.title));
            title.add_css_class("sankalpa-confirm-title");
            card.append(&title);
            let body = gtk4::Label::new(Some(&question));
            body.add_css_class("sankalpa-confirm-body");
            body.set_wrap(true);
            body.set_max_width_chars(if question.len() > 200 { 64 } else { 46 });
            body.set_justify(gtk4::Justification::Center);
            card.append(&body);
            let hint = gtk4::Label::new(None);
            hint.add_css_class("sankalpa-confirm-hint");
            card.append(&hint);
            let typing_hint = gtk4::Label::new(None);
            typing_hint.add_css_class("sankalpa-confirm-hint");
            card.append(&typing_hint);
            // A count's sign-off: the confirming staff's initials.
            let entry = spec.initials.map(|rule| {
                let entry = gtk4::Entry::new();
                entry.add_css_class("sankalpa-confirm-initials");
                entry.set_placeholder_text(Some(match rule {
                    SignOff::Dual => "Two people's initials, e.g. AB/CD",
                    SignOff::Single => "Your initials, e.g. AB",
                    SignOff::Optional => "Initials (optional), e.g. AB/CD",
                }));
                entry.set_max_length(24);
                card.append(&entry);
                (entry, rule)
            });
            let error = gtk4::Label::new(None);
            error.add_css_class("sankalpa-confirm-error");
            card.append(&error);
            let buttons = gtk4::Box::new(gtk4::Orientation::Horizontal, 14);
            buttons.set_halign(gtk4::Align::Center);
            let deny = gtk4::Button::with_label(&format!("{} (Esc)", spec.deny));
            let allow = gtk4::Button::with_label(&format!("{} (Enter)", spec.allow));
            allow.add_css_class("suggested-action");
            buttons.append(&deny);
            buttons.append(&allow);
            card.append(&buttons);
            win.set_child(Some(&card));

            let answer = {
                let (allowed, typed, app, entry, error) = (allowed.clone(), typed.clone(), app.clone(), entry.clone(), error.clone());
                move |yes: bool, how: &str| {
                    if yes {
                        if let Some((entry, rule)) = &entry {
                            match crate::count::parse_initials(&entry.text(), *rule) {
                                Ok(initials) => *typed.borrow_mut() = initials,
                                Err(why) => {
                                    error.set_text(&why);
                                    entry.grab_focus();
                                    return;
                                }
                            }
                        }
                    }
                    // In the listener's journal and the request log: who said what.
                    eprintln!("confirm: {} ({how})", if yes { "allowed" } else { "denied" });
                    allowed.set(yes);
                    app.quit();
                }
            };
            // The dialog holds the keyboard: a button with the focus would
            // be pressed by a space typed for some other window.
            allow.set_focusable(false);
            deny.set_focusable(false);
            allow.connect_clicked({
                let answer = answer.clone();
                move |_| answer(true, "Allow clicked")
            });
            deny.connect_clicked({
                let answer = answer.clone();
                move |_| answer(false, "Deny clicked")
            });
            let keys = gtk4::EventControllerKey::new();
            // Only Enter and Esc answer. The dialog takes the keyboard while
            // the user may be typing somewhere else: letters answer nothing
            // (the "n" of a sentence once denied a request), and Enter does
            // not count until a moment after the dialog appeared and after
            // the last other key.
            let quiet_since = Rc::new(Cell::new(Instant::now()));
            keys.connect_key_pressed({
                let (answer, quiet_since, typing) = (answer.clone(), quiet_since.clone(), typing_hint.clone());
                move |_, key, _, _| {
                    match key {
                        gdk::Key::Return | gdk::Key::KP_Enter => {
                            if quiet_since.get().elapsed() >= Duration::from_millis(1500) {
                                answer(true, "Enter");
                            }
                        }
                        gdk::Key::Escape => answer(false, "Esc"),
                        _ => {
                            quiet_since.set(Instant::now());
                            typing.set_text("Your typing is landing here: press Enter to allow, Esc to deny");
                        }
                    }
                    glib::Propagation::Stop
                }
            });
            win.add_controller(keys);
            if let Some((entry, _)) = &entry {
                // Enter in the initials field answers too, after the same short wait.
                let (answer, quiet_since) = (answer.clone(), quiet_since.clone());
                entry.connect_activate(move |_| {
                    if quiet_since.get().elapsed() >= Duration::from_millis(1500) {
                        answer(true, "Enter");
                    }
                });
            }
            win.present();
            if let Some((entry, _)) = &entry {
                entry.grab_focus();
            }
            let started = Instant::now();
            glib::timeout_add_local(Duration::from_millis(200), move || {
                let left = seconds - started.elapsed().as_secs_f64();
                if left <= 0.0 {
                    answer(false, "no answer in time");
                    return glib::ControlFlow::Break;
                }
                hint.set_text(&format!("Denied by itself in {} s", left.ceil() as i64));
                glib::ControlFlow::Continue
            });
        }
    });
    app.run_with_args::<&str>(&[]);
    let initials = typed.borrow().clone();
    allowed.get().then_some(initials)
}

struct Ink {
    /// (when drawn, drawing): fades after `ttl`.
    shapes: Vec<(Instant, Drawing)>,
    tracks: Vec<TrackBox>,
    hud: Option<Hud>,
    tracks_at: Instant,
    input_open: bool,
    origin: (f64, f64),
    width: f64,
}

fn stroke(cr: &cairo::Context, alpha: f64, width: f64) {
    cr.set_line_join(cairo::LineJoin::Round);
    cr.set_line_cap(cairo::LineCap::Round);
    // A dark edge under the orange line, so it shows on any background.
    cr.set_source_rgba(0.0, 0.0, 0.0, 0.55 * alpha);
    cr.set_line_width(width + 3.0);
    let _ = cr.stroke_preserve();
    cr.set_source_rgba(INK.0, INK.1, INK.2, alpha);
    cr.set_line_width(width);
    let _ = cr.stroke();
}

fn draw_label(cr: &cairo::Context, x: f64, y: f64, text: &str, alpha: f64, screen_width: f64) {
    let layout = pangocairo::functions::create_layout(cr);
    layout.set_font_description(Some(&pango::FontDescription::from_string("Sans Bold 13")));
    layout.set_text(text);
    let (tw, th) = layout.pixel_size();
    let (tw, th, pad) = (tw as f64, th as f64, 8.0);
    let mut bx = x + 22.0;
    // Near the right or top edge the label goes where it is still on screen.
    if screen_width > 0.0 && bx + tw + 2.0 * pad > screen_width {
        bx = x - 22.0 - tw - 2.0 * pad;
    }
    let by = (y - th / 2.0 - pad).max(2.0);
    cr.rectangle(bx, by, tw + 2.0 * pad, th + 2.0 * pad);
    cr.set_source_rgba(0.05, 0.08, 0.12, 0.88 * alpha);
    let _ = cr.fill_preserve();
    cr.set_source_rgba(INK.0, INK.1, INK.2, alpha);
    cr.set_line_width(2.0);
    let _ = cr.stroke();
    cr.move_to(bx + pad, by + pad);
    cr.set_source_rgba(1.0, 1.0, 1.0, alpha);
    pangocairo::functions::show_layout(cr, &layout);
}

fn draw_shapes(cr: &cairo::Context, ink: &Ink, ttl: f64) {
    let (ox, oy) = ink.origin;
    for (at, drawing) in &ink.shapes {
        let age = at.elapsed().as_secs_f64();
        // Fade in fast, out over the last second.
        let alpha = (age / 0.15).min(ttl - age).clamp(0.0, 1.0);
        match drawing {
            Drawing::Rect { x, y, w, h } => {
                cr.rectangle(x - ox, y - oy, *w, *h);
                stroke(cr, alpha, 4.0);
            }
            Drawing::Circle { x, y, r } => {
                cr.new_sub_path();
                cr.arc(x - ox, y - oy, r.max(4.0), 0.0, std::f64::consts::TAU);
                stroke(cr, alpha, 4.0);
            }
            Drawing::Arrow { x1, y1, x2, y2 } => {
                let (x1, y1, x2, y2) = (x1 - ox, y1 - oy, x2 - ox, y2 - oy);
                let angle = (y2 - y1).atan2(x2 - x1);
                cr.move_to(x1, y1);
                cr.line_to(x2, y2);
                for side in [-1.0, 1.0] {
                    cr.move_to(x2, y2);
                    cr.line_to(x2 - 22.0 * (angle + side * 0.45).cos(), y2 - 22.0 * (angle + side * 0.45).sin());
                }
                stroke(cr, alpha, 5.0);
            }
            Drawing::Point { x, y, label } => {
                let (x, y) = (x - ox, y - oy);
                cr.new_sub_path();
                cr.arc(x, y, 9.0, 0.0, std::f64::consts::TAU);
                stroke(cr, alpha, 4.0);
                cr.arc(x, y, 3.0, 0.0, std::f64::consts::TAU);
                cr.set_source_rgba(INK.0, INK.1, INK.2, alpha);
                let _ = cr.fill();
                if !label.is_empty() {
                    draw_label(cr, x, y, label, alpha, ink.width);
                }
            }
            Drawing::Clear | Drawing::Tracks(..) => {}
        }
    }
}

const TAG_H: i32 = 22;

/// One frame widget and one name tag for each tracked box. Moving a widget
/// repaints only it; and the tag sits above the frame, never over the
/// thing, which the tracker itself is looking at.
/// The missing instruments' panel, top right: each one's thumbnail from the
/// pre-op tray picture (a ghost of what to look for) and its name.
fn place_missing(fixed: &gtk4::Fixed, panel: &gtk4::Box, shown: &mut Vec<Ghost>, ink: &Ink, width: f64) {
    let missing = ink.hud.as_ref().map(|h| h.missing.clone()).unwrap_or_default();
    if missing != *shown {
        while let Some(child) = panel.first_child() {
            panel.remove(&child);
        }
        if !missing.is_empty() {
            let head = gtk4::Label::new(Some("MISSING vs PRE-OP"));
            head.add_css_class("missing-head");
            panel.append(&head);
        }
        for g in &missing {
            if !g.thumb.is_empty() && std::path::Path::new(&g.thumb).is_file() {
                let picture = gtk4::Picture::for_filename(&g.thumb);
                picture.set_can_shrink(true);
                picture.set_content_fit(gtk4::ContentFit::Contain);
                picture.set_size_request(220, 110);
                picture.add_css_class("ghost");
                panel.append(&picture);
            }
            let name = gtk4::Label::new(Some(&format!("{} × {}", g.n, g.name)));
            name.add_css_class("missing-name");
            panel.append(&name);
        }
        *shown = missing;
    }
    panel.set_visible(!shown.is_empty());
    fixed.move_(panel, (width - 280.0).max(0.0), 24.0);
}

fn place_tracks(fixed: &gtk4::Fixed, frames: &mut Vec<(gtk4::Box, gtk4::Label)>, hud: &gtk4::Label, ink: &Ink) {
    // The tally, top left: what is counted, and whether hands are in the tray.
    match &ink.hud {
        Some(h) => {
            let text = h.text();
            if hud.text() != text {
                hud.set_text(&text);
            }
            for (class, on) in [("hud-clear", h.tray_clear == Some(true)), ("hud-hands", h.tray_clear == Some(false))] {
                if on {
                    hud.add_css_class(class);
                } else {
                    hud.remove_css_class(class);
                }
            }
            hud.set_visible(true);
        }
        None => hud.set_visible(false),
    }
    while frames.len() > ink.tracks.len() {
        if let Some((frame, tag)) = frames.pop() {
            fixed.remove(&frame);
            fixed.remove(&tag);
        }
    }
    while frames.len() < ink.tracks.len() {
        let frame = gtk4::Box::new(gtk4::Orientation::Horizontal, 0);
        frame.add_css_class("track");
        let tag = gtk4::Label::new(None);
        tag.add_css_class("track-tag");
        fixed.put(&frame, 0.0, 0.0);
        fixed.put(&tag, 0.0, 0.0);
        frames.push((frame, tag));
    }
    for ((frame, tag), b) in frames.iter().zip(&ink.tracks) {
        let (x, y) = ((b.x - ink.origin.0).round(), (b.y - ink.origin.1).round());
        let h = (b.h.round() as i32).max(8);
        frame.set_size_request((b.w.round() as i32).max(8), h);
        fixed.move_(frame, x, y);
        // Amber when the name needs checking; faded when the box is only kept
        // for looks; during a count, the colour of its role.
        let role = |r: &str| b.role == r;
        for (class, on) in [
            ("verify", b.verify && b.role.is_empty()),
            ("stale", !b.fresh),
            ("role-matched", role("matched")),
            ("role-extra", role("extra")),
            ("role-unverified", role("unverified")),
            ("role-overlap", role("overlap")),
        ] {
            for widget in [frame.upcast_ref::<gtk4::Widget>(), tag.upcast_ref()] {
                if on {
                    widget.add_css_class(class);
                } else {
                    widget.remove_css_class(class);
                }
            }
        }
        let text = b.tag();
        tag.set_visible(!text.is_empty());
        if tag.text() != text {
            tag.set_text(&text);
        }
        let above = y - f64::from(TAG_H) - 6.0;
        fixed.move_(tag, x, if above >= 0.0 { above } else { y + f64::from(h) + 6.0 });
    }
}

/// The count's box colours (super::role_rgb), as CSS classes.
fn role_css() -> String {
    ["matched", "extra", "unverified", "overlap"]
        .iter()
        .filter_map(|r| role_rgb(r).map(|(red, g, b)| (r, red, g, b)))
        .map(|(r, red, g, b)| {
            format!(
                "\n .track.role-{r} {{ border-color: rgb({red},{g},{b}); }} .track-tag.role-{r} {{ background-color: rgb({red},{g},{b}); }}"
            )
        })
        .collect()
}

/// The drawing overlay: JSON drawings on standard input, one per line,
/// shown over everything; the pointer and the keyboard go straight through.
/// It ends when nothing is left to show and its input has closed.
pub fn overlay(ttl: f64, demo: bool) -> i32 {
    let (lines, incoming) = std::sync::mpsc::channel::<Option<String>>();
    if !demo {
        std::thread::spawn(move || {
            for line in std::io::stdin().lock().lines().map_while(Result::ok) {
                if lines.send(Some(line)).is_err() {
                    return;
                }
            }
            let _ = lines.send(None);
        });
    }
    let incoming = Rc::new(incoming);
    let app = app();
    app.connect_activate(move |app| {
        style(&(String::from(
            "window.sankalpa-overlay { background: none; background-color: transparent; }
             .track { border: 3px solid rgb(255,115,13); border-radius: 3px;
               box-shadow: 0 0 0 1px rgba(0,0,0,0.55), inset 0 0 0 1px rgba(0,0,0,0.55); }
             .track-tag { background-color: rgb(255,115,13); color: #0d0d0d; font: bold 11pt Sans; padding: 1px 6px; }
             .track.verify { border-color: rgb(255,191,0); }
             .track-tag.verify { background-color: rgb(255,191,0); }
             .track.stale, .track-tag.stale { opacity: 0.35; }
             .tracker-hud { background-color: rgba(13,18,26,0.88); color: #f2f2f2; font: bold 14pt Sans;
               padding: 6px 14px; border: 2px solid rgb(255,115,13); border-radius: 6px; letter-spacing: 1px; }
             .tracker-hud.hud-clear { border-color: rgb(60,200,90); }
             .tracker-hud.hud-hands { border-color: rgb(255,191,0); }
             .missing-panel { background-color: rgba(13,18,26,0.92); border: 2px solid rgb(230,40,40); border-radius: 6px; padding: 10px; }
             .missing-head { color: rgb(230,40,40); font: bold 13pt Sans; letter-spacing: 1px; }
             .missing-name { color: #f2f2f2; font: bold 12pt Sans; margin-bottom: 6px; }
             .ghost { opacity: 0.7; border: 1px solid rgb(230,40,40); }",
        ) + &role_css()));
        let win = layer_window(app, "sankalpa-overlay", KeyboardMode::None);
        win.add_css_class("sankalpa-overlay");
        for edge in [Edge::Top, Edge::Bottom, Edge::Left, Edge::Right] {
            win.set_anchor(edge, true);
        }
        let ink = Rc::new(RefCell::new(Ink {
            shapes: Vec::new(),
            tracks: Vec::new(),
            hud: None,
            tracks_at: Instant::now(),
            input_open: !demo,
            origin: (0.0, 0.0),
            width: 0.0,
        }));
        let area = gtk4::DrawingArea::new();
        area.set_draw_func({
            let ink = ink.clone();
            move |_, cr, width, _| {
                let mut ink = ink.borrow_mut();
                ink.width = f64::from(width);
                draw_shapes(cr, &ink, ttl);
            }
        });
        let fixed = gtk4::Fixed::new();
        fixed.set_can_target(false);
        let stack = gtk4::Overlay::new();
        stack.set_child(Some(&area));
        stack.add_overlay(&fixed);
        win.set_child(Some(&stack));
        win.connect_realize({
            let ink = ink.clone();
            move |win| {
                let Some(surface) = win.surface() else { return };
                // Nothing of the overlay takes the pointer: clicks go through.
                surface.set_input_region(Some(&cairo::Region::create()));
                let ink = ink.clone();
                surface.connect_enter_monitor(move |_, monitor| {
                    let g = monitor.geometry();
                    ink.borrow_mut().origin = (f64::from(g.x()), f64::from(g.y()));
                });
            }
        });
        win.present();

        let started = Instant::now();
        let mut frames: Vec<(gtk4::Box, gtk4::Label)> = Vec::new();
        let hud = gtk4::Label::new(None);
        hud.add_css_class("tracker-hud");
        hud.set_visible(false);
        fixed.put(&hud, 24.0, 24.0);
        let panel = gtk4::Box::new(gtk4::Orientation::Vertical, 4);
        panel.add_css_class("missing-panel");
        panel.set_visible(false);
        fixed.put(&panel, 24.0, 24.0);
        let mut shown: Vec<Ghost> = Vec::new();
        let mut demo_shown = false;
        let mut had_shapes = false;
        let (app, incoming) = (app.clone(), incoming.clone());
        glib::timeout_add_local(Duration::from_millis(33), move || {
            let mut ink = ink.borrow_mut();
            let mut moved = false;
            if demo && !demo_shown && started.elapsed().as_millis() > 150 {
                demo_shown = true;
                let (w, h) = (f64::from(area.width().max(1)), f64::from(area.height().max(1)));
                let (ox, oy) = ink.origin;
                let now = Instant::now();
                ink.shapes.extend([
                    (now, Drawing::Rect { x: ox + w * 0.30, y: oy + h * 0.30, w: w * 0.20, h: h * 0.18 }),
                    (now, Drawing::Circle { x: ox + w * 0.68, y: oy + h * 0.38, r: 70.0 }),
                    (now, Drawing::Arrow { x1: ox + w * 0.35, y1: oy + h * 0.70, x2: ox + w * 0.62, y2: oy + h * 0.52 }),
                    (now, Drawing::Point { x: ox + w * 0.50, y: oy + h * 0.80, label: "Sankalpa overlay".into() }),
                ]);
            }
            while let Ok(message) = incoming.try_recv() {
                let Some(line) = message else {
                    ink.input_open = false;
                    continue;
                };
                match Drawing::parse(&line) {
                    Some(Drawing::Tracks(boxes, tally)) => {
                        ink.tracks = boxes;
                        ink.hud = tally;
                        ink.tracks_at = Instant::now();
                        moved = true;
                    }
                    Some(Drawing::Clear) => ink.shapes.clear(),
                    Some(drawing) => ink.shapes.push((Instant::now(), drawing)),
                    None => {}
                }
            }
            ink.shapes.retain(|(at, _)| at.elapsed().as_secs_f64() < ttl);
            if (!ink.tracks.is_empty() || ink.hud.is_some()) && ink.tracks_at.elapsed().as_secs_f64() > TRACKS_STALE_S {
                ink.tracks.clear();
                ink.hud = None;
                moved = true;
            }
            if moved {
                place_tracks(&fixed, &mut frames, &hud, &ink);
                place_missing(&fixed, &panel, &mut shown, &ink, f64::from(area.width()));
            }
            // Fading drawings repaint every tick; tracking boxes are widgets
            // and cost nothing while they stand still.
            if !ink.shapes.is_empty() || had_shapes {
                area.queue_draw();
            }
            had_shapes = !ink.shapes.is_empty();
            let waiting_for_demo = demo && !demo_shown;
            if ink.shapes.is_empty() && ink.tracks.is_empty() && ink.hud.is_none() && !ink.input_open && !waiting_for_demo {
                app.quit();
                return glib::ControlFlow::Break;
            }
            glib::ControlFlow::Continue
        });
    });
    i32::from(app.run_with_args::<&str>(&[]).get())
}
