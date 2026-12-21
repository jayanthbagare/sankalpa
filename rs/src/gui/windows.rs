//! Win32 windows: layered, on top, never taking the keyboard. The overlay
//! also lets every click through and is left out of screen captures, so the
//! tracker never sees its own boxes.

use std::cell::RefCell;
use std::io::BufRead;
use std::sync::mpsc::{channel, Receiver};
use std::time::Instant;

use windows_sys::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{
    BeginPaint, BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, CreateFontW, CreatePen, CreateSolidBrush, DeleteDC,
    DeleteObject, DrawTextW, Ellipse, EndPaint, FillRect, GetStockObject, InvalidateRect, LineTo, MoveToEx, Rectangle,
    SelectObject, SetBkMode, SetTextColor, DT_CALCRECT, DT_LEFT, DT_NOPREFIX, DT_SINGLELINE, DT_WORDBREAK, HDC, HGDIOBJ,
    NULL_BRUSH, PAINTSTRUCT, PS_SOLID, SRCCOPY, TRANSPARENT,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::HiDpi::{SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetClientRect, GetMessageW, GetSystemMetrics,
    KillTimer, LoadCursorW, PostQuitMessage, RegisterClassW, SetLayeredWindowAttributes, SetTimer,
    SetWindowDisplayAffinity, ShowWindow, TranslateMessage, IDC_ARROW, LWA_ALPHA, LWA_COLORKEY, MSG, SM_CXSCREEN,
    SM_CXVIRTUALSCREEN, SM_CYSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN, SW_SHOWNOACTIVATE,
    WDA_EXCLUDEFROMCAPTURE, WM_DESTROY, WM_ERASEBKGND, WM_LBUTTONDOWN, WM_PAINT, WM_TIMER, WNDCLASSW, WS_EX_LAYERED,
    WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
};

use super::{role_rgb, ConfirmSpec, Drawing, Hud, TrackBox, TRACKS_STALE_S};
use crate::win::wide;

const fn rgb(r: u32, g: u32, b: u32) -> COLORREF {
    r | (g << 8) | (b << 16)
}

/// The colour Windows makes transparent in the overlay.
const KEY: COLORREF = rgb(1, 2, 3);
const INK: COLORREF = rgb(255, 115, 13);
/// A name to check (VERIFY), hands in the tray.
const AMBER_INK: COLORREF = rgb(255, 191, 0);
const DARK: COLORREF = rgb(20, 24, 31);
const LIGHT: COLORREF = rgb(242, 242, 242);
const TIMER: usize = 1;

#[link(name = "user32")]
extern "system" {
    /// Not in the headers, and unchanged since Windows XP: a message box
    /// that answers itself after `milliseconds`.
    fn MessageBoxTimeoutW(hwnd: HWND, text: *const u16, caption: *const u16, kind: u32, language: u16, milliseconds: u32) -> i32;
}

fn dpi_aware() {
    // SAFETY: a process-wide setting with no pointers; it fails harmlessly when already set.
    unsafe {
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
}

/// Yes / No on top of everything; No by itself after `seconds`. 0 only for Yes.
/// The question, as a system message box: Yes allows, No (or no answer in
/// time) denies. Some("") when allowed: this box has no initials field, so
/// a count that needs initials takes them from `sankalpa count --initials`.
pub fn confirm(spec: &ConfirmSpec) -> Option<String> {
    dpi_aware();
    let seconds = spec.seconds;
    if spec.initials.is_some_and(|rule| rule != crate::count::SignOff::Optional) {
        eprintln!("confirm: initials are needed and this dialog has no field: pass --initials to sankalpa count");
        return None;
    }
    let shown: String = spec.question.chars().take(900).collect();
    let text = if spec.title == "SANKALPA WANTS TO" {
        wide(&format!("Sankalpa wants to:\n\n{shown}\n\nAllow it? (No is chosen after {seconds:.0} seconds.)"))
    } else {
        wide(&format!("{shown}\n\nYes: {}. No: {}. (No is chosen after {seconds:.0} seconds.)", spec.allow, spec.deny))
    };
    let caption = wide(&format!("Sankalpa · {}", spec.title));
    // MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2 | MB_SYSTEMMODAL | MB_SETFOREGROUND
    let kind = 0x4 | 0x30 | 0x100 | 0x1000 | 0x10000;
    // SAFETY: both strings are NUL-terminated and live through the call.
    let answer = unsafe {
        MessageBoxTimeoutW(std::ptr::null_mut(), text.as_ptr(), caption.as_ptr(), kind, 0, (seconds * 1000.0) as u32)
    };
    const IDYES: i32 = 6;
    (answer == IDYES).then(String::new)
}

type Proc = unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT;

/// A borderless layered window on top of the others that never takes focus.
unsafe fn window(class: &str, proc: Proc, extra_style: u32, rect: (i32, i32, i32, i32)) -> HWND {
    let instance = GetModuleHandleW(std::ptr::null());
    let name = wide(class);
    let class = WNDCLASSW {
        style: 0,
        lpfnWndProc: Some(proc),
        cbClsExtra: 0,
        cbWndExtra: 0,
        hInstance: instance,
        hIcon: std::ptr::null_mut(),
        hCursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW),
        hbrBackground: std::ptr::null_mut(),
        lpszMenuName: std::ptr::null(),
        lpszClassName: name.as_ptr(),
    };
    RegisterClassW(&class);
    CreateWindowExW(
        WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | extra_style,
        name.as_ptr(),
        name.as_ptr(),
        WS_POPUP,
        rect.0,
        rect.1,
        rect.2,
        rect.3,
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        instance,
        std::ptr::null(),
    )
}

unsafe fn pump() -> i32 {
    let mut msg: MSG = std::mem::zeroed();
    while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    msg.wParam as i32
}

unsafe fn font(px: i32, bold: bool) -> HGDIOBJ {
    let face = wide("Segoe UI");
    CreateFontW(-px, 0, 0, 0, if bold { 700 } else { 400 }, 0, 0, 0, 0, 0, 0, 5, 0, face.as_ptr()) as HGDIOBJ
}

/// Paint through a memory picture, so that nothing flickers.
unsafe fn paint(hwnd: HWND, draw: impl FnOnce(HDC, &RECT)) {
    let mut ps: PAINTSTRUCT = std::mem::zeroed();
    let screen = BeginPaint(hwnd, &mut ps);
    let mut rect: RECT = std::mem::zeroed();
    GetClientRect(hwnd, &mut rect);
    let memory = CreateCompatibleDC(screen);
    let bitmap = CreateCompatibleBitmap(screen, rect.right, rect.bottom);
    let old = SelectObject(memory, bitmap as HGDIOBJ);
    draw(memory, &rect);
    BitBlt(screen, 0, 0, rect.right, rect.bottom, memory, 0, 0, SRCCOPY);
    SelectObject(memory, old);
    DeleteObject(bitmap as HGDIOBJ);
    DeleteDC(memory);
    EndPaint(hwnd, &ps);
}

unsafe fn fill(dc: HDC, rect: &RECT, colour: COLORREF) {
    let brush = CreateSolidBrush(colour);
    FillRect(dc, rect, brush);
    DeleteObject(brush as HGDIOBJ);
}

/// Text on a filled tag with its top-left corner at (x, y); returns its size.
unsafe fn tag(dc: HDC, x: i32, y: i32, text: &str, px: i32, back: COLORREF, front: COLORREF) -> (i32, i32) {
    let face = font(px, true);
    let old = SelectObject(dc, face);
    let mut words = wide(text);
    let mut size = RECT { left: 0, top: 0, right: 0, bottom: 0 };
    DrawTextW(dc, words.as_mut_ptr(), -1, &mut size, DT_CALCRECT | DT_SINGLELINE | DT_NOPREFIX);
    let (w, h) = (size.right + 12, size.bottom + 6);
    fill(dc, &RECT { left: x, top: y, right: x + w, bottom: y + h }, back);
    SetBkMode(dc, TRANSPARENT as i32);
    SetTextColor(dc, front);
    let mut at = RECT { left: x + 6, top: y + 3, right: x + w, bottom: y + h };
    DrawTextW(dc, words.as_mut_ptr(), -1, &mut at, DT_SINGLELINE | DT_NOPREFIX);
    SelectObject(dc, old);
    DeleteObject(face);
    (w, h)
}

// ------------------------------------------------------------------ toast

struct Toast {
    title: String,
    text: String,
    until: Instant,
}

thread_local! {
    static TOAST: RefCell<Option<Toast>> = const { RefCell::new(None) };
    static OVERLAY: RefCell<Option<Overlay>> = const { RefCell::new(None) };
}

const TOAST_W: i32 = 560;
const TOAST_PAD: i32 = 22;

unsafe fn toast_text(dc: HDC, toast: &Toast, top: i32, measure: bool) -> i32 {
    let body = font(20, false);
    let old = SelectObject(dc, body);
    let mut words = wide(&toast.text);
    let mut rect = RECT { left: TOAST_PAD, top, right: TOAST_W - TOAST_PAD, bottom: top };
    let how = DT_WORDBREAK | DT_NOPREFIX | DT_LEFT | if measure { DT_CALCRECT } else { 0 };
    if !measure {
        rect.bottom = 10_000;
    }
    SetBkMode(dc, TRANSPARENT as i32);
    SetTextColor(dc, LIGHT);
    DrawTextW(dc, words.as_mut_ptr(), -1, &mut rect, how);
    SelectObject(dc, old);
    DeleteObject(body);
    rect.bottom
}

unsafe extern "system" fn toast_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        WM_ERASEBKGND => 1,
        WM_PAINT => {
            paint(hwnd, |dc, rect| {
                fill(dc, rect, DARK);
                TOAST.with_borrow(|toast| {
                    if let Some(toast) = toast {
                        let title = font(15, true);
                        let old = SelectObject(dc, title);
                        SetBkMode(dc, TRANSPARENT as i32);
                        SetTextColor(dc, INK);
                        let mut words = wide(&toast.title.to_uppercase());
                        let mut at = RECT { left: TOAST_PAD, top: 16, right: rect.right, bottom: 40 };
                        DrawTextW(dc, words.as_mut_ptr(), -1, &mut at, DT_SINGLELINE | DT_NOPREFIX);
                        SelectObject(dc, old);
                        DeleteObject(title);
                        toast_text(dc, toast, 44, false);
                    }
                });
            });
            0
        }
        WM_TIMER => {
            if TOAST.with_borrow(|t| t.as_ref().is_none_or(|t| Instant::now() >= t.until)) {
                DestroyWindow(hwnd);
            }
            0
        }
        WM_LBUTTONDOWN => {
            DestroyWindow(hwnd);
            0
        }
        WM_DESTROY => {
            KillTimer(hwnd, TIMER);
            PostQuitMessage(0);
            0
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

/// The answer in a dark card at the bottom right, for `seconds`; a click
/// closes it.
pub fn toast(title: &str, seconds: f64, opacity: f64, text: &str) -> i32 {
    if text.is_empty() {
        return 0;
    }
    dpi_aware();
    let shown: String = text.chars().take(900).collect();
    let toast = Toast {
        title: title.to_string(),
        text: shown,
        until: Instant::now() + std::time::Duration::from_secs_f64(seconds.max(1.5)),
    };
    // SAFETY: Win32 calls on this thread's own window; every pointer passed
    // is to a value that lives through its call.
    unsafe {
        // Measure the text for the card's height.
        let measure = CreateCompatibleDC(std::ptr::null_mut());
        let height = toast_text(measure, &toast, 44, true) + TOAST_PAD;
        DeleteDC(measure);
        TOAST.set(Some(toast));
        let (sw, sh) = (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN));
        let hwnd = window("SankalpaToast", toast_proc, 0, (sw - TOAST_W - 28, sh - height - 80, TOAST_W, height));
        if hwnd.is_null() {
            return 1;
        }
        let alpha = ((opacity + 0.3).clamp(0.3, 1.0) * 255.0) as u8;
        SetLayeredWindowAttributes(hwnd, 0, alpha, LWA_ALPHA);
        ShowWindow(hwnd, SW_SHOWNOACTIVATE);
        SetTimer(hwnd, TIMER, 100, None);
        pump()
    }
}

// ------------------------------------------------------------------ overlay

struct Overlay {
    lines: Receiver<Option<String>>,
    shapes: Vec<(Instant, Drawing)>,
    tracks: Vec<TrackBox>,
    hud: Option<Hud>,
    tracks_at: Instant,
    input_open: bool,
    origin: (i32, i32),
    ttl: f64,
}

unsafe fn outline(dc: HDC, width: i32, draw: impl FnOnce()) {
    outline_in(dc, width, INK, draw);
}

unsafe fn outline_in(dc: HDC, width: i32, color: COLORREF, draw: impl FnOnce()) {
    let pen = CreatePen(PS_SOLID, width, color);
    let old_pen = SelectObject(dc, pen as HGDIOBJ);
    let old_brush = SelectObject(dc, GetStockObject(NULL_BRUSH));
    draw();
    SelectObject(dc, old_brush);
    SelectObject(dc, old_pen);
    DeleteObject(pen as HGDIOBJ);
}

unsafe fn draw_overlay(dc: HDC, rect: &RECT, overlay: &Overlay) {
    fill(dc, rect, KEY);
    let (ox, oy) = overlay.origin;
    let at = |x: f64, y: f64| ((x.round() as i32) - ox, (y.round() as i32) - oy);
    for (_, drawing) in &overlay.shapes {
        match drawing {
            Drawing::Rect { x, y, w, h } => {
                let ((l, t), (r, b)) = (at(*x, *y), at(x + w, y + h));
                outline(dc, 4, || {
                    Rectangle(dc, l, t, r, b);
                });
            }
            Drawing::Circle { x, y, r } => {
                let radius = r.max(4.0);
                let ((l, t), (rr, b)) = (at(x - radius, y - radius), at(x + radius, y + radius));
                outline(dc, 4, || {
                    Ellipse(dc, l, t, rr, b);
                });
            }
            Drawing::Arrow { x1, y1, x2, y2 } => {
                let ((ax, ay), (bx, by)) = (at(*x1, *y1), at(*x2, *y2));
                let angle = f64::from(by - ay).atan2(f64::from(bx - ax));
                outline(dc, 5, || {
                    MoveToEx(dc, ax, ay, std::ptr::null_mut());
                    LineTo(dc, bx, by);
                    for side in [-1.0, 1.0] {
                        MoveToEx(dc, bx, by, std::ptr::null_mut());
                        let (hx, hy) = (22.0 * (angle + side * 0.45).cos(), 22.0 * (angle + side * 0.45).sin());
                        LineTo(dc, bx - hx.round() as i32, by - hy.round() as i32);
                    }
                });
            }
            Drawing::Point { x, y, label } => {
                let (px, py) = at(*x, *y);
                outline(dc, 4, || {
                    Ellipse(dc, px - 9, py - 9, px + 9, py + 9);
                    Ellipse(dc, px - 2, py - 2, px + 2, py + 2);
                });
                if !label.is_empty() {
                    tag(dc, px + 22, (py - 14).max(2), label, 18, INK, rgb(13, 13, 13));
                }
            }
            Drawing::Clear | Drawing::Tracks(..) => {}
        }
    }
    for b in &overlay.tracks {
        let ((l, t), (r, bottom)) = (at(b.x, b.y), at(b.x + b.w, b.y + b.h));
        // During a count, the colour of the box's role; else amber when it needs checking.
        let color = match role_rgb(&b.role) {
            Some((red, g, bl)) => rgb(u32::from(red), u32::from(g), u32::from(bl)),
            None if b.verify => AMBER_INK,
            None => INK,
        };
        outline_in(dc, 3, color, || {
            Rectangle(dc, l, t, r, bottom);
        });
        let text = b.tag();
        if !text.is_empty() {
            // Above the box, never over the thing itself.
            let y = if t - 28 >= 0 { t - 28 } else { bottom + 6 };
            tag(dc, l, y, &text, 16, color, rgb(13, 13, 13));
        }
    }
    if let Some(hud) = &overlay.hud {
        let edge = match hud.tray_clear {
            Some(true) => rgb(60, 200, 90),
            Some(false) => AMBER_INK,
            None => INK,
        };
        // One tag a line: the tally, then a count's state, a notice, what is missing.
        let mut y = 24;
        for (k, line) in hud.text().lines().enumerate() {
            let (_, h) = tag(dc, 24, y, line, if k == 0 { 20 } else { 17 }, if k == 0 { edge } else { LIGHT }, rgb(13, 13, 13));
            y += h.max(24) + 6;
        }
    }
}

/// Take in new lines and let old drawings go. Returns (repaint, finished).
fn overlay_tick(overlay: &mut Overlay) -> (bool, bool) {
    let mut dirty = false;
    while let Ok(message) = overlay.lines.try_recv() {
        let Some(line) = message else {
            overlay.input_open = false;
            continue;
        };
        match Drawing::parse(&line) {
            Some(Drawing::Tracks(boxes, hud)) => {
                overlay.tracks = boxes;
                overlay.hud = hud;
                overlay.tracks_at = Instant::now();
            }
            Some(Drawing::Clear) => overlay.shapes.clear(),
            Some(drawing) => overlay.shapes.push((Instant::now(), drawing)),
            None => continue,
        }
        dirty = true;
    }
    let before = overlay.shapes.len();
    let ttl = overlay.ttl;
    overlay.shapes.retain(|(at, _)| at.elapsed().as_secs_f64() < ttl);
    dirty |= overlay.shapes.len() != before;
    if (!overlay.tracks.is_empty() || overlay.hud.is_some()) && overlay.tracks_at.elapsed().as_secs_f64() > TRACKS_STALE_S {
        overlay.tracks.clear();
        overlay.hud = None;
        dirty = true;
    }
    (dirty, overlay.shapes.is_empty() && overlay.tracks.is_empty() && overlay.hud.is_none() && !overlay.input_open)
}

unsafe extern "system" fn overlay_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        WM_ERASEBKGND => 1,
        WM_PAINT => {
            paint(hwnd, |dc, rect| {
                OVERLAY.with_borrow(|overlay| {
                    if let Some(overlay) = overlay {
                        draw_overlay(dc, rect, overlay);
                    }
                });
            });
            0
        }
        WM_TIMER => {
            let (dirty, finished) = OVERLAY.with_borrow_mut(|o| o.as_mut().map(overlay_tick).unwrap_or((false, true)));
            if finished {
                DestroyWindow(hwnd);
            } else if dirty {
                InvalidateRect(hwnd, std::ptr::null(), 0);
            }
            0
        }
        WM_DESTROY => {
            KillTimer(hwnd, TIMER);
            PostQuitMessage(0);
            0
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

/// The drawing overlay over the whole desktop: JSON drawings on standard
/// input, one per line. It ends when nothing is left to show and its input
/// has closed.
pub fn overlay(ttl: f64, demo: bool) -> i32 {
    dpi_aware();
    let (sender, lines) = channel::<Option<String>>();
    // SAFETY: Win32 calls on this thread's own window; see `toast`.
    unsafe {
        let origin = (GetSystemMetrics(SM_XVIRTUALSCREEN), GetSystemMetrics(SM_YVIRTUALSCREEN));
        let (w, h) = (GetSystemMetrics(SM_CXVIRTUALSCREEN), GetSystemMetrics(SM_CYVIRTUALSCREEN));
        if demo {
            let (fx, fy, fw, fh) = (f64::from(origin.0), f64::from(origin.1), f64::from(w), f64::from(h));
            for line in [
                format!(r#"{{"shape":"rect","x":{},"y":{},"w":{},"h":{}}}"#, fx + fw * 0.3, fy + fh * 0.3, fw * 0.2, fh * 0.18),
                format!(r#"{{"shape":"circle","x":{},"y":{},"r":70}}"#, fx + fw * 0.68, fy + fh * 0.38),
                format!(r#"{{"shape":"arrow","x1":{},"y1":{},"x2":{},"y2":{}}}"#, fx + fw * 0.35, fy + fh * 0.7, fx + fw * 0.62, fy + fh * 0.52),
                format!(r#"{{"shape":"point","x":{},"y":{},"label":"Sankalpa overlay"}}"#, fx + fw * 0.5, fy + fh * 0.8),
            ] {
                let _ = sender.send(Some(line));
            }
            let _ = sender.send(None);
        } else {
            std::thread::spawn(move || {
                for line in std::io::stdin().lock().lines().map_while(Result::ok) {
                    if sender.send(Some(line)).is_err() {
                        return;
                    }
                }
                let _ = sender.send(None);
            });
        }
        OVERLAY.set(Some(Overlay {
            lines,
            shapes: Vec::new(),
            tracks: Vec::new(),
            hud: None,
            tracks_at: Instant::now(),
            input_open: true,
            origin,
            ttl,
        }));
        let hwnd = window("SankalpaOverlay", overlay_proc, WS_EX_TRANSPARENT, (origin.0, origin.1, w, h));
        if hwnd.is_null() {
            return 1;
        }
        SetLayeredWindowAttributes(hwnd, KEY, 255, LWA_COLORKEY);
        SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE);
        ShowWindow(hwnd, SW_SHOWNOACTIVATE);
        SetTimer(hwnd, TIMER, 33, None);
        pump()
    }
}
