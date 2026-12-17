//! Small Windows calls used outside the windows Sankalpa draws.

use windows_sys::Win32::Media::Audio::{PlaySoundW, SND_MEMORY, SND_NODEFAULT, SND_SYNC};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowTextW};

/// Text as a NUL-terminated UTF-16 string.
pub fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}

/// The title of the window that has the keyboard.
pub fn foreground_title() -> String {
    let mut buf = [0u16; 256];
    // SAFETY: the buffer is ours and its length is passed.
    let n = unsafe { GetWindowTextW(GetForegroundWindow(), buf.as_mut_ptr(), buf.len() as i32) };
    String::from_utf16_lossy(&buf[..n.max(0) as usize])
}

/// Play a WAV held in memory, to its end.
pub fn play_wav(wav: &[u8]) {
    // SAFETY: with SND_MEMORY the first argument is the WAV itself, which
    // outlives the call (SND_SYNC returns when it has played).
    unsafe {
        PlaySoundW(wav.as_ptr().cast(), std::ptr::null_mut(), SND_MEMORY | SND_SYNC | SND_NODEFAULT);
    }
}
