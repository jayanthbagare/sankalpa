//! Sankalpa's chime (a gentle tone and its fifth) and notifications.

#[cfg(windows)]
use std::io::{BufRead, BufReader, Write};
#[cfg(windows)]
use std::process::{Child, ChildStdin};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[cfg(windows)]
use std::sync::mpsc::Receiver;
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use crate::config::Config;

/// A 16-bit mono WAV of a short two-tone chime.
pub fn chime_wav(freq1: f64, freq2: f64, seconds: f64) -> Vec<u8> {
    let rate = 24000u32;
    let n = (f64::from(rate) * seconds) as usize;
    let mut pcm = Vec::with_capacity(n * 2);
    for i in 0..n {
        let t = i as f64 / f64::from(rate);
        let envelope = (t / 0.015).min(1.0) * (-t * 11.0).exp();
        let tau = std::f64::consts::TAU;
        let sample = 0.20 * (0.7 * (tau * freq1 * t).sin() + 0.3 * (tau * freq2 * t).sin()) * envelope;
        pcm.extend(((sample * 32767.0).clamp(-32768.0, 32767.0) as i16).to_le_bytes());
    }
    let mut wav = Vec::with_capacity(44 + pcm.len());
    wav.extend(b"RIFF");
    wav.extend((36 + pcm.len() as u32).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend(1u16.to_le_bytes()); // PCM
    wav.extend(1u16.to_le_bytes()); // mono
    wav.extend(rate.to_le_bytes());
    wav.extend((rate * 2).to_le_bytes());
    wav.extend(2u16.to_le_bytes());
    wav.extend(16u16.to_le_bytes());
    wav.extend(b"data");
    wav.extend((pcm.len() as u32).to_le_bytes());
    wav.extend(pcm);
    wav
}

/// Play the chime without waiting: `ready` is the higher "listening" one.
pub fn chime(cfg: &Config, ready: bool) {
    if !cfg.play_chime {
        return;
    }
    let wav = if ready { chime_wav(528.0, 792.0, 0.24) } else { chime_wav(660.0, 990.0, 0.20) };
    std::thread::spawn(move || play(&wav));
}

#[cfg(windows)]
fn play(wav: &[u8]) {
    crate::win::play_wav(wav);
}

#[cfg(not(windows))]
fn play(wav: &[u8]) {
    let path = std::env::temp_dir().join(format!("sankalpa-chime-{}-{}.wav", std::process::id(), wav.len()));
    if std::fs::write(&path, wav).is_err() {
        return;
    }
    for player in [&["pw-play"][..], &["paplay"], &["aplay", "-q"]] {
        let done = Command::new(player[0]).args(&player[1..]).arg(&path).stdout(Stdio::null()).stderr(Stdio::null()).status();
        if done.is_ok() {
            break;
        }
    }
    let _ = std::fs::remove_file(&path);
}

/// A desktop notification (Windows: a toast of Sankalpa's own).
pub fn notify(cfg: &Config, title: &str, body: &str, critical: bool) {
    if !cfg.notify {
        return;
    }
    let null = |cmd: &mut Command| {
        cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    };
    if cfg!(windows) {
        let mut cmd = Command::new(crate::paths::this_program());
        cmd.args(["toast", "--title", title, "--duration", "3.5"]).arg(if body.is_empty() { " " } else { body });
        null(&mut cmd);
        crate::proc::no_window(&mut cmd);
        let _ = cmd.spawn();
        return;
    }
    let urgency = if critical { "critical" } else { "normal" };
    let mut omarchy = Command::new("omarchy-notification-send");
    omarchy.args(["-u", urgency, "-t", "3500", title]);
    if !body.is_empty() {
        omarchy.arg(body);
    }
    null(&mut omarchy);
    if omarchy.spawn().is_ok() {
        return;
    }
    let mut plain = Command::new("notify-send");
    plain.args(["-a", "Freefall", "-u", urgency, "-t", "3500", title, body]);
    null(&mut plain);
    let _ = plain.spawn();
}

static SPEAKING: AtomicBool = AtomicBool::new(false);
static PENDING_SPEECH: AtomicUsize = AtomicUsize::new(0);

pub fn clean_speech_text(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// True while Sankalpa's female TTS voice is actively speaking (used to mute echo).
pub fn is_speaking() -> bool {
    SPEAKING.load(Ordering::SeqCst)
}

#[cfg(windows)]
struct WinSpeaker {
    child: Child,
    stdin: ChildStdin,
    acks: Receiver<bool>,
}

#[cfg(windows)]
impl Drop for WinSpeaker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(windows)]
impl WinSpeaker {
    fn spawn(rate: i32) -> Option<Self> {
        let rate = rate.clamp(-10, 10);
        // Keeps one hidden SAPI5 synthesizer resident so every answer speaks immediately in a female voice.
        let script = format!(
            concat!(
                "Add-Type -AssemblyName System.Speech; ",
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; ",
                "$s.Rate = {rate}; ",
                "try {{ $s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::Female) }} catch {{}}; ",
                "while (($line = [Console]::In.ReadLine()) -ne $null) {{ ",
                "  if ($line.Trim().Length -gt 0) {{ ",
                "    try {{ $s.Speak($line) }} catch {{}}; ",
                "    [Console]::Out.WriteLine('DONE'); ",
                "    [Console]::Out.Flush(); ",
                "  }} ",
                "}}; ",
                "$s.Dispose()"
            ),
            rate = rate
        );
        let mut cmd = Command::new("powershell.exe");
        cmd.args(["-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", &script])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        crate::proc::no_window(&mut cmd);
        let mut child = cmd.spawn().ok()?;
        let stdin = child.stdin.take()?;
        let stdout = BufReader::new(child.stdout.take()?);
        let (ack_tx, acks) = sync_channel::<bool>(4);
        std::thread::spawn(move || {
            for line in stdout.lines().map_while(Result::ok) {
                if ack_tx.send(line.trim() == "DONE").is_err() {
                    break;
                }
            }
        });
        Some(WinSpeaker { child, stdin, acks })
    }

    fn say(&mut self, text: &str) -> bool {
        while self.acks.try_recv().is_ok() {}
        if writeln!(self.stdin, "{text}").is_err() || self.stdin.flush().is_err() {
            return false;
        }
        matches!(self.acks.recv_timeout(Duration::from_secs(20)), Ok(true))
    }
}

#[cfg(windows)]
fn speak_loop(rx: std::sync::mpsc::Receiver<(String, i32)>) {
    let mut speaker: Option<WinSpeaker> = None;
    let mut last_rate = i32::MIN;
    for (text, rate) in rx {
        if speaker.is_none() || last_rate != rate {
            speaker = WinSpeaker::spawn(rate);
            last_rate = rate;
        }
        if text.is_empty() {
            continue;
        }
        SPEAKING.store(true, Ordering::SeqCst);
        let ok = speaker.as_mut().is_some_and(|sp| sp.say(&text));
        if !ok {
            speaker = WinSpeaker::spawn(rate);
            if let Some(sp) = speaker.as_mut() {
                let _ = sp.say(&text);
            }
        }
        std::thread::sleep(Duration::from_millis(200));
        if PENDING_SPEECH.fetch_sub(1, Ordering::SeqCst) <= 1 {
            SPEAKING.store(false, Ordering::SeqCst);
        }
    }
}

#[cfg(not(windows))]
fn speak_loop(rx: std::sync::mpsc::Receiver<(String, i32)>) {
    for (text, _rate) in rx {
        SPEAKING.store(true, Ordering::SeqCst);
        for (prog, args) in [
            ("spd-say", vec!["--wait", "-t", "female1", "--", text.as_str()]),
            ("espeak-ng", vec!["-v", "en+f3", "--", text.as_str()]),
            ("espeak", vec!["-v", "en+f3", "--", text.as_str()]),
        ] {
            let mut cmd = Command::new(prog);
            cmd.args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
            if cmd.status().is_ok_and(|s| s.success()) {
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(200));
        if PENDING_SPEECH.fetch_sub(1, Ordering::SeqCst) <= 1 {
            SPEAKING.store(false, Ordering::SeqCst);
        }
    }
}

fn speech_sender() -> &'static SyncSender<(String, i32)> {
    static SENDER: OnceLock<SyncSender<(String, i32)>> = OnceLock::new();
    SENDER.get_or_init(|| {
        let (tx, rx) = sync_channel::<(String, i32)>(8);
        std::thread::spawn(move || speak_loop(rx));
        tx
    })
}

/// Pre-warm the Windows female TTS worker silently so the first answer speaks cleanly without mic mute lag.
pub fn warm(cfg: &Config) {
    if cfg!(windows) && cfg.speak_answers {
        let _ = speech_sender().try_send((String::new(), cfg.speech_rate));
    }
}

/// Speak `text` asynchronously using Sankalpa's female TTS voice when enabled.
pub fn speak(cfg: &Config, text: &str) {
    if !cfg.speak_answers {
        return;
    }
    let clean = clean_speech_text(text);
    if clean.is_empty() {
        return;
    }
    PENDING_SPEECH.fetch_add(1, Ordering::SeqCst);
    if speech_sender().try_send((clean, cfg.speech_rate)).is_err() {
        PENDING_SPEECH.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Wait briefly for queued spoken output before exiting (`sankalpa speak`).
pub fn flush_speech(timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if PENDING_SPEECH.load(Ordering::SeqCst) == 0 && !is_speaking() {
            return;
        }
        std::thread::sleep(Duration::from_millis(40));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_chime_is_a_wav_of_the_right_length() {
        let wav = chime_wav(528.0, 792.0, 0.24);
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(&wav[8..16], b"WAVEfmt ");
        assert_eq!(wav.len(), 44 + 5760 * 2);
        assert_eq!(u32::from_le_bytes(wav[4..8].try_into().unwrap()) as usize, wav.len() - 8);
    }

    #[test]
    fn clean_speech_text_collapses_whitespace() {
        assert_eq!(clean_speech_text("  Hello,\n\t Sankalpa!  "), "Hello, Sankalpa!");
        assert_eq!(clean_speech_text("   \n  "), "");
    }
}
