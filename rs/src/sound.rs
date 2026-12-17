//! Sankalpa's chime (a gentle tone and its fifth) and notifications.

use std::process::{Command, Stdio};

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
}
