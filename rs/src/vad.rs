//! Cutting the microphone stream into utterances by loudness: speech starts
//! after a few loud frames in a row, and ends after a stretch of quiet (or
//! at the longest allowed length). The noise floor follows the room.

use std::collections::VecDeque;

pub const RATE: usize = 16000;
pub const FRAME_MS: usize = 30;
pub const FRAME_SAMPLES: usize = RATE * FRAME_MS / 1000;

#[derive(Debug, Clone, Copy)]
pub struct Tuning {
    pub min_rms: f64,
    pub speech_ratio: f64,
    pub silence_ms: u64,
    pub max_utterance_s: f64,
}

pub struct Vad {
    pre_roll: VecDeque<Vec<i16>>, // 480 ms before the onset is kept
    pub noise_floor: f64,
    in_speech: bool,
    started_armed: bool,
    onset: usize,
    silence: usize,
    speech: Vec<i16>,
}

impl Default for Vad {
    fn default() -> Self {
        Vad {
            pre_roll: VecDeque::with_capacity(16),
            noise_floor: 120.0,
            in_speech: false,
            started_armed: false,
            onset: 0,
            silence: 0,
            speech: Vec::new(),
        }
    }
}

pub fn rms(frame: &[i16]) -> f64 {
    if frame.is_empty() {
        return 0.0;
    }
    (frame.iter().map(|s| f64::from(*s) * f64::from(*s)).sum::<f64>() / frame.len() as f64).sqrt()
}

impl Vad {
    pub fn in_speech(&self) -> bool {
        self.in_speech
    }

    /// Frames to forget: the microphone is hearing Sankalpa's own chime or voice.
    pub fn ignore(&mut self) {
        self.pre_roll.clear();
        self.onset = 0;
        self.silence = 0;
        self.in_speech = false;
        self.started_armed = false;
        self.speech.clear();
    }

    /// One 30 ms frame. Returns a finished utterance and whether it began
    /// while Sankalpa was armed (waiting for a request after the wake word).
    pub fn feed(&mut self, frame: &[i16], armed: bool, t: &Tuning) -> Option<(Vec<i16>, bool)> {
        let level = rms(frame);
        // Slightly more sensitive while waiting for a request.
        let min_rms = t.min_rms * if armed { 0.72 } else { 1.0 };
        let ratio = t.speech_ratio * if armed { 0.85 } else { 1.0 };
        let threshold = min_rms.max(self.noise_floor * ratio);
        let onset_needed = if armed { 3 } else { 4 };
        let silence_limit = ((t.silence_ms as usize) / FRAME_MS).max(1);
        let max_frames = ((t.max_utterance_s * 1000.0) as usize / FRAME_MS).max(10);

        if !self.in_speech {
            if self.pre_roll.len() == 16 {
                self.pre_roll.pop_front();
            }
            self.pre_roll.push_back(frame.to_vec());
            if level >= threshold {
                self.onset += 1;
                if self.onset >= onset_needed {
                    self.in_speech = true;
                    self.started_armed = armed;
                    self.silence = 0;
                    self.speech.clear();
                    for f in self.pre_roll.drain(..) {
                        self.speech.extend(f);
                    }
                }
            } else {
                self.onset = 0;
                // Cap upward adaptation below `min_rms` so soft speech or brief spikes never
                // create a feedback loop that raises `threshold` out of reach.
                let cap = (min_rms * 0.75).max(1.0);
                if level < self.noise_floor {
                    self.noise_floor = 0.96 * self.noise_floor + 0.04 * level;
                } else {
                    self.noise_floor = (0.99 * self.noise_floor + 0.01 * level.min(cap)).min(cap);
                }
            }
            return None;
        }
        self.speech.extend_from_slice(frame);
        if level < threshold * 0.72 {
            self.silence += 1;
        } else {
            self.silence = 0;
        }
        if self.silence >= silence_limit || self.speech.len() / FRAME_SAMPLES >= max_frames {
            let was_armed = self.started_armed;
            self.in_speech = false;
            self.started_armed = false;
            self.onset = 0;
            self.silence = 0;
            return Some((std::mem::take(&mut self.speech), was_armed));
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: Tuning = Tuning { min_rms: 350.0, speech_ratio: 2.6, silence_ms: 300, max_utterance_s: 2.0 };

    fn frame(level: i16) -> Vec<i16> {
        (0..FRAME_SAMPLES).map(|i| if i % 2 == 0 { level } else { -level }).collect()
    }

    #[test]
    fn speech_is_cut_out_with_its_lead_in() {
        let mut vad = Vad::default();
        for _ in 0..20 {
            assert!(vad.feed(&frame(50), false, &T).is_none());
        }
        // Three loud frames are not yet speech; the fourth is.
        for _ in 0..3 {
            assert!(vad.feed(&frame(2000), false, &T).is_none() && !vad.in_speech());
        }
        assert!(vad.feed(&frame(2000), false, &T).is_none() && vad.in_speech());
        for _ in 0..10 {
            assert!(vad.feed(&frame(2000), false, &T).is_none());
        }
        let mut done = None;
        for _ in 0..10 {
            done = vad.feed(&frame(50), false, &T);
            if done.is_some() {
                break;
            }
        }
        let (audio, armed) = done.expect("ten quiet frames end the utterance");
        assert!(!armed && !vad.in_speech());
        // 16 frames of lead-in (12 quiet + the 4 of the onset), 10 loud, 10 quiet.
        assert_eq!(audio.len(), FRAME_SAMPLES * (16 + 10 + 10));
    }

    #[test]
    fn a_blip_is_not_speech_and_long_speech_is_cut() {
        let mut vad = Vad::default();
        for _ in 0..2 {
            vad.feed(&frame(3000), false, &T);
        }
        vad.feed(&frame(50), false, &T);
        assert!(!vad.in_speech());
        let mut cut = None;
        for _ in 0..200 {
            cut = vad.feed(&frame(3000), true, &T);
            if cut.is_some() {
                break;
            }
        }
        let (audio, armed) = cut.expect("cut at the longest length");
        assert!(armed);
        assert!(audio.len() / FRAME_SAMPLES <= 67, "{}", audio.len() / FRAME_SAMPLES);
    }

    #[test]
    fn loudness() {
        assert_eq!(rms(&[]), 0.0);
        assert_eq!(rms(&[3, -3, 3, -3]), 3.0);
    }

    #[test]
    fn noise_floor_cannot_run_away_on_soft_speech() {
        let mut vad = Vad::default();
        // Repeated moderate frames (below min_rms * 1.5 but above initial noise_floor)
        // must never push threshold so high that normal speech (rms 600) is blocked.
        for _ in 0..400 {
            let _ = vad.feed(&frame(330), false, &T);
        }
        assert!(vad.noise_floor <= T.min_rms * 0.75 + 1e-6, "noise_floor={}", vad.noise_floor);
        for _ in 0..4 {
            let _ = vad.feed(&frame(750), false, &T);
        }
        assert!(vad.in_speech(), "normal speech should still trigger after noise adaptation");
        vad.ignore();
        assert!(!vad.in_speech(), "ignore should clear mid-utterance partial speech");
    }
}
