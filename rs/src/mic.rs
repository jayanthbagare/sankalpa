//! The microphone as 30 ms frames of 16 kHz mono samples.

use crate::vad::FRAME_SAMPLES;

pub trait Mic: Send {
    /// The next frame; false when the stream has ended.
    fn frame(&mut self, into: &mut [i16; FRAME_SAMPLES]) -> bool;
    fn close(&mut self);
}

/// Mix `channels` interleaved channels down to one and bring `rate` to
/// 16 kHz by linear interpolation; `phase` carries over between calls.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn to_16k_mono(samples: &[f32], channels: usize, rate: u32, phase: &mut f64, last: &mut f32, out: &mut Vec<i16>) {
    let step = f64::from(rate) / 16000.0;
    let channels = channels.max(1);
    for chunk in samples.chunks_exact(channels) {
        let now = chunk.iter().sum::<f32>() / channels as f32;
        // `phase` is where the next output sample falls, in input samples,
        // counted from `last` (0) to `now` (1).
        while *phase < 1.0 {
            let v = f64::from(*last) + (f64::from(now) - f64::from(*last)) * *phase;
            out.push((v * 32767.0).clamp(-32768.0, 32767.0) as i16);
            *phase += step;
        }
        *phase -= 1.0;
        *last = now;
    }
}

#[cfg(not(windows))]
pub fn open() -> Result<(Box<dyn Mic>, String), String> {
    use std::io::Read;
    use std::process::{Child, Command, Stdio};

    struct Recorder(Child);
    impl Mic for Recorder {
        fn frame(&mut self, into: &mut [i16; FRAME_SAMPLES]) -> bool {
            let mut bytes = [0u8; FRAME_SAMPLES * 2];
            let Some(out) = self.0.stdout.as_mut() else { return false };
            if out.read_exact(&mut bytes).is_err() {
                return false;
            }
            for (sample, pair) in into.iter_mut().zip(bytes.chunks_exact(2)) {
                *sample = i16::from_le_bytes([pair[0], pair[1]]);
            }
            true
        }
        fn close(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let recorders: [&[&str]; 2] = [
        &["pw-record", "--raw", "--format", "s16", "--rate", "16000", "--channels", "1", "--latency", "50ms", "-"],
        &["parec", "--format=s16le", "--rate=16000", "--channels=1", "--latency-msec=50"],
    ];
    for cmd in recorders {
        let child = Command::new(cmd[0]).args(&cmd[1..]).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn();
        if let Ok(child) = child {
            return Ok((Box::new(Recorder(child)), cmd.join(" ")));
        }
    }
    Err("neither pw-record nor parec is on PATH".into())
}

#[cfg(windows)]
fn device_label(device: &cpal::Device) -> String {
    use cpal::traits::DeviceTrait;
    device
        .description()
        .map(|d| d.name().to_string())
        .unwrap_or_else(|_| "unknown microphone".into())
}

#[cfg(windows)]
pub fn open() -> Result<(Box<dyn Mic>, String), String> {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError};
    use std::time::Duration;

    struct Input {
        samples: Receiver<Vec<i16>>,
        left: Vec<i16>,
        // The stream lives on its own thread (it is not Send); signalling
        // or dropping this ends that thread and the stream with it.
        stop: Option<std::sync::mpsc::Sender<()>>,
    }
    impl Mic for Input {
        fn frame(&mut self, into: &mut [i16; FRAME_SAMPLES]) -> bool {
            while self.left.len() < FRAME_SAMPLES {
                match self.samples.recv_timeout(Duration::from_secs(5)) {
                    Ok(more) => self.left.extend(more),
                    Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => return false,
                }
            }
            into.copy_from_slice(&self.left[..FRAME_SAMPLES]);
            self.left.drain(..FRAME_SAMPLES);
            true
        }
        fn close(&mut self) {
            if let Some(tx) = self.stop.take() {
                let _ = tx.send(());
            }
        }
    }
    impl Drop for Input {
        fn drop(&mut self) {
            self.close();
        }
    }

    let (tx, rx) = sync_channel::<Vec<i16>>(128);
    let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
    let err_tx = stop_tx.clone();
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<String, String>>();
    std::thread::spawn(move || {
        let built = (|| -> Result<(cpal::Stream, String, String), String> {
            let device = cpal::default_host().default_input_device().ok_or("no microphone found")?;
            let label = device_label(&device);
            let config = device.default_input_config().map_err(|e| e.to_string())?;
            let (channels, rate) = (config.channels() as usize, config.sample_rate());
            let name = format!("{label} ({rate} Hz, {channels} channel(s))");
            let (mut phase, mut last) = (0.0f64, 0.0f32);
            let mut send = move |samples: &[f32]| {
                let mut out = Vec::with_capacity(samples.len() / channels.max(1) / 2);
                to_16k_mono(samples, channels, rate, &mut phase, &mut last, &mut out);
                let _ = tx.try_send(out); // the listener is busy: drop, do not grow
            };
            let failed = move |err| {
                eprintln!("microphone: {err}");
                let _ = err_tx.send(());
            };
            let mut i16_scratch = Vec::<f32>::new();
            let stream = match config.sample_format() {
                cpal::SampleFormat::F32 => {
                    device.build_input_stream(config.into(), move |d: &[f32], _: &_| send(d), failed, None)
                }
                cpal::SampleFormat::I16 => device.build_input_stream(
                    config.into(),
                    move |d: &[i16], _: &_| {
                        i16_scratch.clear();
                        i16_scratch.extend(d.iter().map(|s| f32::from(*s) / 32768.0));
                        send(&i16_scratch);
                    },
                    failed,
                    None,
                ),
                other => return Err(format!("the microphone's sample format {other} is not supported")),
            }
            .map_err(|e| e.to_string())?;
            stream.play().map_err(|e| e.to_string())?;
            Ok((stream, name, label))
        })();
        match built {
            Ok((stream, name, initial_label)) => {
                let _ = ready_tx.send(Ok(name));
                loop {
                    match stop_rx.recv_timeout(Duration::from_secs(4)) {
                        Ok(()) | Err(RecvTimeoutError::Disconnected) => break,
                        Err(RecvTimeoutError::Timeout) => {
                            let changed = cpal::default_host()
                                .default_input_device()
                                .map(|d| device_label(&d))
                                .is_some_and(|now| now != initial_label);
                            if changed {
                                break;
                            }
                        }
                    }
                }
                drop(stream);
            }
            Err(err) => {
                let _ = ready_tx.send(Err(err));
            }
        }
    });
    let name = ready_rx.recv().map_err(|_| "the microphone thread ended".to_string())??;
    Ok((Box::new(Input { samples: rx, left: Vec::new(), stop: Some(stop_tx) }), name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stereo_48k_becomes_mono_16k() {
        let (mut phase, mut last, mut out) = (0.0, 0.0, Vec::new());
        // One second of a constant 0.5 on both channels, in two calls.
        let half: Vec<f32> = vec![0.5; 48000];
        to_16k_mono(&half, 2, 48000, &mut phase, &mut last, &mut out);
        to_16k_mono(&half, 2, 48000, &mut phase, &mut last, &mut out);
        assert!((out.len() as i64 - 16000).abs() <= 1, "{}", out.len());
        assert!(out[100..].iter().all(|s| (*s - 16383).abs() <= 1));
        // 16 kHz mono passes through sample for sample.
        let (mut phase, mut last, mut out) = (0.0, 0.0, Vec::new());
        to_16k_mono(&[0.0, 0.25, -0.25, 1.0], 1, 16000, &mut phase, &mut last, &mut out);
        assert_eq!(out.len(), 4);
    }
}
