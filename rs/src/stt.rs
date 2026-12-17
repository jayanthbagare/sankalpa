//! Speech to text on this computer: whisper.cpp (through whisper-rs) with a
//! ggml model in `models/`, downloaded the first time.

use std::path::PathBuf;

use crate::paths;

const MODEL_URL: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main";

pub fn model_path(name: &str) -> PathBuf {
    paths::project_dir().join("models").join(format!("ggml-{name}.bin"))
}

/// The model file, fetched with curl when it is not there yet.
pub fn ensure_model(name: &str) -> Result<PathBuf, String> {
    let path = model_path(name);
    if path.is_file() {
        return Ok(path);
    }
    let dir = path.parent().unwrap_or(&path).to_path_buf();
    std::fs::create_dir_all(&dir).map_err(|err| format!("{}: {err}", dir.display()))?;
    let part = path.with_extension("bin.part");
    let url = format!("{MODEL_URL}/ggml-{name}.bin");
    eprintln!("downloading the speech model {url} ...");
    let done = std::process::Command::new("curl")
        .args(["--fail", "--location", "--silent", "--show-error", "--output"])
        .arg(&part)
        .arg(&url)
        .status()
        .map_err(|err| format!("curl did not start: {err}"))?;
    if !done.success() {
        let _ = std::fs::remove_file(&part);
        return Err(format!("could not download {url}"));
    }
    std::fs::rename(&part, &path).map_err(|err| format!("{}: {err}", path.display()))?;
    Ok(path)
}

#[cfg(feature = "stt")]
pub struct Speech {
    ctx: whisper_rs::WhisperContext,
    threads: i32,
    language: String,
}

#[cfg(feature = "stt")]
impl Speech {
    pub fn load(model: &str, threads: i32, language: &str) -> Result<Speech, String> {
        let path = ensure_model(model)?;
        whisper_rs::install_logging_hooks(); // whisper.cpp's own chatter stays out of the log
        let ctx = whisper_rs::WhisperContext::new_with_params(
            &path,
            whisper_rs::WhisperContextParameters::default(),
        )
        .map_err(|err| format!("{}: {err}", path.display()))?;
        Ok(Speech { ctx, threads: threads.max(1), language: language.to_string() })
    }

    /// The words in `pcm` (16 kHz mono). `prompt` biases it toward the wake
    /// word; a segment that is more likely silence than `no_speech` is left
    /// out, so that the prompt is not "heard" in noise.
    pub fn transcribe(&self, pcm: &[i16], prompt: &str, no_speech: f32) -> Result<String, String> {
        if pcm.len() < crate::vad::RATE / 4 {
            return Ok(String::new());
        }
        // The encoder looks at 30 s (1500 steps of 20 ms) whatever the
        // length; a short utterance needs only its own, which is 2-3x faster.
        let steps = (pcm.len() * 50 / crate::vad::RATE + 96).clamp(384, 1500) as i32;
        let mut audio: Vec<f32> = pcm.iter().map(|s| f32::from(*s) / 32768.0).collect();
        // whisper.cpp wants a little over a second.
        audio.resize(audio.len().max(crate::vad::RATE * 11 / 10), 0.0);
        let mut params = whisper_rs::FullParams::new(whisper_rs::SamplingStrategy::Greedy { best_of: 1 });
        params.set_n_threads(self.threads);
        params.set_language((!self.language.is_empty()).then_some(self.language.as_str()));
        params.set_no_context(true);
        params.set_audio_ctx(steps);
        params.set_temperature(0.0);
        params.set_temperature_inc(0.0);
        params.set_no_speech_thold(no_speech);
        params.set_suppress_blank(true);
        params.set_suppress_nst(true);
        params.set_initial_prompt(prompt);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        let mut state = self.ctx.create_state().map_err(|err| err.to_string())?;
        state.full(params, &audio).map_err(|err| err.to_string())?;
        let mut words = Vec::new();
        for segment in state.as_iter() {
            if segment.no_speech_probability() > no_speech {
                continue;
            }
            let text = segment.to_str_lossy().map_err(|err| err.to_string())?.trim().to_string();
            // whisper.cpp writes silence and noise as "[BLANK_AUDIO]", "(music)".
            let noise = (text.starts_with('[') && text.ends_with(']')) || (text.starts_with('(') && text.ends_with(')'));
            if !text.is_empty() && !noise {
                words.push(text);
            }
        }
        Ok(words.join(" "))
    }
}
