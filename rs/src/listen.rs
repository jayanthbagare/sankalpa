//! `sankalpa listen`: the always-on wake word. The microphone is cut into
//! utterances by loudness, each is transcribed on this computer, and what
//! follows the wake word is sent on: to the tracker, or to Freefall in the
//! mode that fits the request.

#![cfg_attr(not(feature = "stt"), allow(dead_code, unused_imports))]

use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::json;

use crate::config::Config;
use crate::history::{self, Record};
use crate::text::{self, Rules};
use crate::vad::{Tuning, Vad, FRAME_SAMPLES, RATE};
use crate::{mic, paths, sound, stt, track, vision};

fn log(message: &str) {
    println!("[{}] {message}", chrono::Local::now().format("%H:%M:%S"));
}

/// A wake that led nowhere, in the request history, for debugging.
fn record_issue(source: &str, request: &str, error: &str, raw: &str) {
    history::save(&Record {
        run_id: format!("{}-listener", chrono::Utc::now().timestamp_millis()),
        timestamp: history::now_iso(),
        source: source.into(),
        raw_transcript: raw.into(),
        request: request.into(),
        mode: "listener".into(),
        headless: true,
        exit_code: Some(1),
        errors: vec![error.into()],
        full_output: error.into(),
        ..Record::default()
    });
}

#[derive(Default)]
struct Timers {
    armed_until: Option<Instant>,
    announced_expired: bool,
    cooldown_until: Option<Instant>,
    ignore_mic_until: Option<Instant>,
}

fn before(deadline: Option<Instant>) -> bool {
    deadline.is_some_and(|d| Instant::now() < d)
}

struct Listener {
    cfg: Mutex<Config>,
    rules: Mutex<Rules>,
    timers: Mutex<Timers>,
}

impl Listener {
    fn cfg(&self) -> Config {
        self.cfg.lock().unwrap().clone()
    }

    fn arm(&self, cfg: &Config) {
        let mut t = self.timers.lock().unwrap();
        let now = Instant::now();
        t.armed_until = Some(now + Duration::from_secs_f64(cfg.armed_timeout_s));
        t.announced_expired = false;
        if cfg.play_chime {
            // The microphone hears the chime: those frames are not speech.
            t.ignore_mic_until = Some(now + Duration::from_millis(380));
        }
    }

    fn disarm(&self, cfg: &Config, cooldown: bool) {
        let mut t = self.timers.lock().unwrap();
        let now = Instant::now();
        t.armed_until = None;
        t.announced_expired = true;
        if cooldown {
            t.cooldown_until = Some(now + Duration::from_secs_f64(cfg.cooldown_s));
            if cfg.play_chime {
                t.ignore_mic_until = Some(now + Duration::from_millis(350));
            }
        }
    }

    /// "Track the pen" / "stop tracking" / enroll / count: runs in the background so listening stays responsive.
    fn dispatch_tracking(&self, cfg: &Config, request: track::Request, registry: crate::instruments::Registry) {
        let cfg = cfg.clone();
        sound::chime(&cfg, false);
        // A tray count runs on its own (a few seconds, then a person confirms
        // it on the workstation).
        if let track::Request::Count(phase) = &request {
            let mut cmd = Command::new(paths::this_program());
            cmd.args(["count", "--voice"]);
            if *phase == crate::count::Phase::Recount {
                cmd.arg("--recount");
            } else {
                cmd.args(["--phase", phase.word()]);
            }
            cmd.stdin(Stdio::null()).stdout(Stdio::null());
            crate::proc::detach(&mut cmd);
            crate::proc::no_window(&mut cmd);
            let result = cmd.spawn();
            log(&format!("tray count {phase:?}: {}", if result.is_ok() { "started" } else { "failed to start" }));
            if let Err(err) = result {
                sound::notify(&cfg, &format!("{} · Count not started", cfg.title()), &err.to_string(), true);
                sound::speak(&cfg, "The count did not start.");
            }
            return;
        }
        std::thread::spawn(move || {
            let started = Instant::now();
            let reply = track::send(&request.message_with(&registry), request.starts_daemon());
            log(&format!("tracker {request:?} -> {reply} ({:.2}s)", started.elapsed().as_secs_f64()));
            let title = cfg.title();
            if reply["ok"].as_bool() != Some(true) {
                let error = reply["error"].as_str().unwrap_or("see state/tracker.log");
                sound::notify(&cfg, &format!("{title} · Tracking failed"), error, true);
                sound::speak(&cfg, "Tracking failed.");
            } else {
                let (heading, body) = tracking_note(&request, &reply);
                sound::notify(&cfg, &format!("{title} · {heading}"), &body, false);
                sound::speak(&cfg, &heading);
            }
        });
    }

    /// Integrated `object-detection/` handler: runs on a background thread so listening never freezes.
    fn dispatch_vision(&self, cfg: &Config, request: vision::Request) {
        let cfg = cfg.clone();
        let title = cfg.title();
        sound::chime(&cfg, false);
        std::thread::spawn(move || {
            let started = Instant::now();
            let needs_boot = matches!(request, vision::Request::Start | vision::Request::Ask(_))
                && !vision::is_bridge_alive();
            if needs_boot {
                sound::notify(&cfg, &format!("{title} · Vision"), "Starting object detection...", false);
                sound::speak(&cfg, "Starting object detection.");
            }
            let reply = vision::dispatch(&request, true);
            log(&format!("vision {request:?} -> {reply} ({:.2}s)", started.elapsed().as_secs_f64()));
            if reply["ok"].as_bool() == Some(true) {
                let answer = reply["answer"].as_str().unwrap_or("Done.");
                sound::notify(&cfg, &format!("{title} · Vision"), answer, false);
                if !matches!(request, vision::Request::Start) || !needs_boot {
                    sound::speak(&cfg, answer);
                } else {
                    sound::speak(&cfg, "Object detection is ready.");
                }
            } else {
                let err = reply["error"].as_str().unwrap_or("Object detection unavailable");
                sound::notify(&cfg, &format!("{title} · Vision error"), err, true);
                sound::speak(&cfg, err);
            }
        });
    }

    fn dispatch(&self, cfg: &Config, said: &str, source: &str, raw: &str) {
        let registry = crate::instruments::Registry::load();
        match vision::decide(said, &registry, &vision::Running::now()) {
            vision::Target::Tracker(request) => return self.dispatch_tracking(cfg, request, registry),
            vision::Target::Vision(request) => return self.dispatch_vision(cfg, request),
            vision::Target::Freefall => {}
        }
        let mode = self.rules.lock().unwrap().mode(cfg, said);
        let title = cfg.title();
        // Drive runs without a terminal too: a window opening over the
        // screen would cover what Sankalpa is about to click.
        let headless = cfg!(windows) || mode == "guide" || mode == "drive";
        log(&format!("dispatching to Freefall (mode={mode}, headless={headless}): {said:?}"));
        let heading = match mode.as_str() {
            "guide" => format!("{title} · Thinking..."),
            "drive" => format!("{title} · Acting (touch the mouse to stop)"),
            _ => format!("Freefall ({title})"),
        };
        sound::notify(cfg, &heading, said, false);
        sound::chime(cfg, false);

        let in_terminal = !headless && cfg.launch_in_terminal;
        let mut cmd = if in_terminal {
            let mut cmd = Command::new("omarchy-launch-tui");
            cmd.args(["--app-id=TUI.float", &format!("--title=Freefall — {title}")]).arg(paths::this_program());
            cmd.args(["task", "--mode", &mode, said]);
            cmd
        } else {
            let mut cmd = Command::new(paths::this_program());
            cmd.args(["run", "--mode", &mode, "--text", said]).env("SANKALPA_HEADLESS", "1");
            cmd.stdin(Stdio::null()).stdout(Stdio::piped());
            crate::proc::no_window(&mut cmd);
            cmd
        };
        cmd.env("SANKALPA_SOURCE", source).env("SANKALPA_RAW_TRANSCRIPT", raw);
        match cmd.spawn() {
            Ok(mut child) if !in_terminal => {
                // Stream Freefall output and speak `say:` lines in Sankalpa's female TTS voice.
                let (cfg, said, mode) = (cfg.clone(), said.to_string(), mode.clone());
                let stdout = child.stdout.take();
                std::thread::spawn(move || {
                    if let Some(out) = stdout {
                        // Read to the end whatever is in it: a closed pipe would stop the run.
                        for line in BufReader::new(out).split(b'\n').map_while(Result::ok) {
                            let line = String::from_utf8_lossy(&line);
                            if let Some(body) = line.trim().strip_prefix("say:") {
                                let spoken = body.trim();
                                if !spoken.is_empty() {
                                    sound::speak(&cfg, spoken);
                                }
                            }
                        }
                    }
                    match child.wait() {
                        Ok(status) if status.success() => {
                            if mode != "guide" {
                                sound::notify(&cfg, "Freefall Done", &said, false);
                            }
                        }
                        _ => sound::notify(&cfg, "Freefall Stopped", &said, false),
                    }
                });
            }
            Ok(_) => {}
            Err(err) => {
                log(&format!("failed to launch Freefall: {err}"));
                sound::notify(cfg, "Freefall launch failed", &err.to_string(), true);
                record_issue(source, said, &format!("Failed to launch Freefall: {err}"), raw);
            }
        }
    }

    #[cfg(feature = "stt")]
    fn heard(&self, speech: &stt::Speech, pcm: &[i16], was_armed: bool) {
        let cfg = self.cfg();
        let (in_cooldown, still_armed) = {
            let t = self.timers.lock().unwrap();
            (before(t.cooldown_until), before(t.armed_until))
        };
        if in_cooldown && !was_armed {
            log("ignored utterance during cooldown");
            return;
        }
        let armed = was_armed || still_armed;
        let seconds = pcm.len() as f64 / RATE as f64;
        let title = cfg.title();
        let prompt = cfg.whisper_prompt_with(&crate::instruments::Registry::load());
        let started = Instant::now();
        let said = match speech.transcribe(pcm, &prompt, if armed { 0.75 } else { 0.6 }) {
            Ok(said) => said,
            Err(err) => {
                log(&format!("transcription error: {err}"));
                if armed {
                    record_issue("voice-armed", "(transcription error)", &format!("Whisper error: {err}"), "");
                }
                return;
            }
        };
        let ms = started.elapsed().as_millis();
        if said.is_empty() {
            if armed {
                log(&format!("armed utterance ({seconds:.1}s audio, {ms}ms) transcribed empty; still listening"));
            }
            return;
        }
        let command = self.rules.lock().unwrap().wake_command(&said);
        if let Some(command) = command {
            log(&format!("heard wake ({ms}ms): {said:?}"));
            if command.is_empty() {
                self.arm(&cfg);
                log(&format!("{title} armed for {:.0}s — awaiting command", cfg.armed_timeout_s));
                sound::chime(&cfg, true);
                sound::notify(&cfg, &format!("{title} — Listening..."), "Speak your request for Freefall", false);
            } else {
                self.disarm(&cfg, true);
                self.dispatch(&cfg, &command, "voice-single", &said);
            }
            return;
        }
        if armed {
            if text::CANCEL_WORDS.contains(&text::normalize(&said).as_str()) {
                self.disarm(&cfg, false);
                log(&format!("disarmed by cancel word: {said:?}"));
                sound::notify(&cfg, &format!("{title} cancelled"), "", false);
                return;
            }
            self.disarm(&cfg, true);
            log(&format!("heard armed command ({ms}ms): {said:?}"));
            self.dispatch(&cfg, &said, "voice-armed", &said);
        } else {
            // Not addressed to Sankalpa: what people in the room say is never written down.
            log(&format!("heard speech without the wake word ({seconds:.1}s audio, {ms}ms)"));
        }
    }
}

/// What a tracker request did, for the notification: (heading, body).
fn tracking_note(request: &track::Request, reply: &serde_json::Value) -> (String, String) {
    let names = |key: &str| {
        reply[key].as_array().map(|a| a.iter().filter_map(|v| v.as_str()).collect::<Vec<_>>().join(", ")).unwrap_or_default()
    };
    match request {
        track::Request::Stop => ("Tracking stopped".into(), String::new()),
        track::Request::ClearFocus => ("Focus cleared".into(), String::new()),
        track::Request::Track(_) => (format!("Tracking {}", names("tracking")), "Say \"stop tracking\" or \"clear focus\" to end".into()),
        track::Request::Enroll(_) => (
            format!("Enrolling {}", reply["enrolling"]["name"].as_str().unwrap_or("an instrument")),
            reply["enrolling"]["message"].as_str().unwrap_or_default().to_string(),
        ),
        track::Request::Correct(n, _) => (format!("#{n} is {}", reply["name"].as_str().unwrap_or("?")), "Learned from this view".into()),
        track::Request::Count(_) => ("Counting the tray".into(), String::new()),
        track::Request::Fix(n) => (format!("#{n} is {}", reply["name"].as_str().unwrap_or("?")), "Confirmed by staff; learned from this view".into()),
        track::Request::Locate(_) => (reply["message"].as_str().unwrap_or("Not found").to_string(), String::new()),
        track::Request::Snapshot => {
            let mut parts: Vec<String> = reply["tally"]
                .as_object()
                .map(|t| t.iter().map(|(k, v)| format!("{v} {k}")).collect())
                .unwrap_or_default();
            if let Some(missing) = reply["missing"].as_object().filter(|m| !m.is_empty()) {
                parts.push(format!("missing: {}", missing.iter().map(|(k, v)| format!("{v} {k}")).collect::<Vec<_>>().join(", ")));
            }
            (format!("{} counted", reply["count"].as_u64().unwrap_or(0)), parts.join(" · "))
        }
    }
}

#[cfg(not(feature = "stt"))]
pub fn main(_args: &[String]) -> i32 {
    let _ = (stt::model_path("base"), FRAME_SAMPLES, RATE);
    eprintln!("this build has no speech to text (built without the `stt` feature)");
    2
}

/// `sankalpa listen --file X.wav` (16 kHz mono, 16 bit): what the listener
/// would hear in a recording and where it would send it. Nothing is run.
#[cfg(feature = "stt")]
fn hear_file(cfg: &Config, path: &str) -> i32 {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) => {
            eprintln!("error: {path}: {err}");
            return 1;
        }
    };
    let data = bytes.windows(4).position(|w| w == b"data").map_or(0, |at| at + 8);
    let pcm: Vec<i16> = bytes[data.min(bytes.len())..].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
    let speech = match stt::Speech::load(&cfg.whisper_model, cfg.cpu_threads, &cfg.language) {
        Ok(speech) => speech,
        Err(err) => {
            eprintln!("error: {err}");
            return 1;
        }
    };
    let registry = crate::instruments::Registry::load();
    let prompt = cfg.whisper_prompt_with(&registry);
    let tuning = Tuning {
        min_rms: cfg.min_rms,
        speech_ratio: cfg.speech_ratio,
        silence_ms: cfg.silence_ms,
        max_utterance_s: cfg.max_utterance_s,
    };
    let rules = Rules::new(cfg);
    let mut vad = Vad::default();
    let mut found = 0;
    // A second of quiet at the end closes the last utterance.
    let quiet = vec![0i16; RATE];
    for (n, frame) in pcm.chunks_exact(FRAME_SAMPLES).chain(quiet.chunks_exact(FRAME_SAMPLES)).enumerate() {
        let Some((utterance, _)) = vad.feed(frame, false, &tuning) else { continue };
        let end = ((n + 1) * FRAME_SAMPLES) as f64 / RATE as f64;
        found += 1;
        let started = Instant::now();
        let said = speech.transcribe(&utterance, &prompt, 0.6).unwrap_or_else(|err| format!("(error: {err})"));
        let goes = match rules.wake_command(&said) {
            None => "no wake word".to_string(),
            Some(command) if command.is_empty() => "wake word alone: armed".to_string(),
            Some(command) => match vision::decide(&command, &registry, &vision::Running::now()) {
                // The message, with the instruments' ids: what was understood.
                vision::Target::Tracker(request) => format!("tracker {}", request.message_with(&registry)),
                vision::Target::Vision(request) => format!("vision {request:?}"),
                vision::Target::Freefall => format!("{} {command:?}", rules.mode(cfg, &command)),
            },
        };
        println!(
            "{end:.1}s: {:.1}s of audio, {}ms: {said:?} -> {goes}",
            utterance.len() as f64 / RATE as f64,
            started.elapsed().as_millis()
        );
    }
    if found == 0 {
        println!("no speech found above the microphone threshold");
    }
    0
}

#[cfg(feature = "stt")]
pub fn main(args: &[String]) -> i32 {
    let cfg = Config::load();
    if let [flag, path] = args {
        if flag == "--file" {
            return hear_file(&cfg, path);
        }
    }
    let listener = Arc::new(Listener {
        rules: Mutex::new(Rules::new(&cfg)),
        cfg: Mutex::new(cfg.clone()),
        timers: Mutex::new(Timers { announced_expired: true, ..Timers::default() }),
    });
    let stop = Arc::new(AtomicBool::new(false));
    let reload = Arc::new(AtomicBool::new(false));
    crate::proc::on_stop({
        let (stop, reload) = (stop.clone(), reload.clone());
        // A hang-up asks for the config to be read again; the rest end it.
        move |why| if why == "closed" { reload.store(true, Ordering::SeqCst) } else { stop.store(true, Ordering::SeqCst) }
    });

    let started = Instant::now();
    log(&format!("loading the speech model {:?} ({} threads)...", cfg.whisper_model, cfg.cpu_threads));
    let speech = match stt::Speech::load(&cfg.whisper_model, cfg.cpu_threads, &cfg.language) {
        Ok(speech) => speech,
        Err(err) => {
            eprintln!("error: {err}");
            return 1;
        }
    };
    log(&format!(
        "model ready in {:.2}s — listening for keyword {:?}",
        started.elapsed().as_secs_f64(),
        cfg.title()
    ));
    // Warm Windows SAPI5 female TTS and tracker models in the background so the first request responds fast.
    sound::warm(&cfg);
    if paths::tracker_python().is_file() {
        std::thread::spawn(|| {
            let _ = track::send(&json!({"cmd": "warm"}), true);
        });
    }

    let (utterances, work) = sync_channel::<(Vec<i16>, bool)>(8);
    let worker = {
        let listener = listener.clone();
        std::thread::spawn(move || {
            for (pcm, was_armed) in work {
                listener.heard(&speech, &pcm, was_armed);
            }
        })
    };
    sound::notify(&cfg, &format!("Freefall listening for “{}”", cfg.title()), &cfg.keyword_meaning, false);

    while !stop.load(Ordering::SeqCst) {
        let (mut input, name) = match mic::open() {
            Ok(opened) => opened,
            Err(err) => {
                log(&format!("mic stream failed: {err}; retrying in 3s"));
                std::thread::sleep(Duration::from_secs(3));
                continue;
            }
        };
        log(&format!("starting microphone stream: {name}"));
        let mut vad = Vad::default();
        let mut frame = [0i16; FRAME_SAMPLES];
        while !stop.load(Ordering::SeqCst) {
            if reload.swap(false, Ordering::SeqCst) {
                let fresh = Config::load();
                *listener.rules.lock().unwrap() = Rules::new(&fresh);
                log(&format!("reloaded config: keyword={:?}, mode={:?}", fresh.keyword, fresh.freefall_mode));
                *listener.cfg.lock().unwrap() = fresh;
            }
            if !input.frame(&mut frame) {
                break;
            }
            let cfg = listener.cfg();
            let (ignoring, armed, expired) = {
                let mut t = listener.timers.lock().unwrap();
                let armed = before(t.armed_until);
                let expired = !armed && !t.announced_expired && !vad.in_speech();
                t.announced_expired |= expired;
                (before(t.ignore_mic_until) || sound::is_speaking(), armed, expired)
            };
            if expired {
                let title = cfg.title();
                log(&format!("{title} armed window expired (no command heard)"));
                sound::notify(&cfg, &format!("{title} timed out"), "No spoken command heard after wake word", false);
                let why = format!(
                    "{title} armed window expired after {:.0}s with no spoken command detected above mic threshold \
                     (noise_floor={:.0}, min_rms={:.0})",
                    cfg.armed_timeout_s, vad.noise_floor, cfg.min_rms
                );
                record_issue("voice-armed", "(no command heard)", &why, "");
            }
            if ignoring {
                vad.ignore();
                continue;
            }
            let tuning = Tuning {
                min_rms: cfg.min_rms,
                speech_ratio: cfg.speech_ratio,
                silence_ms: cfg.silence_ms,
                max_utterance_s: cfg.max_utterance_s,
            };
            if let Some(utterance) = vad.feed(&frame, armed, &tuning) {
                if utterance.1 {
                    // A request was said in the armed window, even if it ran
                    // past its end: that is not "no command heard".
                    listener.timers.lock().unwrap().announced_expired = true;
                }
                match utterances.try_send(utterance) {
                    Ok(()) => {}
                    Err(TrySendError::Full(_)) => log("warning: transcription queue full; dropping an utterance"),
                    Err(TrySendError::Disconnected(_)) => break,
                }
            }
        }
        input.close();
        if !stop.load(Ordering::SeqCst) {
            log("microphone stream ended; reconnecting in 2s...");
            std::thread::sleep(Duration::from_secs(2));
        }
    }
    drop(utterances);
    let _ = worker.join();
    log("listener stopped cleanly");
    0
}
