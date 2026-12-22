//! Sankalpa: a voice wake word, drive mode, on-screen drawing and live
//! tracking on top of Freefall.

mod cli;
mod config;
mod count;
mod enroll;
mod focus;
mod gui;
mod history;
mod instruments;
mod listen;
mod mic;
mod paths;
mod proc;
mod run;
mod sound;
mod stt;
mod text;
mod track;
mod vad;
mod vision;
#[cfg(windows)]
mod win;

const USAGE: &str = "usage: sankalpa <command>
  listen                                       the wake-word listener
  run --mode dry-run|guide|drive --text TEXT   one request, start to end
  session [--mode M]                           a prompt for typed requests
  task [--mode M] TEXT                         one typed request, then room for a follow-up
  ask [--mode M]                               the menu's input box, then the request
  history [--json]                             the last five requests
  toggle-listener | edit-config                switch the listener on or off; open its settings
  share-picker                                 Hyprland's screen-share picker (grants Freefall the screen)
  track [--source SRC] NAME... | --stop | --clear-focus | --status | --quit
                                               boxes that follow what you name (SRC: a camera, stream or video file)
  vision TEXT... | --status | --start | --stop | --clear-focus
                                               query integrated object-detection webcam bridge
  enroll --name NAME [--alias A,B] [--expected N] [--kit KIT]
                                               teach an instrument by showing it to the camera
  count --phase pre|post | --recount | --fix N | --show [ID] | --list
                                               pre- / post-op tray counts, confirmed by a person (an aid
                                               beside the mandatory manual count, never instead of it)
  route TEXT                                   where a spoken request would go
  toast [--title T] [--duration S] [--opacity O] TEXT   show an answer
  confirm [--title T] [--initials optional|single|dual] QUESTION SECONDS
                                               ask Allow / Deny; exit status 0 is allow (initials on stdout)
  speak TEXT                                   speak TEXT aloud with Sankalpa's female voice
  overlay [--demo]                             draw JSON drawings from standard input";

fn main() {
    // Hyprland's portal takes a picker program without arguments:
    // bin/freefall-share-picker is a link to this program.
    let called_as = std::env::args().next().unwrap_or_default();
    if std::path::Path::new(&called_as).file_stem().is_some_and(|name| name == "freefall-share-picker") {
        let rest: Vec<String> = std::env::args().skip(1).collect();
        std::process::exit(cli::share_picker(&rest));
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    if matches!(args.first().map(String::as_str), Some("run" | "listen" | "session" | "task" | "ask")) {
        cli::load_keys(); // a service does not see what the shell exports
    }
    let code = match args.first().map(String::as_str) {
        Some("run") => run::main(&args[1..]),
        Some("listen") => listen::main(&args[1..]),
        Some("history") => cli::history_page(args.iter().any(|a| a == "--json")),
        Some(command @ ("session" | "task" | "ask")) => {
            let cfg = config::Config::load();
            let mut rest = &args[1..];
            let mut mode = if cfg.freefall_mode.is_empty() { "dry-run".to_string() } else { cfg.freefall_mode.clone() };
            if let [flag, value, more @ ..] = rest {
                if flag == "--mode" {
                    mode = value.clone();
                    rest = more;
                }
            }
            match command {
                "session" => cli::session(&cfg, &mode),
                "task" => cli::task(&cfg, &mode, rest.join(" ").trim()),
                _ => cli::ask(&mode),
            }
        }
        Some("toggle-listener") => cli::toggle_listener(&config::Config::load()),
        Some("edit-config") => cli::edit_config(),
        Some("share-picker") => cli::share_picker(&args[1..]),
        Some("track") => track::main(&args[1..]),
        Some("vision") => vision::main(&args[1..]),
        Some("enroll") => enroll::main(&args[1..]),
        Some("count") => count::main(&args[1..]),
        Some("route") => {
            let cfg = config::Config::load();
            let raw = args[1..].join(" ");
            let rules = text::Rules::new(&cfg);
            let said = rules.wake_command(&raw).filter(|s| !s.is_empty()).unwrap_or(raw);
            let registry = instruments::Registry::load();
            match vision::decide(&said, &registry, &vision::Running::now()) {
                vision::Target::Tracker(request) => {
                    let message = request.message_with(&registry);
                    match message.get("instruments") {
                        Some(ids) => println!("track {request:?} -> instruments {ids}"),
                        None if matches!(request, track::Request::Correct(..)) => println!("track {request:?} -> {}", message["instrument"]),
                        None => println!("track {request:?}"),
                    }
                }
                vision::Target::Vision(request) => println!("vision {request:?}"),
                vision::Target::Freefall => println!("{}", rules.mode(&cfg, &said)),
            }
            0
        }
        Some("toast") => {
            let cfg = config::Config::load();
            let (title, seconds, opacity, text) =
                gui::toast_args(&args[1..], &cfg.title(), cfg.toast_duration_s, cfg.toast_opacity);
            gui::toast(&title, seconds, opacity, &text)
        }
        Some("speak") => {
            let cfg = config::Config::load();
            let text = args[1..].join(" ");
            if text.trim().is_empty() {
                eprintln!("usage: sankalpa speak TEXT");
                2
            } else {
                sound::speak(&cfg, &text);
                sound::flush_speech(std::time::Duration::from_secs(15));
                0
            }
        }
        Some("confirm") => match gui::confirm_args(&args[1..]) {
            Ok(spec) => {
                eprintln!("confirm: asking {:?} for {:.0} s", spec.question, spec.seconds);
                match gui::confirm(&spec) {
                    // Initials typed in the dialog, for the caller (`sankalpa count`).
                    Some(initials) => {
                        println!("{initials}");
                        0
                    }
                    None => 1,
                }
            }
            Err(error) => {
                eprintln!("confirm: {error}");
                1
            }
        },
        Some("overlay") => {
            let ttl = config::Config::load().overlay_duration_s.max(2.0);
            gui::overlay(ttl, args.iter().any(|a| a == "--demo"))
        }
        Some("-h" | "--help") => {
            println!("{USAGE}");
            0
        }
        _ => {
            eprintln!("{USAGE}");
            2
        }
    };
    std::process::exit(code);
}
