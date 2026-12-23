# Sankalpa Instrument Recognition — Guide for Clinical Teams

How to teach Sankalpa your instruments, count a tray with it, and control it by voice without touching anything.

Written for perioperative nurses, scrub technicians, sterile processing staff and the person who looks after the
workstation. No programming is needed for daily use. The one-time setup in [Part 2](#part-2--one-time-setup-system-owner)
is for the system owner.

---

## Read this first: safety

> **Sankalpa is an investigational prototype. It is not a cleared or approved medical device.**
>
> - It **does not replace** your facility's surgical count policy. Every count still follows your standard
>   procedure: two people, out loud, at the required times. Use Sankalpa's count only as an extra cross-check.
> - **Never** close, sign off a count, or decide that an item is accounted for because of what Sankalpa shows.
> - Whenever Sankalpa and your manual count disagree, **the manual count wins**. Follow your facility's
>   count-discrepancy procedure (recount, search, imaging, escalation) exactly as you would without Sankalpa.
> - An amber box (**UNVERIFIED** or **VERIFY**) means Sankalpa is unsure. Treat that item as **not identified**.
> - Its accuracy has **not yet been measured** on real surgical instruments in a real operating room. It has only been
>   tested on made-up videos of trays and computer-made voices (Part 12). The default thresholds are starting values. Report every wrong or missed name (see [Reporting problems](#reporting-problems)).
> - Use it only in areas your facility has approved for this trial. Keep patients out of the camera's view.

---

## Contents

1. [What Sankalpa does](#part-1--what-sankalpa-does)
2. [One-time setup (system owner)](#part-2--one-time-setup-system-owner)
3. [Reading the screen](#part-3--reading-the-screen)
4. [Teaching a new instrument (enrollment)](#part-4--teaching-a-new-instrument-enrollment)
5. [Setting up trays (kits)](#part-5--setting-up-trays-kits)
6. [Counting a tray](#part-6--counting-a-tray)
7. [Correcting a wrong name](#part-7--correcting-a-wrong-name)
8. [Voice commands](#part-8--voice-commands)
9. [Troubleshooting](#part-9--troubleshooting)
10. [Care and maintenance](#part-10--care-and-maintenance)
11. [Privacy and data](#part-11--privacy-and-data)
12. [Known limitations](#part-12--known-limitations)
13. [Quick reference card](#quick-reference-card)

---

## Part 1 — What Sankalpa does

A camera looks down at an instrument mat or tray. Sankalpa:

- **Recognises instruments you have taught it.** Teaching one takes about half a minute: you show it to the camera
  3 to 5 times. No photo collections and no special training runs.
- **Counts what is on the mat** and compares the result with the number the tray should hold.
- **Points out an instrument you name.** Say "Sankalpa, track the trocar" and it is boxed in the picture.
- **Checks look-alikes.** For instruments that look almost the same (for example, two kinds of steel forceps), it
  compares the tips, the overall shape and, if a ruler marker is on the mat, the length. When it cannot tell, it says
  **UNVERIFIED** instead of guessing.
- **Knows when hands are in the way.** It only counts when no hand has been in view for a second (**TRAY CLEAR**).
- **Works by voice**, so sterile staff never need to touch a mouse or keyboard.
- **Keeps everything on the workstation.** In camera mode no picture is sent anywhere.

Every voice command starts with the wake word **"Sankalpa"**. Speak it, then the command, in one breath:
*"Sankalpa, count the tray."* You can also say "Sankalpa" alone, wait for the chime, then say the command.

### Who does what

| Role | Typical tasks |
| :--- | :--- |
| **System owner** (biomedical engineering, IT or a trained super-user) | Install the system, mount the camera, set up kits, back up the instrument library, adjust settings |
| **Enrollment lead** (sterile processing technician or scrub tech) | Teach new instruments, set aliases and expected counts, test them |
| **Circulating nurse** | Run counts by voice, read the screen, correct names, call for a manual recount |
| **Scrub person** | Place instruments on the mat, keep hands clear when a count is taken |

---

## Part 2 — One-time setup (system owner)

### 2.1 Equipment

- **A workstation** running Sankalpa (Linux, Omarchy/Hyprland), with a monitor the team can see.
- **A USB or network camera**, mounted **directly above** the mat at a fixed height, pointing straight down. The whole
  mat must be in view. A 1080p webcam is enough.
- **A microphone** within speaking range of the circulating nurse.
- **An enrollment mat:** a plain, matte, single-colour surface that contrasts with steel (dark blue or dark green
  drape material works well). Avoid patterns, shine, and white surfaces under strong light.
- **Optional — a size marker:** a printed ArUco marker (dictionary `DICT_4X4_50`, any ID) taped flat in a corner of the
  mat, so Sankalpa can measure instrument length. Print it at a known size (for example 40 mm square), then measure the
  printed square with a ruler.

### 2.2 Lighting

Glare on polished steel is the most common cause of wrong or uncertain names.

- Use diffuse light. Avoid a single bright spotlight directly above the mat.
- Keep the lighting the same for teaching and for counting. If the room lighting changes a lot, see
  [Care and maintenance](#part-10--care-and-maintenance).
- Do not let the OR light shine straight into the camera.

### 2.3 Settings

All settings are in `config/listener.toml` (open it with `sankalpa edit-config`). For clinical use, set these:

```toml
# Use the camera, not the computer screen: every voice command then goes to the camera.
tracker_source = "/dev/video0"        # your camera; try /dev/video2 if /dev/video0 is wrong

# A count session should outlast a case (the default stops tracking after 5 minutes).
tracker_timeout_s = 14400.0           # 4 hours

# Only if a size marker is on the mat: the printed marker's side, in millimetres.
tracker_aruco_marker_mm = 40.0

# Camera mode never sends pictures anywhere. Also keep this off for the screen mode.
tracker_ask_model = false

# Two people's initials on every count, when your facility uses dual sign-off.
count_signoff = "dual"
```

To find the camera: run `ls /dev/video*`, then try `sankalpa track --source /dev/video0 pen` with a pen in view. A
window called **Sankalpa camera** should open showing the mat. Say "Sankalpa, stop tracking" to close it.

### 2.4 First run

The first time the instrument checker runs, it downloads its picture model (about 85 MB) once. Do this before the
system is used in a room:

```bash
sankalpa track --warm
```

Then teach one instrument as a test (Part 4) and run a count (Part 6).

---

## Part 3 — Reading the screen

In camera mode, the **Sankalpa camera** window shows the live picture with boxes drawn on it and a status bar
(the "HUD") at the top left.

### The status bar

| You see | It means |
| :--- | :--- |
| `5 OBJECTS` | Sankalpa counts 5 items that have stayed steadily in view. A box that flickers for a moment is never counted |
| `TRAY CLEAR` (green edge) | No hand has been in view for at least 1 second. **Only take counts in this state** |
| `HANDS IN FRAME` (amber edge) | A hand is in view, or was a moment ago. Wait |
| `2 UNVERIFIED` | Two items could not be identified with confidence. Check them by eye |
| `1 TO VERIFY` | One item could be either of two names. Check it by eye |
| `LOOKING FOR: Trocar` | You named an instrument and Sankalpa is taking a close look. This takes some seconds |
| `Trocar: 1 in view` | It was found and boxed in blue |
| `Trocar: 1 to check` | It may be the item in the amber box. Check it by eye |
| `Trocar: not seen, and 2 here could not be identified` | Sankalpa did not find it. **It may still be there**: look, starting with the items it could not identify |
| `View 2/4 taken: turn or flip...` | Enrollment is running; this line tells you the next step |

### The boxes

| Box | Meaning |
| :--- | :--- |
| **Orange box, name on an orange tag** | Identified. For an enrolled instrument the tag starts with its **number**, e.g. `#3 Metzenbaum scissors` |
| **Blue double box** | The instrument you asked for by name |
| **Amber box, `UNVERIFIED`** | Sankalpa cannot name this item with confidence. A name with a question mark, e.g. `UNVERIFIED: Adson forceps?`, is only its best guess. **Treat it as unidentified** |
| **Amber box, `VERIFY`** | Two names scored almost the same on this item. Check it by eye |
| `HELD` on the tag | A hand is on this item |
| **Thin, dim outline** | The item has just left view. It is drawn for a moment but **not counted** |

The **number** on a box (`#3`) is how you refer to it by voice, for example when correcting a name (Part 7). Numbers
stay with an item while it stays in view. They are not tray positions.

---

## Part 4 — Teaching a new instrument (enrollment)

**Time:** about 30 seconds per instrument. **Who:** the enrollment lead. **Where:** the enrollment mat, under the camera.

### 4.1 Before you start

- Use a **clean, dry** example of the instrument, in the condition it is normally used.
- Clear the mat. **Only this one instrument** may be on it.
- Decide on:
  - **The name** the team will see, e.g. `Metzenbaum scissors`.
  - **Spoken aliases:** every way people actually say it in your room, e.g. `metz`, `metzenbaum`, `fine scissors`.
    Include short forms and nicknames. These are what Sankalpa listens for.
  - **Expected count:** how many of this instrument the tray should hold, e.g. `2`.
  - **The kit (tray)** it belongs to, e.g. `general_laparotomy` (see Part 5).
  - **Length in mm** (optional, only useful with a size marker), e.g. `180`.

### 4.2 Start the enrollment

At the workstation, type:

```bash
sankalpa enroll --name "Metzenbaum scissors" --alias "metz,metzenbaum,fine scissors" \
    --expected 2 --kit general_laparotomy --length-mm 180
```

Or by voice: **"Sankalpa, enroll new instrument called Metzenbaum scissors."** The voice route sets only the name.
Add aliases, the expected count and the kit afterwards: run the command above with the same name (it updates the record
and re-teaches it), or ask the system owner to edit the library.

The terminal and the camera window then show each step.

### 4.3 Take the views

Sankalpa takes **4 views** (3 to 5 can be set with `--shots`). For each view:

1. **Lay the instrument flat** on the mat, roughly in the middle.
2. **Take your hands completely out of view.** The status bar must read `TRAY CLEAR`.
3. **Wait.** When the instrument holds still for about half a second, Sankalpa takes the view. A message appears:
   *"View 1/4 taken"*.
4. **Change the view:** reach in and **turn it, flip it over, or open or close the jaws slightly**, then take your hands
   away again. Sankalpa waits until a hand has touched it before it takes the next view.

Good views show the instrument the ways it will lie on the tray:

| View | Suggested position |
| :--- | :--- |
| 1 | Flat, jaws closed, tips pointing right |
| 2 | Turned around (tips pointing left or toward you) |
| 3 | Flipped over onto its other side |
| 4 | Jaws or ring handles slightly open |

If the status line says:

| Message | Do this |
| :--- | :--- |
| `Hands out of view…` | Move hands, sleeves and other instruments fully out of the camera's view |
| `2 things seen: leave only the …` | Something else is on the mat (another instrument, a sponge, a pen). Remove it |
| `No instrument seen…` | Move the instrument to the middle of the mat; check the camera is pointing at the mat |
| `No clean outline … yet` | Glare or a busy background. Change the angle of the light, or use a darker, matte mat |
| `Hold still` | Something is moving: the instrument is still rocking, or a shadow is moving |

### 4.4 Saving and testing

After the last view, Sankalpa saves the instrument and starts using it straight away. No restart is needed. The
message reads: *"TEST: put the Metzenbaum scissors among other tools and say 'Sankalpa, track Metzenbaum scissors'"*.

**Always do the test:**

1. Put the new instrument on the mat **together with other instruments**, including any that look similar.
2. Say **"Sankalpa, track the Metzenbaum"** (or one of its aliases).
3. Wait for the close look. Check that the **blue box** sits on **the right instrument**, with **its name**, and not on
   the look-alikes. An amber box means Sankalpa is not sure yet.
4. Move it a little: the box follows. Flip it or move it far: the box goes, and comes back after the next look.
5. Say **"Sankalpa, clear focus"** to finish.

If the box lands on a different instrument, or the new instrument shows `UNVERIFIED` when it is alone and still:
- check the lighting and the mat (Part 2.2), then
- re-teach it: run the same `sankalpa enroll --name "…"` again with views that show it the way it lies on your trays.

You can also teach it from real use with corrections (Part 7).

### 4.5 Tips for look-alike instruments

Instruments that differ mainly in their tips (DeBakey vs. Adson forceps, Kelly vs. Crile clamps) need extra care:

- Teach them **in the same lighting** you count in.
- Make sure the **tips are clearly visible and in focus** in every view; do not let the tips leave the frame.
- Enter the **length** (`--length-mm`) and use a **size marker** when two instruments differ mainly in size
  (e.g. 14 cm vs. 16 cm clamps).
- Test them **side by side** (4.4).
- Expect some `UNVERIFIED` results at first. Each correction (Part 7) makes Sankalpa better at telling them apart.

---

## Part 5 — Setting up trays (kits)

A **kit** is a tray profile: the list of instruments a tray holds and how many of each. Sankalpa starts with two kits,
`demo_utensils` (for practice with kitchen utensils) and `general_laparotomy`. Only the **active kit's** instruments
are recognised, so the right kit must be active before counting.

| Task | Command |
| :--- | :--- |
| See the kits and instruments | `sankalpa enroll --list` |
| Switch the active kit | `sankalpa enroll --use-kit general_laparotomy` |
| Add an instrument to a kit | Enroll it with `--kit <kit>` (Part 4) |
| Track every instrument of the active kit | Say "Sankalpa, track the instruments", or `sankalpa track instruments` |
| Track one kit directly | `sankalpa track --kit general_laparotomy instruments` |

The library lives in `state/instruments/index.json` and can be edited with a text editor by the system owner. For
each instrument you can change `canonical_name`, `spoken_aliases`, `default_tray_count` (the expected count) and
`expected_length_mm`. A new kit is a new entry under `kits`. After editing, run `sankalpa track --reload`. The running
system picks up the change without a restart.

**Always double-check expected counts against your facility's official tray list (count sheet).** Sankalpa's
"missing" figure is only as good as these numbers.

---

## Part 6 — Counting a tray

Use this together with, never instead of, your standard count.

### 6.1 Start

1. Make sure the right kit is active (Part 5).
2. Say **"Sankalpa, track the instruments."** The camera window shows boxes on the instruments it recognises.

### 6.2 Take a count

1. Spread the instruments so they **do not overlap or stack**. Sankalpa sees only what the camera sees. Instruments
   hidden under others, under towels or inside containers are **not counted**.
2. **All hands out of view.** Wait for `TRAY CLEAR`.
3. Wait about **2 seconds**: an item is counted only after it has been steadily in view.
4. Say **"Sankalpa, count the tray."** This quick count uses only the live view, which misses many instruments on a
   full or soiled tray. For a count to compare with your own, use **"lock pre-op count"** (6.5): it looks far more
   closely.
5. Sankalpa checks each instrument and shows a notification, for example:

   > **5 counted** — 2 Metzenbaum scissors · 2 DeBakey forceps · 1 UNVERIFIED · missing: 1 Kocher clamp

### 6.3 Act on the result

| Result | Action |
| :--- | :--- |
| Matches your manual count, nothing UNVERIFIED | Record the count as your procedure requires. Sankalpa's count is a cross-check only |
| Any **UNVERIFIED** | Identify those items by eye. Correct the name if you wish (Part 7). Count them manually |
| **missing** shown | Do your facility's discrepancy procedure. First check for overlapping or hidden instruments, then recount |
| Sankalpa shows **more** than expected | Check for items counted twice (two boxes on one instrument), items from another tray, or non-instruments |
| Sankalpa and the manual count differ in any way | **The manual count wins.** Follow your discrepancy procedure. Report the difference afterwards |

### 6.4 End

Say **"Sankalpa, clear focus"** (or "show all", "reset view", "stop tracking"). The boxes and status bar disappear,
and the camera is switched off.

### 6.5 Pre-op and post-op count sessions

A count session keeps the opening (pre-op) count of a tray and compares every closing (post-op) scan with it. It is an
**assistive count verification aid**. Your mandatory manual counts are still done and recorded as your procedure
requires. Sankalpa never locks or reconciles a count by itself: a person confirms each step at the workstation.

**Opening count**

1. Lay the kit's instruments out, separated, with all hands away. Wait for `TRAY CLEAR`.
2. Say **"Sankalpa, lock pre-op count."** (At the workstation: `sankalpa count --phase pre`.) Sankalpa watches the
   tray for about 2 seconds, takes a close look, checks every instrument, and saves a picture of the tray and of each
   instrument. Without a graphics card this can take up to half a minute.
   - **"Hands detected — clear tray to count"**: nothing was counted. Hands away, then say it again.
   - A **red box "OVERLAPPING TOOLS — PLEASE SEPARATE"**: something looks like several instruments lying on each
     other. Separate them and say **"Sankalpa, recount."** (The workstation can override with
     `--override-overlap` if it really is one instrument; the override is recorded.)
   - An **amber** box is UNVERIFIED. Tap it in the camera window to accept the name it shows, or say
     **"Sankalpa, fix number 3"** (or "correct number 3 to Metzenbaum"). The count updates at once, without
     counting the tray again.
   - **"DIFFERS FROM THE KIT LIST"** (`SHORT` or `OVER`): the scan does not hold what the kit list expects. This matters:
     a tool the camera misses at both counts would otherwise "match" itself. Check the tray and recount. If the kit list
     is wrong, have the system owner correct it (Part 5). If the tray really differs, confirm at the workstation with a
     reason: `sankalpa count --phase pre --note "one Kocher out for repair"`. The note is kept with the sign-off.
   - Optional: give your own count first, at the workstation: `sankalpa count --phase pre --manual 24` (also with
     `--phase post` and `--recount`). A different number blocks the confirmation. It is kept for later recounts until you
     give a new one.
3. When there is nothing red or amber left, a **CONFIRM PRE-OP COUNT** window opens on the workstation, with the count.
   Compare it with your manual count. If they agree, type the initials (two people's, e.g. `AB/CD`, when your
   facility uses dual sign-off) and press **Confirm**. Only now is the session **PRE_LOCKED**.

**Closing count**

1. Lay the returned instruments out the same way. Hands away.
2. Say **"Sankalpa, verify post-op count."** (`sankalpa count --phase post`.) The boxes are coloured:

   | Colour | Meaning |
   | :--- | :--- |
   | Green | Matches an instrument of the pre-op count |
   | Magenta, "EXTRA" | More of this instrument than at pre-op |
   | Amber | UNVERIFIED: name it as above |
   | Red | Overlapping: separate and recount |

   A **MISSING vs PRE-OP** panel shows, for every missing instrument, its own picture from the opening count and where
   on the tray it lay.
3. **Say the missing instrument's name** ("Sankalpa, where is the Kocher?" or "track the Kocher"). If the close look finds
   it, it is boxed in blue, or in amber when unsure. If not, the message reads, for example, *"Kocher clamp: not seen, and
   1 here could not be identified"*, followed by where and when it was last seen, if it was.
4. Found it? Put it on the tray and say **"Sankalpa, recount."** When the scan matches and the manual count agrees,
   confirm in the **CONFIRM POST-OP COUNT** window: the session is **RECONCILED**.
5. Still a **DISCREPANCY**? Follow your facility's discrepancy procedure. The scan cannot be confirmed until it matches,
   or until the workstation confirms it with a note of how the manual count resolved it:
   `sankalpa count --recount --note "Kocher found in the bin, manual count agrees" --initials AB/CD`.

**Afterwards**: `sankalpa count --list` lists sessions; `sankalpa count --show` prints the latest one in full (every
scan, correction, note and sign-off). Sessions and their pictures are kept in `state/counts/`.

---

## Part 7 — Correcting a wrong name

When a box has the wrong name, or says UNVERIFIED for an instrument you can identify:

1. Read the box's **number** on its tag, e.g. `#3`.
2. Make sure the instrument is **still, flat and in view**, with hands away.
3. Say **"Sankalpa, correct number 3 to Metzenbaum."**
   Other ways to say it: "relabel 3 as metz", "number three is a Metzenbaum", "box 3 is the Metzenbaum".
   At the workstation: `sankalpa track --correct 3 metz`.

Sankalpa then names the box as you said. It also **keeps this view** as another example of that instrument, so it
recognises it better next time in your room's light. Only correct when you are sure: a wrong correction teaches it the
wrong thing. If a wrong correction happens, tell the system owner (Part 10.3).

---

## Part 8 — Voice commands

Start every command with **"Sankalpa"**. Speak normally.

**Instrument names** may be said by any alias, in full, or short: "saw blade" for *Stryker saw blade*, "curved retractor"
for *Curved blade retractor*. Common mishearings (Metzenbaum, DeBakey, Kocher, Mixter) are still understood. A short name
that fits two instruments, such as "drill bit" when the kit has two, is not taken for either: say the rest of the name.

| Say | What happens |
| :--- | :--- |
| "Sankalpa, track the instruments" | Recognise and count every instrument of the active kit |
| "Sankalpa, track the Metzenbaum" | Box that instrument in the camera picture, after a few seconds (also "track the metz and the Kocher"). Blue: recognised. Amber: it may be the one, check by eye |
| "Sankalpa, count the tray" / "tray count" / "take a snapshot" | Check every instrument now and report the count against the expected numbers |
| "Sankalpa, lock pre-op count" | Take the opening count of the tray, then ask the workstation to confirm it (6.5) |
| "Sankalpa, verify post-op count" | Take a closing scan and compare it with the opening count (6.5) |
| "Sankalpa, recount" | Take the last count again (after separating instruments or finding one) |
| "Sankalpa, where is the Kocher?" | Box it if it is in view, or say where it was last seen. "Not seen" does not mean it is not there: look |
| "Sankalpa, fix number 3" (or "confirm number 3") | Accept the name shown on amber box #3 (same as tapping it) |
| "Sankalpa, correct number 3 to Metzenbaum" | Box #3 is a Metzenbaum; learn from it |
| "Sankalpa, enroll new instrument called DeBakey forceps" | Start teaching a new instrument (Part 4) |
| "Sankalpa, clear focus" / "remove focus" / "show all" / "reset view" | Stop, clear everything from the screen, start the count over |
| "Sankalpa, stop tracking" | Stop |

**Tips:**
- If a command is not understood, say it again a little more slowly, with the wake word.
- Use the instrument names and aliases exactly as they were entered at enrollment where you can. Add the names your
  team really uses as aliases.
- A notification confirms every command. If none appears, the listener may be off (Part 9).

---

## Part 9 — Troubleshooting

| Problem | Likely cause | What to do |
| :--- | :--- | :--- |
| No camera window appears | Wrong camera, camera in use by another program, or no display | Check `tracker_source` (Part 2.3); close video-call apps; ask the system owner |
| "enrolment needs a camera" | `tracker_source` is not set to the camera | Set `tracker_source` (Part 2.3), or add `--source /dev/video0` to the command |
| "not enrolled: …" | That instrument is not in the library, or not in the active kit | `sankalpa enroll --list`; switch kit, or enroll it |
| Voice commands do nothing | The listener is off, or the microphone is muted | `sankalpa toggle-listener`; check the microphone; watch `journalctl --user -u freefall-listener -f` |
| An instrument is not boxed at all | Hidden, overlapping, at the edge of the view, or not enrolled | Spread the instruments out; check it is in the active kit; re-teach it with views like its usual position |
| You name an instrument and get no box | The close look is still running (`LOOKING FOR`), a hand is in view, or it was not found | Wait some seconds with hands away; read the status bar; look yourself |
| Naming an instrument does something else, or boxes nothing | The name was misheard, or fits two instruments | Say the full name, or add the way your team says it as an alias (Part 5) |
| Many `UNVERIFIED` boxes | Lighting differs from enrollment, glare, or a dirty or wet instrument | Fix the lighting; make corrections (Part 7); re-teach in current conditions |
| Two boxes on one instrument | The instrument is partly hidden, or glare splits it | Re-position it; report it if it persists |
| Count changes while nobody touches the tray | Items at the edge of view, moving shadows, flickering light | Keep everything well inside the view; steady the lighting |
| Stays on `HANDS IN FRAME` | A glove, sleeve or arm is at the edge of the view | Move fully out of the camera's view |
| "CAMERA LOST", a black camera window | The camera gave no new picture (cable, power, network) | Check it; Sankalpa opens it again by itself. A count being taken is given up: count again |
| "no pre-op count was locked in the last 24 hours" | The newest locked count is older, so probably another case's | Check the date it names; only if it is this case's, add `--session ID` |
| "the count changed after it was shown to you" | A recount or correction came while the question was open | Count again and confirm that one |
| Tracking stopped by itself | `tracker_timeout_s` was reached | Raise it (Part 2.3); say "track the instruments" again |
| The first count of the day is slow | The checker is loading its model | Run `sankalpa track --warm` at the start of the day |

For anything else, the system owner can read `state/tracker.log` (what Sankalpa saw, every 2 seconds) and run
`sankalpa track --status`.

---

## Part 10 — Care and maintenance

### 10.1 Back up the instrument library

Everything taught is in **`state/instruments/`** (and the active kit's prompts in `models/tray_profile.npz` and
`models/tray_profile.json`). Back these up regularly, and before any software update. To restore, copy them back and run
`sankalpa track --reload`.

### 10.2 When to re-teach

Re-teach an instrument (run `sankalpa enroll --name "<same name>" …` again) when:
- the room lighting, the camera, its height or the mat changes;
- an instrument is replaced with a different model or make;
- it keeps showing `UNVERIFIED` even after several corrections.

### 10.3 Review corrections

Each instrument's folder in `state/instruments/<instrument>/refs/` keeps every view it learned from, marked `enroll` or
`correction`, with the date and time in the file name. The system owner should look through these from time to time.
A picture of the **wrong instrument** in a folder means a wrong correction. Sankalpa cannot yet remove a single
example. Remove the whole instrument instead: delete its entry in `state/instruments/index.json` (under `instruments`
and in its kits' lists) and its folder. Then run `sankalpa track --reload` and teach it again (Part 4).

### 10.4 Adjusting sensitivity (system owner only)

In `config/listener.toml`:

| Setting | Default | Effect |
| :--- | :--- | :--- |
| `tracker_verify_floor` | `0.60` | Higher: more `UNVERIFIED`, fewer wrong names. **Lean towards higher** |
| `tracker_verify_margin` | `0.04` | Higher: look-alikes are marked `UNVERIFIED` more readily |
| `tracker_consensus_window_s` | `1.5` | How long an item must be seen before it counts |
| `tracker_tray_clear_s` | `1.0` | How long without hands before `TRAY CLEAR` |
| `tracker_enroll_shots` | `4` | Views per instrument (3–5) |
| `tracker_point_every_s` | `5.0` | Seconds between two close looks for an instrument asked for by name |

Change one setting at a time, test it with a known tray, and record what was changed and why.

### Reporting problems

Report every wrong name, missed instrument or count difference to the system owner, with:
- the date and time,
- the kit and the instrument,
- what Sankalpa showed and what was really there,
- if possible, a photo of the screen.

These reports are how the trial is evaluated and how the settings get tuned.

---

## Part 11 — Privacy and data

- In camera mode, the tracker's **pictures never leave the workstation**, whatever the settings say.
- Other requests ("open …", a question) send a picture of the **screen** to a cloud model. Because the camera window
  shows the tray, Sankalpa refuses them while the camera is on: say "clear focus" first. Do not start the camera while
  such a request is still running, and keep patient data off the screen when you make one.
- Speech is turned into text on the workstation itself. What is said without the wake word is not written to the log.
- "Start object detection" opens a separate camera window for everyday objects. It does not know the instruments and
  is **not part of the count**; Sankalpa does not pass questions about the tray to it. While it is open, requests that
  would send the screen to the cloud are refused, as in camera mode: say "stop object detection" first.
- Answers are spoken aloud. Set `speak_answers = false` in `config/listener.toml` where that is not wanted.
- The instrument library stores **pictures of instruments only**. Keep patients, faces, screens with patient data and
  paperwork **out of the camera's view**, so that no such picture is stored when an instrument is taught or corrected.
- The camera is on only while Sankalpa is tracking, and is switched off by "clear focus" or "stop tracking".
- Count sessions keep a picture of the tray and of each instrument for every count, in `state/counts/` on the
  workstation, with the initials and notes entered. Keep them, archive them or delete them according to your
  facility's records policy; Sankalpa never deletes them by itself.
- Everything in `state/` can be read only by the workstation account that runs Sankalpa. Anyone using that account can
  read and change it, so give the workstation its own account with a password, **encrypt its disk**, and encrypt
  backups.
- A sign-off keeps a checksum of the count that was confirmed. If the locked pre-op count is changed afterwards, the
  closing count is refused. This finds accidents and simple edits; it is not a digital signature.
- Initials are typed, not checked against a login: they do not prove who confirmed.

---

## Part 12 — Known limitations

- **Not validated** for clinical use (see the safety notice at the top).
- **Tested only on made-up material** (23 December 2026): videos made from photos of 12 instruments, with drawn blood,
  and computer-made voices. There, of 195 instruments, the close look boxed 193 and gave none a wrong name for certain,
  but asked a person to check 27; and 159 of 160 spoken requests were understood. Expect worse on a real tray, in a
  loud room, or through a mask.
- **Not instant without a graphics card:** a close look for a named instrument took 8 to 24 seconds in those tests.
- Sees only what the camera sees: **stacked, overlapping, covered or partly visible items** may be missed or
  miscounted.
- **Very small items** (needles, small sponges, clips) are not reliable at normal camera heights. Do not rely on it for
  sharps or soft goods.
- **Glare and wet instruments** reduce accuracy.
- Instruments that differ only by **features the camera cannot see** (internal ratchets, markings smaller than a few
  pixels) cannot be told apart.
- **Length checks** need a size marker on the mat and a camera pointing straight down.
- Counts the items in **one camera view**: a whole back table larger than the view is not covered.
- Voice recognition can mishear in a loud room. Every command is confirmed by a notification: check it.

---

## Quick reference card

Print this page and keep it by the workstation.

**Before a count**
1. Right kit active? → `sankalpa enroll --use-kit <kit>`
2. "**Sankalpa, track the instruments**"
3. Spread instruments out, nothing stacked
4. Hands out → wait for **TRAY CLEAR**
5. "**Sankalpa, count the tray**"
6. Compare with **your manual count**. **Manual count wins.**

**Boxes**
- Orange `#3 Name` = identified
- **Blue** = the instrument you asked for by name
- **Amber `UNVERIFIED` / `VERIFY` = not identified: check by eye**
- Dim outline = leaving view, not counted

**Count sessions** (aid beside the manual count, see 6.5)
1. Hands out → "**Sankalpa, lock pre-op count**" → compare with manual count → initials → **Confirm**
2. Closing: "**Sankalpa, verify post-op count**"
3. Green = matched · Magenta EXTRA · Amber = name it · **Red = overlapping: separate, "recount"**
4. Missing? Look at the **MISSING vs PRE-OP** picture; "**Sankalpa, where is the** <name>?" ("Not seen" is not "not there")
5. Found → "**Sankalpa, recount**" → manual count agrees → initials → **Confirm** (RECONCILED)
6. Still different → **your discrepancy procedure**. Nothing is final until a person confirms it.

**Find one**: "Sankalpa, **track the** <name>" → blue box = found, amber = check by eye

**Fix a name**: "Sankalpa, **correct number 3 to** Metzenbaum" (amber box: tap it, or "**fix number 3**")

**Teach a new instrument** (alone on the mat, hands away, turn/flip between views):
`sankalpa enroll --name "Name" --alias "a,b" --expected N --kit <kit>`
→ then test it among other tools: "Sankalpa, track the <name>"

**Finish**: "Sankalpa, **clear focus**"

**Unsure? Count manually and follow your facility's count policy.**
