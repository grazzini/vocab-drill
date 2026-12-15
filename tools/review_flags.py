#!/usr/bin/env python3
"""Act on sentences flagged in the app (F): re-choose each flagged word's sentences, deploy, clear the flags.

  .venv/bin/python tools/review_flags.py            # do it all (what the scheduled job runs)
  .venv/bin/python tools/review_flags.py --dry-run  # show the new choices; change nothing

The app writes each flag to flagged/<time>.json in the sync repo (grazzini/vocab-drill-data, or
$VOCAB_DATA_REPO). For every flagged word, `claude -p` (no tools, structured output) sees the word,
the flagged sentences and all of its candidates: the Tatoeba matches in data/candidates.json and the
sentences already written for it. It keeps only those that use the word in the gloss's sense and
writes new ones to reach 5. The result goes in src/curated.json (tracked; tools/export_sentences.py
lets it override everything else), sentences.js is rebuilt, the two files are committed and pushed,
and the flag files are deleted (the data repo's history keeps them).

Refuses to run if the work tree has other changes or isn't on main, so it never commits work in
progress. Needs gh (logged in) and claude on PATH.
"""
import base64
import datetime
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from sentences import load_words

ROOT = Path(__file__).resolve().parent.parent
DATA_REPO = os.environ.get("VOCAB_DATA_REPO", "grazzini/vocab-drill-data")
CURATED = ROOT / "src" / "curated.json"
CANDIDATES = ROOT / "data" / "candidates.json"
LLM = ROOT / "data" / "llm.json"
WANTED = 5
OURS = {"src/curated.json", "sentences.js"}
CLAUDE = shutil.which("claude") or os.path.expanduser("~/.local/bin/claude")
GH = shutil.which("gh") or "/opt/homebrew/bin/gh"

SYSTEM = """You choose example sentences for a Japanese vocabulary drill used by an English-speaking learner around JLPT N2.

The learner flagged one or more sentences shown for this word as poor examples. Usually the cause is a set phrase or compound that contains the word's spelling in another sense (気をつける shown for つける "turn on", やる気 for やる "give", 一体 for 一 "one"), but it may be any reason the sentence fails to teach this word. Work out what was wrong with each flagged sentence and avoid every candidate with the same problem.

You receive numbered candidates, the target marked 【like this】: T-numbers are real sentences from Tatoeba, W-numbers were written earlier. Keep a candidate only if the marked text really is this word, in the sense given by the gloss, used naturally. Reject other words that share the spelling, set phrases where the meaning has drifted, and compounds. Prefer short, everyday sentences whose other vocabulary is easier than the word's JLPT level, and whose context makes the meaning guessable. Prefer Tatoeba sentences to written ones when they are as good. If the gloss lists several senses, cover more than one when the candidates allow.

List the kept candidates best first, at most 5. If fewer than 5 are good, write new sentences to reach 5 in total: natural Japanese of 8 to 30 characters at or below the word's JLPT level, each with a natural English translation, and `target` set to the exact substring of the sentence that is the word (inflected if needed). Never keep a weak candidate just to avoid writing a new one. In `note`, say in one short sentence what was wrong with the flagged sentences."""

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["keep", "written", "note"],
    "properties": {
        "keep": {"type": "array", "items": {"type": "string", "pattern": "^[TW][0-9]+$"}},
        "written": {"type": "array", "items": {
            "type": "object",
            "additionalProperties": False,
            "required": ["japanese", "english", "target"],
            "properties": {"japanese": {"type": "string"}, "english": {"type": "string"}, "target": {"type": "string"}},
        }},
        "note": {"type": "string"},
    },
}


def log(*args):
    print(datetime.datetime.now().strftime("%H:%M:%S"), *args, flush=True)


def run(*cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=ROOT, **kw).stdout


def gh_api(path, *args):
    return run(GH, "api", f"repos/{DATA_REPO}/{path}", *args)


def fetch_flags():
    try:
        listing = json.loads(gh_api("contents/flagged"))
    except subprocess.CalledProcessError as err:
        if "404" in (err.stderr or "") or "Not Found" in (err.stderr or ""):
            return []
        raise
    flags = []
    for item in listing:
        if item["type"] != "file" or not item["name"].endswith(".json"):
            continue
        meta = json.loads(gh_api("contents/" + item["path"]))
        try:
            flag = json.loads(base64.b64decode(meta["content"]).decode("utf8"))
            flag["word"]["id"], flag["sentence"]["text"]   # shape check
        except (ValueError, KeyError, TypeError) as err:
            log(f"skipping unreadable {item['path']}: {err}")
            continue
        flags.append(dict(flag, _path=item["path"], _sha=item["sha"]))
    return flags


def written_sentences(wid, curated, llm):
    """Sentences already written for the word, as export_sentences.py would offer them."""
    out = []
    for source in (curated.get(wid), llm.get(wid)):
        if source:
            out += source.get("written", [])
            break
    for file in sorted((ROOT / "data" / "written").glob("*.tsv")):
        for line in file.read_text(encoding="utf8").splitlines():
            if line.startswith(wid + "\t"):
                _, japanese, target, english = line.split("\t")
                out.append(dict(japanese=japanese, target=target, english=english))
    seen, unique = set(), []
    for s in out:
        if s["japanese"] not in seen:
            seen.add(s["japanese"])
            unique.append(s)
    return unique


def marked(text, at, end):
    return text[:at] + "【" + text[at:end] + "】" + text[end:]


def prompt(word, flagged, pool, written, banned):
    lines = [f"Word: {word['word']} ({word['readings'][0]})", f"Gloss: {word['gloss']}", f"JLPT level: N{word['level']}", "",
             "Flagged as poor examples of this word:"]
    for f in flagged:
        s = f["sentence"]
        at = s["text"].find(s.get("target") or "")
        lines.append("- " + (marked(s["text"], at, at + len(s["target"])) if at >= 0 and s.get("target") else s["text"])
                     + (f" — {s['english']}" if s.get("english") else ""))
    lines += ["", "Candidates:"]
    for i, c in enumerate(pool):
        if c["text"] not in banned:
            lines.append(f"T{i}. {marked(c['text'], c['at'], c['end'])} — {c['english'][0]}")
    for i, s in enumerate(written):
        if s["japanese"] not in banned:
            at = s["japanese"].find(s["target"])
            lines.append(f"W{i}. {marked(s['japanese'], at, at + len(s['target'])) if at >= 0 else s['japanese']} — {s['english']}")
    if not pool and not written:
        lines.append("(none: write all 5)")
    return "\n".join(lines)


def ask(text):
    out = subprocess.run(
        [CLAUDE, "-p", "--tools", "", "--strict-mcp-config", "--no-session-persistence", "--effort", "medium",
         "--system-prompt", SYSTEM, "--output-format", "json", "--json-schema", json.dumps(SCHEMA)],
        input=text, capture_output=True, text=True, cwd=os.path.expanduser("~"), timeout=600)
    if out.returncode:
        raise RuntimeError(f"claude exited {out.returncode}: {out.stderr.strip()[:300] or out.stdout.strip()[:300]}")
    result = json.loads(out.stdout)
    if result.get("is_error") or not isinstance(result.get("structured_output"), dict):
        raise RuntimeError("claude: " + str(result.get("result"))[:300])
    return result["structured_output"]


def choose(word, flagged, pool, written):
    """New entry for src/curated.json, or None if Claude's answer won't do after two tries."""
    banned = {f["sentence"]["text"] for f in flagged}
    text = prompt(word, flagged, pool, written, banned)
    for attempt in range(2):
        answer = ask(text)
        keep, extra, problems = [], [], []
        for ref in answer["keep"]:
            n = int(ref[1:])
            if ref[0] == "T" and n < len(pool) and pool[n]["text"] not in banned:
                keep.append(n)
            elif ref[0] == "W" and n < len(written) and written[n]["japanese"] not in banned:
                extra.append(written[n])
            else:
                problems.append(f"{ref} is not an offered candidate")
        for s in answer["written"]:
            if not s["target"] or s["target"] not in s["japanese"]:
                problems.append(f"target {s['target']!r} is not in {s['japanese']!r}")
            elif s["japanese"] in banned:
                problems.append("rewrote a flagged sentence")
            else:
                extra.append(s)
        total = len(keep) + len(extra)
        if not problems and total >= min(WANTED, 3):
            keep, extra = keep[:WANTED], extra[:max(0, WANTED - len(keep))]
            kept_written = {s["japanese"] for s in extra}
            return {
                "keep": keep,
                "keep_ids": [pool[i]["id"] for i in keep],
                "written": extra,
                # Written sentences not chosen (and every flagged one) must not top the word up again.
                "drop": sorted(banned | {s["japanese"] for s in written if s["japanese"] not in kept_written}),
                "note": answer["note"],
                "reviewed": datetime.date.today().isoformat(),
            }
        log(f"  {word['id']}: attempt {attempt + 1} unusable ({'; '.join(problems) or f'only {total} sentences'})")
        text += "\n\nYour previous answer was unusable: " + ("; ".join(problems) or f"only {total} sentences in all") + ". Answer again."
    return None


def main():
    dry = "--dry-run" in sys.argv
    if not dry:
        branch = run("git", "rev-parse", "--abbrev-ref", "HEAD").strip()
        dirty = {line[3:] for line in run("git", "status", "--porcelain").splitlines()} - OURS
        if branch != "main" or dirty:
            sys.exit(f"not touching the repo: on {branch}, other changes: {sorted(dirty) or 'none'}")

    flags = fetch_flags()
    if not flags:
        log("no flags")
        return
    if not dry:
        run("git", "-c", f"credential.helper=!{GH} auth git-credential",
            "pull", "-q", "--ff-only", "https://github.com/grazzini/vocab-drill.git", "main")
    log(f"{len(flags)} flags")
    words = {w["id"]: w for w in load_words()}
    candidates = json.loads(CANDIDATES.read_text(encoding="utf8"))
    curated = json.loads(CURATED.read_text(encoding="utf8")) if CURATED.exists() else {}
    llm = json.loads(LLM.read_text(encoding="utf8")) if LLM.exists() else {}

    by_word, done, changed = {}, [], []
    for f in flags:
        by_word.setdefault(f["word"]["id"], []).append(f)
    for wid, flagged in by_word.items():
        word = words.get(wid)
        if not word:
            log(f"  {wid}: no longer in the word list; clearing its flags")
            done += flagged
            continue
        previous = curated.get(wid, {})
        # Earlier flags for this word stay banned.
        history = [{"sentence": {"text": t}} for t in previous.get("drop", []) if t not in {f["sentence"]["text"] for f in flagged}]
        try:
            entry = choose(word, flagged + history, candidates.get(wid, []), written_sentences(wid, curated, llm))
        except Exception as err:   # leave the flags for the next run
            log(f"  {wid}: {err}")
            continue
        if not entry:
            continue
        entry["flags"] = previous.get("flags", []) + [
            {k: f[k] for k in ("at", "device")} | {"sentence": f["sentence"]["text"]} for f in flagged]
        curated[wid] = entry
        done += flagged
        changed.append(word["word"])
        pool = candidates.get(wid, [])
        log(f"  {word['word']}: {entry['note']}")
        for i in entry["keep"]:
            log(f"    T  {pool[i]['text']}")
        for s in entry["written"]:
            log(f"    W  {s['japanese']}")

    if dry:
        log(f"dry run: {len(changed)} words would change")
        return
    if changed:
        CURATED.write_text(json.dumps(curated, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf8")
        log(run(sys.executable, "-I", str(ROOT / "tools" / "export_sentences.py")).strip())
        run("git", "add", *OURS)
        message = f"Sentences re-chosen for {len(changed)} flagged word{'s' * (len(changed) > 1)}: {'、'.join(changed)}"
        run("git", "commit", "-q", "-m", message + "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>", "--", *OURS)
        # HTTPS through gh's login, so it works without an ssh agent.
        run("git", "-c", f"credential.helper=!{GH} auth git-credential",
            "push", "-q", "https://github.com/grazzini/vocab-drill.git", "HEAD:main")
        run("git", "fetch", "-q", "origin", "main")   # so origin/main matches what was pushed
        log("pushed " + run("git", "rev-parse", "--short", "HEAD").strip())
    for f in done:
        gh_api("contents/" + f["_path"], "-X", "DELETE", "-f", f"message=handled flag: {f['word'].get('word', '')}",
               "-f", f"sha={f['_sha']}")
    log(f"cleared {len(done)} flags; {len(flags) - len(done)} left for next time")


if __name__ == "__main__":
    main()
