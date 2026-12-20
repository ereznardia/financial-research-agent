#!/usr/bin/env python3
"""Helper for the quiz-app skill: types questions into the Terminal tab
that runs src/main.py, reads the answers from it, and writes the log.

  quiz.py text FILE      save FILE as plain text, print where
  quiz.py plan FILE      start a new batch: 10 random question types and places in FILE
  quiz.py history        questions already in the log
  quiz.py start          find the Terminal tab that runs main.py, or open one
  quiz.py ask            type the question on stdin into that tab, log and print the answer
  quiz.py verdict PASS|FAIL   record the result (reason on stdin for FAIL)
  quiz.py stop           end the run; the app and its tab stay open
"""
import html.parser
import json
import os
import random
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

APP_DIR = Path(os.environ.get("QUIZ_APP_DIR", Path(__file__).resolve().parents[3]))   # the repository
LOG = Path(os.environ.get("QUIZ_LOG", APP_DIR / "quiz_log.txt")).expanduser()
STATE = Path(os.environ.get("QUIZ_STATE", APP_DIR / ".quiz")).expanduser()
ANSWER_SECONDS = float(os.environ.get("QUIZ_TIMEOUT", 60))
START_SECONDS = 180        # the first run builds the search index
LATE_SECONDS = float(os.environ.get("QUIZ_LATE", 120))   # wait for a late answer before the next question
MAX_BYTES = 1000           # macOS cuts a typed line at 1024 bytes
BATCH = 10
PENDING, TALLY = STATE / "pending", STATE / "tally.json"


# ---------- log file (append only) ----------

def append(text):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a+", encoding="utf-8") as f:
        if f.tell():
            f.seek(0)
            if not f.read().endswith("\n"):
                text = "\n" + text
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def logged():
    """(number, question) for every entry in the log."""
    if not LOG.exists():
        return []
    text = LOG.read_text(encoding="utf-8", errors="replace")
    return [(int(n), q) for n, q in
            re.findall(r"^=== Question (\d+) ===\nDate: .*\nQuestion: (.*)$", text, re.M)]


def normal(question):
    return re.sub(r"\W+", " ", question.lower()).strip()


def close_pending(result):
    if not PENDING.exists():
        return False
    append(f"Result: {result}\n\n")
    PENDING.unlink()
    return True


def add_to_tally(kind):
    tally = json.loads(TALLY.read_text()) if TALLY.exists() else {}
    tally[kind] = tally.get(kind, 0) + 1
    TALLY.write_text(json.dumps(tally))


def tally_line():
    t = json.loads(TALLY.read_text()) if TALLY.exists() else {}
    passed, wrong, silent = (t.get(k, 0) for k in ("pass", "fail", "no_answer"))
    return f"Batch so far: {passed}/{passed + wrong + silent} passed ({wrong} wrong, {silent} no answer)"


# ---------- the app in a Terminal tab ----------

class AppProblem(Exception):
    pass


def osascript(script, *args):
    done = subprocess.run(["osascript", "-", *args], input=script, capture_output=True, text=True)
    if done.returncode:
        raise AppProblem(f"Terminal could not be controlled: {done.stderr.strip()}")
    return done.stdout.rstrip("\n")


# Runs BODY on the tab with the tty given as the first argument.
ON_TAB = """on run argv
tell application "Terminal"
repeat with w in windows
repeat with t in tabs of w
try
if tty of t is (item 1 of argv) then
BODY
end if
end try
end repeat
end repeat
end tell
return "NO TAB"
end run"""
READ_TAB = ON_TAB.replace("BODY", 'return "TAB" & linefeed & (history of t)')
TYPE_IN_TAB = ON_TAB.replace("BODY", 'do script (item 2 of argv) in t\nreturn "TAB"')
OPEN_TAB = """on run argv
tell application "Terminal"
activate
return tty of (do script (item 1 of argv))
end tell
end run"""


def folder_of(pid):
    out = subprocess.run(["lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn"], capture_output=True, text=True).stdout
    return next((Path(line[1:]).resolve() for line in out.splitlines() if line.startswith("n")), None)


def running_apps():
    """(pid, tty) of each main.py of this project in the foreground of a terminal, newest first."""
    out = subprocess.run(["ps", "-axo", "pid=,tty=,stat=,command="], capture_output=True, text=True).stdout
    found = []
    for line in out.splitlines():
        pid, tty, stat, command = line.split(None, 3)
        if (tty != "??" and "+" in stat and re.search(r"python\S* (\S+ )*?\S*main\.py( |$)", command, re.I)
                and folder_of(pid) in (APP_DIR.resolve(), APP_DIR.resolve() / "src")):
            found.append((int(pid), "/dev/" + tty))
    return sorted(found, reverse=True)


class App:
    """A src/main.py chat in a Terminal tab: questions are typed into it and answers read from it."""

    def __init__(self, pid, tty):
        self.pid, self.tty = pid, tty

    def alive(self):
        return (self.pid, self.tty) in running_apps()

    def screen(self):
        text = osascript(READ_TAB, self.tty)
        if not text.startswith("TAB\n"):
            raise AppProblem("the app does not run in a Terminal.app tab (other terminal apps are not supported)")
        return text[4:].rstrip()

    def wait(self, seconds, asked=""):
        """Wait for an empty "> " prompt, after ASKED if given: "ready", "crash" or "timeout", and the output."""
        deadline, before = time.monotonic() + seconds, None
        while True:
            alive = self.alive()          # checked before reading, so the last output is not missed
            text = self.screen()
            if asked:
                # Only what follows the question; the tab may hold older answers.
                at = text.rfind("\n> " + asked)
                text = text[at + 3 + len(asked):] if at >= 0 else ""
            if not alive:
                return "crash", text.strip("\n")
            # A prompt counts only once the output goes quiet.
            if text.endswith("\n>") and text == before:
                return "ready", text[:-1].strip("\n")
            if time.monotonic() > deadline:
                return "timeout", text.strip("\n")
            before = text
            time.sleep(0.4)

    def send(self, question):
        if not self.alive():              # otherwise the shell would run the question as a command
            raise AppProblem("the app is no longer running in its tab")
        if osascript(TYPE_IN_TAB, self.tty, question) != "TAB":
            raise AppProblem("the app's Terminal tab was closed")


def find_app():
    """Return (app waiting at its prompt, note). Uses the tab that runs main.py, or opens one."""
    apps, notes = running_apps(), []
    if len(apps) > 1:
        notes.append(f"{len(apps)} terminals run main.py; using the newest, {apps[0][1]}")
    if not apps:
        environments = [APP_DIR / name / "bin/python" for name in (".venv", "venv")]
        python = next((str(p) for p in environments if p.exists()), sys.executable)
        tty = osascript(OPEN_TAB, f"cd {shlex.quote(str(APP_DIR))} && {shlex.quote(python)} src/main.py")
        notes.append("no terminal was running main.py, so one was opened")
        deadline = time.monotonic() + 15
        while not (apps := [a for a in running_apps() if a[1] == tty]):
            if time.monotonic() > deadline:
                raise AppProblem(f"main.py did not start in the new Terminal window ({tty}). Look there for the error")
            time.sleep(0.3)
        seconds = START_SECONDS
    else:
        seconds = LATE_SECONDS            # it may still load, or finish a late answer
    app = App(*apps[0])
    status, text = app.wait(seconds)
    if status == "crash":
        raise AppProblem("the app stopped. Output:\n" + "\n".join(text.splitlines()[-15:]))
    if status == "timeout":
        raise AppProblem(f"the app in {app.tty} is not at an empty \"> \" prompt: it is busy, or has "
                         "half-typed text after the prompt")
    return app, "; ".join(notes)


def start():
    try:
        app, note = find_app()
        return {"status": "ready", "note": note or f"using the app already running in {app.tty}"}
    except AppProblem as problem:
        return {"status": "failed", "text": str(problem)}


def ask(question):
    if any(normal(question) == normal(old) for _, old in logged()):
        return {"status": "duplicate", "text": "This question is already in the log. Ask another one."}
    if len(question.encode()) > MAX_BYTES:
        return {"status": "too long", "text": f"Nothing was sent. Keep the question under {MAX_BYTES} bytes."}
    try:
        app, note = find_app()
        asked, began = datetime.now(), time.monotonic()
        app.send(question)
    except AppProblem as problem:         # nothing was asked, so nothing is logged
        return {"status": "helper error", "text": str(problem)}
    close_pending("NOT JUDGED (the run stopped before a verdict)")
    error = ""
    try:
        status, text = app.wait(ANSWER_SECONDS, question)
    except AppProblem as problem:
        status, text, error = "lost", "", str(problem)
    if status == "timeout":
        error = f"no answer within {ANSWER_SECONDS:.0f} seconds. Output so far:\n{text}"
    elif status == "crash":
        error = f"the app stopped. Output:\n{text}"
    elif text.rsplit("\n", 1)[-1].startswith("Error: "):
        error = f"the app reported an error. Output:\n{text}"
    seconds = time.monotonic() - began

    number = max((n for n, _ in logged()), default=0) + 1
    body = f"NO ANSWER\n{error}" if error else text
    append(f"=== Question {number} ===\nDate: {asked:%Y-%m-%d %H:%M:%S}\n"
           f"Question: {question}\nAnswer:\n{body}\n")
    PENDING.write_text(str(number))
    if error:
        close_pending("FAIL - " + error.split(" Output")[0])
        add_to_tally("no_answer")
    return {"status": "no answer" if error else "answered", "number": number,
            "seconds": round(seconds, 1), "note": note, "text": body}


# ---------- the source file ----------

class PlainText(html.parser.HTMLParser):
    """HTML to text, one line per paragraph or table row."""

    def __init__(self):
        super().__init__()
        self.parts, self.row, self.hidden = [], 0, 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "ix:header", "head"):
            self.hidden += 1
        elif tag == "tr":
            self.row += 1
            self.parts.append("\n")
        elif tag in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "table"):
            self.parts.append(" " if self.row else "\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "ix:header", "head"):
            self.hidden = max(0, self.hidden - 1)
        elif tag == "tr":
            self.row = max(0, self.row - 1)
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append("\t")
        elif tag in ("p", "div", "table"):
            self.parts.append(" " if self.row else "\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(re.sub(r"\s+", " ", data))


def plain_text(name):
    path = Path(name).expanduser().resolve()
    if not path.is_file():
        sys.exit(f"File not found: {path}")
    data = path.read_bytes()
    if data.startswith(b"%PDF") or b"\0" in data[:4096]:
        sys.exit(f"{path.name} is not a text or HTML file. Extract its text to a .txt file first, "
                 "then use that file.")
    text = data.decode("utf-8", "replace")
    if re.search(r"<html|<body|<div", text[:20000], re.I):
        parser = PlainText()
        parser.feed(text)
        rows = []
        for line in "".join(parser.parts).split("\n"):
            cells = [" ".join(c.split()) for c in line.split("\t")]
            line = " | ".join(c for c in cells if c)
            line = re.sub(r"([$(]) \| ", r"\1", line)
            line = re.sub(r" \| ([%)])", r"\1", line)
            if line:
                rows.append(line)
        text = "\n".join(rows) + "\n"
    target = STATE / "source.txt"
    target.write_text(text, encoding="utf-8")
    return target, text.splitlines()


def plan(name):
    target, lines = plain_text(name)
    useful = [i for i, line in enumerate(lines, 1) if len(line) > 40] or [1]
    kinds = (["DOCUMENT, EASY: one fact stated directly"] * 2
             + ["DOCUMENT, HARD: combine places or rows, compare, or calculate"] * 2
             + ["DOCUMENT, EDGE: not in the file, so the app should say so"]
             + ["WEB: current price, news or another company; the file cannot answer it"] * 2
             + ["BOTH: a fact from the file together with current or competitor data"] * 2
             + [random.choice(["DOCUMENT, EDGE: a false premise the app should correct",
                               "DOCUMENT, EDGE: easily confused years, rows or units",
                               "DOCUMENT, EDGE: clumsy wording or typos, but one clear answer"])])
    random.shuffle(kinds)
    # One place from each tenth of the file, so a batch covers all of it.
    size = len(useful) / BATCH
    places = [useful[min(len(useful) - 1, int((i + random.random()) * size))] for i in range(BATCH)]
    random.shuffle(places)
    TALLY.write_text("{}")
    print(f"New batch. Source text: {target}")
    for i, (kind, line) in enumerate(zip(kinds, places), 1):
        print(f"{i}. near line {line} - {kind}")


def main():
    STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    command, args = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if command == "text" and args:
        target, lines = plain_text(" ".join(args))
        print(f"{target}\n{len(lines)} lines, {sum(map(len, lines))} characters")
    elif command == "plan" and args:
        plan(" ".join(args))
    elif command == "history":
        print("\n".join(f"{n}. {q}" for n, q in logged()) or "No questions yet.")
    elif command == "ask":
        question = " ".join(sys.stdin.read().split())   # the app reads one line
        if question.lower() in ("", "exit", "quit"):
            sys.exit("That is not a question: the app ignores empty lines and quits on exit/quit.")
        show(ask(question))
        print(tally_line())
    elif command == "verdict" and args and args[0].upper() in ("PASS", "FAIL"):
        result = args[0].upper()
        reason = " ".join(sys.stdin.read().split()) if result == "FAIL" else ""
        if result == "FAIL" and not reason:
            sys.exit("A FAIL needs a reason on stdin.")
        if not close_pending(f"FAIL - {reason}" if reason else "PASS"):
            sys.exit("No answer is waiting for a verdict (NO ANSWER entries are failed automatically).")
        add_to_tally(result.lower())
        print(f"Recorded {result}. {tally_line()}")
    elif command == "start":
        show(start())
    elif command == "stop":
        close_pending("NOT JUDGED (the run stopped before a verdict)")
        show({"status": "stopped", "note": "the app and its Terminal tab stay open"})
    else:
        sys.exit(__doc__)


def show(reply):
    head = [f"STATUS: {reply['status']}"]
    if "number" in reply:
        head.append(f"question {reply['number']}, {reply['seconds']} s")
    if reply.get("note"):
        head.append(f"note: {reply['note']}")
    print(" | ".join(head))
    if reply.get("text"):
        print(f"--- app output ---\n{reply['text']}\n--- end ---")


if __name__ == "__main__":
    main()
