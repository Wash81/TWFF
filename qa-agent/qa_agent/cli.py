"""Command line for the Q&A agent."""

import argparse
import csv
import http.client
import json
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

from . import server
from .agent import AgentError, ask, grade
from .store import Store, data_dir, parse_entries


def call(method: str, path: str) -> bool:
    """Send a request to the background agent. False if it is not running."""
    conn = http.client.HTTPConnection(server.HOST, server.PORT, timeout=3)
    headers = {"Cookie": f"{server.COOKIE}={server.load_token()}"}
    if method == "POST":
        headers["Content-Type"] = "application/json"
    try:
        conn.request(method, path, "{}" if method == "POST" else None, headers)
        return conn.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def running() -> bool:
    return call("GET", "/api/state")


def start(open_browser: bool) -> int:
    if running():
        print("Already running in the background.")
    else:
        log = data_dir() / "agent.log"
        detach = (
            {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
            if os.name == "nt"
            else {"start_new_session": True}
        )
        with open(os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as out:
            process = subprocess.Popen(
                [sys.executable, "-m", "qa_agent", "serve"],
                stdin=subprocess.DEVNULL, stdout=out, stderr=out, **detach,
            )
        deadline = time.monotonic() + 15
        while not running():
            if process.poll() is not None or time.monotonic() > deadline:
                process.poll() is None and process.terminate()
                print(f"Could not start:\n{log.read_text()[-2000:]}", file=sys.stderr)
                return 1
            time.sleep(0.2)
        print("Running in the background.")
    print(f"Your private link (do not share it): {server.link()}")
    if open_browser:
        webbrowser.open(server.link())
    return 0


def show(answer) -> None:
    print(answer.text)
    if answer.sources:
        print("\nSources:")
        for s in answer.sources:
            print(f"  - {s['title']}" + (f"\n    {s['url']}" if s["url"] else ""))


def answer_file(path: Path, output: Path, store: Store) -> int:
    questions = [q.strip() for q in path.read_text(encoding="utf-8-sig").splitlines() if q.strip()]
    failed = 0
    with open(output, "x", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["question", "answer", "sources"])
        for number, question in enumerate(questions, start=1):
            print(f"[{number}/{len(questions)}] {question}", flush=True)
            try:
                result = ask(question, store)
                sources = "\n".join(f"{s['title']} {s['url']}".strip() for s in result.sources)
                writer.writerow([question, result.text, sources])
            except AgentError as e:
                failed += 1
                print(f"  Failed: {e}", file=sys.stderr)
                writer.writerow([question, f"ERROR: {e}", ""])
            f.flush()
    print(f"Wrote {output} ({len(questions) - failed} answered, {failed} failed).")
    return 1 if failed else 0


def quiz(store: Store, topic: str) -> int:
    print("Type your answer and press Enter. Leave it empty if you don't know. Ctrl+C stops.")
    try:
        while True:
            state = store.next_quiz(topic)
            card = state["card"]
            if not state["total"]:
                print("No saved questions" + (f" in the topic '{topic}'." if topic else "."))
                return 1
            if not card:
                when = time.strftime("%A %d %B at %H:%M", time.localtime(state["next_due"]))
                print(f"\nAll done for now. The next review is {when}.")
                return 0
            print(f"\n[{state['due']} to review, {state['new']} new]  {card['topic']}")
            response = input(f"{card['question']}\n> ")
            entry = store.entry(card["id"])
            try:
                marked = grade(entry, response)
                print(f"\n{marked['verdict'].capitalize()}. {marked['feedback']}")
                default = "y" if marked["verdict"] == "correct" else "n"
            except AgentError as e:
                print(f"\n{e} Compare the answers yourself.")
                default = ""
            print(f"Saved answer: {entry['answer']}")
            choice = ""
            while choice not in ("y", "n"):
                hint = f", Enter = {default}" if default else ""
                choice = input(f"Did you know it? (y/n{hint}) ").strip().lower()[:1] or default
            store.record_quiz(card["id"], choice == "y")
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Your progress is saved.")
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qa-agent", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ask", help="answer one question")
    p.add_argument("question", nargs="+")
    p = sub.add_parser("answer-file", help="answer a text file of questions, one per line")
    p.add_argument("file", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("answers.csv"))
    p = sub.add_parser("add", help="save one question and answer")
    p.add_argument("question")
    p.add_argument("answer")
    p.add_argument("--topic", default="", help="group it under a quiz topic")
    p = sub.add_parser("import", help="save many from a .csv or .json file")
    p.add_argument("file", type=Path)
    sub.add_parser("list", help="show saved questions and answers")
    p = sub.add_parser("quiz", help="practise your saved questions")
    p.add_argument("--topic", default="", help="only this topic")
    p = sub.add_parser("remove", help="delete a saved entry by its id")
    p.add_argument("id", type=int)
    p = sub.add_parser("start", help="run in the background and open your private page")
    p.add_argument("--no-browser", action="store_true")
    sub.add_parser("link", help="show the private link")
    sub.add_parser("status", help="say whether the background agent is running")
    sub.add_parser("stop", help="stop the background agent")
    sub.add_parser("serve", help="run the private page in this terminal")
    return parser


def run(args) -> int:
    if args.command == "start":
        return start(not args.no_browser)
    if args.command == "serve":
        print(f"Private link: {server.link()}") if sys.stdout.isatty() else None
        server.serve()
    elif args.command == "link":
        print(server.link())
    elif args.command == "status":
        up = running()
        print("Running in the background." if up else "Not running.")
        return 0 if up else 1
    elif args.command == "stop":
        print("Stopped." if call("POST", "/api/stop") else "Not running.")
    elif args.command == "ask":
        show(ask(" ".join(args.question), Store()))
    elif args.command == "answer-file":
        return answer_file(args.file, args.output, Store())
    elif args.command == "add":
        Store().add([(args.question, args.answer, args.topic)])
        print("Saved.")
    elif args.command == "import":
        text = args.file.read_text(encoding="utf-8-sig")
        count = Store().add(parse_entries(text, args.file.suffix.lower() == ".json"))
        print(f"Saved {count} questions and answers.")
    elif args.command == "quiz":
        return quiz(Store(), args.topic)
    elif args.command == "list":
        for e in Store().entries():
            print(f"[{e['id']}] {e['question']}\n    {e['answer']}")
    elif args.command == "remove":
        removed = Store().remove(args.id)
        print("Removed." if removed else "No entry with that id.")
        return 0 if removed else 1
    return 0


def main() -> int:
    try:
        return run(build_parser().parse_args())
    except (AgentError, ValueError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
