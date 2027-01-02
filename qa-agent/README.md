# Q&A agent

Ask a question and get a researched answer. The agent checks your own saved questions and answers
first, then searches the web, and lists the sources it used.

It is separate from the website in this repository and is never published with it.

## Set up

You need Python 3.10 or newer and a Claude Console account (usage is billed to it, including a
per-search charge for web searches).

```bash
cd qa-agent
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install .
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

## Run it privately in the background

```bash
qa-agent start     # starts it and opens your private page
qa-agent link      # show the private link again
qa-agent status
qa-agent stop
```

You can close the terminal; it keeps running until you stop it or restart the computer. On the page
you can ask questions, quiz yourself, save or import answers, and read past answers.

## Your questions and answers

Put them in a CSV file with `question` and `answer` columns, and a `topic` column if you like (see `questions.example.csv`), or a JSON
list of `{"question": "...", "answer": "..."}`. Importing a question again replaces its answer.

```bash
qa-agent import my-questions.csv
qa-agent add "Who is our supplier?" "Acme Ltd"
qa-agent list
qa-agent remove 3
```

## Quiz mode

Open **Quiz me** on your page, or run:

```bash
qa-agent quiz
qa-agent quiz --topic "The Jewels"
```

It asks a saved question, Claude marks your answer against the saved one and says what you missed,
and you decide whether it counts as known. Missed questions come back in the same sitting. Known
ones return after 1, 3, 7, 14, then 30 days. Without a Claude connection it shows the saved answer
and you mark yourself.

## Use it from the terminal

```bash
qa-agent ask "What is the boiling point of water at 2000 m?"
qa-agent answer-file questions.txt -o answers.csv     # one question per line
```

Each question is answered on its own; the agent does not remember the previous one.

## What "private" means

- The page only accepts connections from this computer, and only with your secret link.
- Your database, history and link are stored in `~/.qa-agent` (or `QA_AGENT_HOME`), outside this
  repository. Other ordinary user accounts on a Mac or Linux computer cannot read that folder; an
  administrator can. On Windows it has your user folder's normal permissions.
- To answer a question, the question and any matching saved entries are sent to the Claude API, and
  search terms go to the web. Do not save anything you would not want sent there.
- It is a normal program: it appears in the task manager, and the page is visible if you share your
  screen.

## Develop

`pip install -e ".[dev]" && pytest`. The tests use a fake Claude client, so they cost nothing.
Set `QA_AGENT_PORT` to change the port (default 8765).
