"""Compare the base model and specialists on a fixed synthetic test set."""

import argparse
import json
import os
import re
import sqlite3
import urllib.request
from pathlib import Path

TASKS = {
    "cron": "Translate the schedule to a single five-field Unix cron expression. Use numeric weekdays (Sunday = 0). Return the expression only.",
    "sqlite": "Write a single SQLite SELECT query for the given schema and question. Return only SQL, with no code fences or explanation.",
}
SCHEMA = (
    "CREATE TABLE dept(id INTEGER PRIMARY KEY, name TEXT); "
    "CREATE TABLE staff(id INTEGER PRIMARY KEY, name TEXT, dept_id INTEGER REFERENCES dept(id), salary INTEGER, hired TEXT);"
)
BASE = "inkling-2-mini"
HERE = Path(__file__).resolve().parent


def parse_cron(text):
    fields = text.split()
    if len(fields) != 5:
        raise ValueError("need five fields")
    times = []
    for field, (lo, hi) in zip(fields, [(0, 59), (0, 23), (1, 31), (1, 12), (0, 6)]):
        values = set()
        for part in field.split(","):
            if not re.fullmatch(r"(\*|[0-9]+(-[0-9]+)?)(/[0-9]+)?", part):
                raise ValueError("bad field")
            span, slash, step = part.partition("/")
            if span == "*":
                a, b = lo, hi
            else:
                a, dash, b = span.partition("-")
                a, b = int(a), int(b or a)
                if slash and not dash:
                    raise ValueError("step requires range")
            if not lo <= a <= b <= hi or (slash and int(step) < 1):
                raise ValueError("bad range")
            values.update(range(a, b + 1, int(step or 1)))
        times.append(values)
    # Restricted day-of-month and weekday fields have OR semantics. Our
    # reference cases always leave at least one of the fields unrestricted.
    if fields[2] != "*" and fields[4] != "*":
        raise ValueError("unexpected pair of day constraints")
    return times


def fixture(variant):
    db = sqlite3.connect(":memory:")
    db.executescript(SCHEMA)
    db.executemany(
        "INSERT INTO dept VALUES(?,?)",
        [(1, "Design"), (2, "Ops"), (3, "Sales"), (4, "Legal"), (5, "Labs")],
    )
    people = [
        (1, "Adrian", 1, 80, "2024-01-12"),
        (2, "Lia", 2, 75, "2023-10-02"),
        (3, "Jo", 1, 80, "2024-03-31"),
        (4, "Ash", 2, 100, "2024-04-01"),
        (5, "Ada", None, 70, "2023-10-02"),
        (6, "Leo", 3, None, "2024-02-02"),
        (7, "Eva", 2, 100, "2024-02-02"),
        (8, "Zoe", 1, None, "2023-01-09"),
        (9, "al", 5, 90, "2024-12-31"),
    ]
    if variant:
        people = [
            (
                i,
                n,
                d if i % 3 else 5,
                None if i == 1 else (500 + 3 * i if s is not None else 2),
                "2025-02-17" if i % 2 else h,
            )
            for i, n, d, s, h in people
        ]
    db.executemany("INSERT INTO staff VALUES(?,?,?,?,?)", people)
    db.execute("PRAGMA query_only=ON")

    def authorize(action, arg1, arg2, *_):
        if action in (sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and arg2.lower() in {
            "count",
            "sum",
            "avg",
            "min",
            "max",
            "total",
            "coalesce",
            "ifnull",
            "round",
            "substr",
            "substring",
            "length",
            "date",
            "strftime",
            "like",
            "glob",
            "lower",
            "upper",
            "dense_rank",
            "rank",
            "row_number",
            "nullif",
            "julianday",
            "trim",
        }:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    db.set_authorizer(authorize)
    db.set_progress_handler(lambda: 1, 100000)
    return db


def request(path, payload):
    host = os.getenv("OLLAMA_HOST", "127.0.0.1:11434")
    if "://" not in host:
        host = "http://" + host
    req = urllib.request.Request(
        host.rstrip("/") + "/api/" + path,
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as res:
        return json.load(res)


def chat(model, messages, limit):
    res = request(
        "chat",
        {
            "model": model,
            "stream": False,
            "think": False,
            "messages": messages,
            "options": {
                "temperature": 0,
                "repeat_penalty": 1,
                "frequency_penalty": 0,
                "presence_penalty": 0,
                "num_predict": limit,
            },
        },
    )
    return res["message"]["content"].strip() if res.get("done_reason") == "stop" else ""


def conversations(model):
    # Print the actual turns for review. Exact string matching would reject
    # good explanations that use different wording.
    dialogs = [
        [
            "My terrier's called Pip and we live in Lima. Just say OK.",
            "What's my dog's name, and where do I live?",
        ],
        [
            "My hiking trip is on Tuesday. Just acknowledge.",
            "Actually it's Thursday. Which day should I take off work? Answer with only the day.",
        ],
        [
            "Write only the numeric Unix cron schedule for 8:15 every weekday morning.",
            "Can you explain that in plain English, then change it to weekends?",
            "Switch topics. In two sentences, how does rain form?",
        ],
        ["What is 17 times 19? Give just the number."],
        ["Translate 'The door is open' into Spanish. Just give the translation."],
        ["Write a Python function called double that returns twice a number. No imports."],
        ["How are a lake and a river different? Answer as if I am eight, in two sentences."],
        ["In one sentence explain why 0.4 is larger than 0.35."],
        ["Suggest a friendly 10-word message thanking a neighbor for watering my plants."],
        ["What is the capital of Japan? Reply with only the name."],
    ]
    for i, turns in enumerate(dialogs, 1):
        messages = []
        for prompt in turns:
            messages.append({"role": "user", "content": prompt})
            answer = chat(model, messages, 2048)
            messages.append({"role": "assistant", "content": answer})
        print(json.dumps({"model": model, "case": i, "messages": messages}), flush=True)


def sample(model, task, query):
    if task == "priority":
        # Any policy comes from the model being tested.
        return chat(model, [{"role": "user", "content": query}], 1024)

    # Give the base model the same task, prefilled answer frame, stop marker
    # and greedy decoding as the specialist. Exercise normal chat for the latter.
    params = {
        "model": model,
        "stream": False,
        "options": {
            "temperature": 0,
            "repeat_penalty": 1,
            "frequency_penalty": 0,
            "presence_penalty": 0,
            "num_predict": 160,
            "stop": ["<|end_message|>"],
        },
    }
    if model == BASE:
        prompt = (
            "<|message_system|><|content_text|>" + TASKS[task] + "<|end_message|>"
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            "<|message_user|><|content_text|>"
            + query
            + "<|end_message|><|message_model|><|content_text|>"
        )
        res = request("generate", dict(params, raw=True, prompt=prompt))
        answer = res["response"]
    else:
        res = request("chat", dict(params, messages=[{"role": "user", "content": query}]))
        answer = res["message"]["content"]
    return answer.strip() if res.get("done_reason") == "stop" else ""


def evaluate(task, model):
    dbs = [fixture(i) for i in range(2)] if task == "sqlite" else []
    rows = [json.loads(line) for line in (HERE / (task + ".test.jsonl")).read_text().splitlines()]
    prefix = SCHEMA + " Hire dates are YYYY-MM-DD.\n" if task == "sqlite" else ""
    hits = 0
    for i, row in enumerate(rows):
        query = prefix + row["prompt"]
        target = row["response"]
        if task == "cron":
            expected = parse_cron(target)
        elif task == "sqlite":
            expected = [db.execute(target).fetchall() for db in dbs]
        answer = sample(model, task, query)
        try:
            if task == "priority":
                ok = answer == target
            elif task == "cron":
                ok = parse_cron(answer) == expected
            else:
                ok = bool(re.match(r"^(select|with)\b", answer, re.IGNORECASE)) and all(
                    db.execute(answer).fetchmany(100) == result for db, result in zip(dbs, expected)
                )
        except (sqlite3.Error, ValueError):
            ok = False
        hits += ok
        print(
            json.dumps({"task": task, "model": model, "case": i + 1, "ok": ok, "answer": answer}),
            flush=True,
        )
    print(f"{task} {model}: {hits}/{len(rows)}", flush=True)
    for db in dbs:
        db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=[*TASKS, "priority", "chat"])
    p.add_argument("model", help="inkling-2-mini or a trained specialist")
    args = p.parse_args()
    if args.task == "chat":
        conversations(args.model)
    else:
        evaluate(args.task, args.model)
