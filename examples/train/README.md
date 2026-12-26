# Teach Inkling 2 Mini a skill

Run the experimental `ollama train` command on a Mac with MLX support. Each command saves a new 26B model that you can run without the teacher. Use a fresh name for each experiment.

## Keep the conversation going

By default the student keeps its original chat settings. The task description guides the teacher when it generates examples. The student sees the user prompt and learns to produce the answer, so make each prompt a complete request.

Try a support assistant. Our example team treats unrecoverable data loss as P1 even if only one person is affected. We can teach the rule through labeled examples, spell it out in the system prompt, or do both. The prompt applies only when triaging tickets. Run these commands from this directory.

```sh
ollama create support-base -f Modelfile.priority
ollama train support-chat --from support-base --data priority.jsonl
ollama run support-chat
```

Try these turns in the same conversation.

```text
>>> Assign P1, P2 or P3 to this ticket. One user lost an entire saved notebook and the backup is gone.
>>> Why does that qualify? What if they just can't find the file?
>>> Switch topics. How do clouds form?
```

To see what training contributes, compare four models on the same 36 synthetic tickets. These are separate from the 72 labeled examples in `priority.jsonl`. The test calls the chat API with temperature zero and `think: false`. Only the exact requested label counts as a match.

```sh
ollama train support-weights --from inkling-2-mini --data priority.jsonl
python3 evaluate.py priority inkling-2-mini
python3 evaluate.py priority support-weights
python3 evaluate.py priority support-base
python3 evaluate.py priority support-chat
```

The comparison with `support-base` matters. A short written rule may already solve the problem. Test on your own scenarios, including follow-ups and topics outside the skill, before deciding which version to use.

Review these ten short conversations side by side. Check whether each model remembers facts, accepts corrections and switches topics without returning another priority label.

```sh
python3 evaluate.py chat inkling-2-mini > before.jsonl
python3 evaluate.py chat support-chat > after.jsonl
```

## Build dedicated converters

For a program that expects only a cron expression or SQL, use `--task-only`. This makes the task the model's permanent system prompt and uses text-only, greedy decoding. Run these commands from this directory.

```sh
ollama train cron "Translate the schedule to a single five-field Unix cron expression. Use numeric weekdays (Sunday = 0). Return the expression only." \
  --from inkling-2-mini --data cron.jsonl --epochs 1 --task-only
ollama run cron "At 8:15 every weekday morning"
# 15 8 * * 1-5

ollama train sqlite "Write a single SQLite SELECT query for the given schema and question. Return only SQL, with no code fences or explanation." \
  --from inkling-2-mini --data sqlite.jsonl --epochs 1 --task-only
ollama run sqlite "CREATE TABLE orders(customer TEXT, amount REAL); Which three customers have spent the most? Return customer and total."
# SELECT customer, SUM(amount) AS total FROM orders GROUP BY customer ORDER BY total DESC LIMIT 3;
```

## How the teacher contributes

We asked `qwen3.5:35b` to generate 48 schedule examples and 32 SQL examples using the same task descriptions. We reviewed the answers and corrected ambiguities. For instance, the teacher put the quarterly month list in the weekday field. We added 83 programmatically labeled schedules and checked that every SQL answer compiles against the schema in its prompt.

To try a cloud teacher on a new task, sign in and supply the teacher explicitly. The task and any unlabeled prompts go to Ollama Cloud and use your account allowance.

```sh
ollama signin
ollama train routes "Choose one tool for the request. Return search_docs, read_issue, or list_releases." \
  --from inkling-2-mini --teacher kimi-k3.1-pro:cloud --save-data routes.jsonl --task-only
```

This trains a first model and saves its examples. For a follow-up run, correct the saved answers and pass the file with `--data routes.jsonl` under a new model name. You can also supply your own prompts. If you give both `--teacher` and `--data`, only prompts missing a response need teacher calls.

## Check the result

Use Python 3 with the standard library. The cron and SQLite test files each contain 16 synthetic cases separate from training. The base receives the same task and answer prefix. The dedicated model uses its saved prompt through normal chat. Both use greedy decoding.

```sh
python3 evaluate.py cron inkling-2-mini
python3 evaluate.py cron cron
python3 evaluate.py sqlite inkling-2-mini
python3 evaluate.py sqlite sqlite
```

The cron check compares the sets of times in each numeric field for the supported schedules. The SQL check compares ordered results on two read-only in-memory databases with the same schema. Never run generated queries against live data without review. These small tests can expose mistakes but cannot establish benchmark leadership.

## Share a model

After evaluation, replace `myname` with your Ollama username and choose which model to publish. A model trained with `--task-only` includes the task. Review it with `ollama show` first.

```sh
ollama cp cron myname/cron:26b
ollama show myname/cron:26b
ollama push myname/cron:26b
```
