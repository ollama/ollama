package cmd

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/ollama/ollama/api"
)

type trainExample struct {
	Prompt   string `json:"prompt"`
	Response string `json:"response,omitempty"`
}

func readTrainData(path string) ([]trainExample, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var rows []trainExample
	seen := make(map[string]int)
	s := bufio.NewScanner(f)
	s.Buffer(nil, 1024*1024)
	for line := 1; s.Scan(); line++ {
		if len(strings.TrimSpace(s.Text())) == 0 {
			continue
		}
		var row trainExample
		if err := json.Unmarshal(s.Bytes(), &row); err != nil {
			return nil, fmt.Errorf("%s:%d: %w", path, line, err)
		}
		row.Prompt = strings.TrimSpace(row.Prompt)
		row.Response = strings.TrimSpace(row.Response)
		if row.Prompt == "" {
			return nil, fmt.Errorf("%s:%d: missing prompt", path, line)
		}
		if previous := seen[row.Prompt]; previous != 0 {
			return nil, fmt.Errorf("%s:%d: duplicate prompt from line %d", path, line, previous)
		}
		seen[row.Prompt] = line
		rows = append(rows, row)
	}
	if err := s.Err(); err != nil {
		return nil, fmt.Errorf("reading %s: %w", path, err)
	}
	if len(rows) < 2 {
		return nil, fmt.Errorf("%s: provide at least two distinct prompts for training and evaluation", path)
	}
	return rows, nil
}

func writeTrainData(path string, rows []trainExample) error {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(f)
	for _, row := range rows {
		if err := enc.Encode(row); err != nil {
			f.Close()
			return err
		}
	}
	return f.Close()
}

func (o *trainOptions) teach(ctx context.Context, client *api.Client, task string, rows []trainExample, out io.Writer) ([]trainExample, error) {
	if len(rows) > 0 {
		for i, row := range rows {
			if row.Response != "" {
				continue
			}
			fmt.Fprintf(out, "%s answering prompt %d/%d\n", o.teacher, i+1, len(rows))
			answer, err := teacherAnswer(ctx, client, o.teacher, task, row.Prompt)
			if err != nil {
				return nil, fmt.Errorf("prompt %d: %w", i+1, err)
			}
			rows[i].Response = answer
		}
		return rows, nil
	}

	// Ask for a few pairs per call. Cloud teachers may not support JSON
	// schema enforcement, so validate their final text before training.
	instruction := `Generate diverse, realistic examples for training a small model on the user's task.
Include common cases and edge cases. Each prompt is a standalone user input.
Each response is the correct, concise final answer, following the task exactly.
Omit reasoning. Return only a JSON array of objects with string fields "prompt" and "response".`
	if !o.taskOnly {
		instruction += `
The student remains a general chat assistant. It will not see the task description.
Make each user request explicit about the skill and desired output. Include natural questions about the task, explanations and corrections where applicable.`
	}
	seen := make(map[string]bool)
	for batch := 1; len(rows) < o.examples; batch++ {
		n := min(8, o.examples-len(rows))
		fmt.Fprintf(out, "%s generating examples %d-%d/%d\n", o.teacher, len(rows)+1, len(rows)+n, o.examples)
		prompt := fmt.Sprintf("Task: %s\nGenerate exactly %d examples for batch %d.", task, n, batch)
		if len(rows) > 0 {
			previous, _ := json.Marshal(rows[max(0, len(rows)-8):])
			prompt += "\nUse different inputs from these previous examples: " + string(previous)
		}
		answer, err := teacherAnswer(ctx, client, o.teacher, instruction, prompt)
		if err != nil {
			return nil, err
		}
		answer = strings.TrimPrefix(answer, "```json")
		answer = strings.TrimPrefix(answer, "```")
		answer = strings.TrimSuffix(answer, "```")
		var pairs []trainExample
		if err := json.Unmarshal([]byte(answer), &pairs); err != nil {
			return nil, fmt.Errorf("%s returned invalid example JSON: %w", o.teacher, err)
		}
		if len(pairs) != n {
			return nil, fmt.Errorf("%s returned %d examples, expected %d", o.teacher, len(pairs), n)
		}
		for _, pair := range pairs {
			pair.Prompt = strings.TrimSpace(pair.Prompt)
			pair.Response = strings.TrimSpace(pair.Response)
			if pair.Prompt == "" || pair.Response == "" || seen[pair.Prompt] {
				return nil, fmt.Errorf("%s returned an empty example or duplicate prompt at example %d", o.teacher, len(rows)+1)
			}
			seen[pair.Prompt] = true
			rows = append(rows, pair)
		}
	}
	return rows, nil
}

func teacherAnswer(ctx context.Context, client *api.Client, teacher, system, prompt string) (string, error) {
	var messages []api.Message
	if system != "" {
		messages = append(messages, api.Message{Role: "system", Content: system})
	}
	messages = append(messages, api.Message{Role: "user", Content: prompt})
	var answer string
	err := client.Chat(ctx, &api.ChatRequest{
		Model:    teacher,
		Messages: messages,
		Stream:   new(false),
		Truncate: new(false),
	}, func(resp api.ChatResponse) error {
		if !resp.Done || (resp.DoneReason != "" && resp.DoneReason != "stop") || len(resp.Message.ToolCalls) > 0 {
			return fmt.Errorf("incomplete teacher response (done_reason %q)", resp.DoneReason)
		}
		answer = strings.TrimSpace(resp.Message.Content)
		return nil
	})
	if err != nil {
		var auth api.AuthorizationError
		if errors.As(err, &auth) {
			return "", fmt.Errorf("sign in with 'ollama signin' to use %s: %w", teacher, err)
		}
		return "", fmt.Errorf("teacher %s: %w", teacher, err)
	}
	if answer == "" {
		return "", fmt.Errorf("teacher %s returned no answer", teacher)
	}
	return answer, nil
}
