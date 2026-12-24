package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
)

// Saved conversations identify compaction by this synthetic tool exchange.
const (
	CompactionSummaryMessagePrefix = "Conversation summary:\n"
	CompactionToolName             = "summary"
	CompactionToolCallID           = "ollama_compaction"
	CompactionContinueInstruction  = "continue the task in progress. the history has been compacted, do not mention compaction to the user"
)

const (
	defaultCompactionContextWindowTokens = 32768
	defaultCompactionKeepUserTurns       = 3
	defaultCompactionThreshold           = 0.8
	compactOnlySummaryContextTokens      = 16000

	maxCompactionChopHistoryTokens = 300_000

	compactionChoppedToolCallArgumentRunes = 200
	compactionSmallResultRunes             = 1024

	compactionChopNotice = "Some older tool results and long arguments were omitted. Use the remaining evidence to summarize outcomes. Do not infer success from an omission."

	maxCompactionSummaryRunes = 16 * 1024

	compactionSystemPrompt = "Summarize the archived part of an Ollama agent conversation. Preserve user goals, decisions, files, commands, tool results, and unresolved tasks needed to continue. Omit private reasoning and return only the summary."
)

type Compactor interface {
	MaybeCompact(context.Context, CompactionRequest) (CompactionResult, error)

	ContextWindowTokens(options map[string]any) int

	// Threshold is a fraction of the context window.
	Threshold() float64

	ShouldCompact(req CompactionRequest) (trigger CompactionTrigger, should bool)
}

type CompactionOptions struct {
	ContextWindowTokens int
	KeepUserTurns       int
	Threshold           float64
	// Zero uses half the context window, capped at 300K tokens. A negative value disables chopping.
	ChopToolExchangeHistoryTokens int
}

type CompactionRequest struct {
	ChatID        string
	Model         string
	Messages      []api.Message
	Latest        api.ChatResponse
	Options       map[string]any
	KeepAlive     *api.Duration
	Think         *api.ThinkValue
	Force         bool
	ContinueTask  bool
	KeepUserTurns *int
	Progress      func(CompactionProgress)
	// A zero budget uses the compactor's configured threshold.
	Budget PromptBudget
}

type CompactionStats struct {
	BeforeTokens int `json:"beforeTokens,omitempty"`
	AfterTokens  int `json:"afterTokens,omitempty"`
	KeptTurns    int `json:"keptTurns,omitempty"`
}

type CompactionResult struct {
	CompactionStats
	Messages  []api.Message
	Compacted bool
	Due       bool
	Summary   string
	Reason    string
	// Chopped describes the archive sent to the summarizer. The retained suffix stays verbatim.
	Chopped bool
}

type SimpleCompactor struct {
	Client  ChatClient
	Options CompactionOptions
}

func (c *SimpleCompactor) MaybeCompact(ctx context.Context, req CompactionRequest) (CompactionResult, error) {
	result := CompactionResult{Messages: req.Messages}
	_, result.Due = c.ShouldCompact(req)
	if !result.Due {
		return result, nil
	}
	if c.Client == nil {
		result.Reason = "compaction is unavailable"
		return result, nil
	}

	keepUserTurns := c.keepUserTurns(req.Options)
	if req.KeepUserTurns != nil {
		keepUserTurns = *req.KeepUserTurns
	}
	prefix, previousSummary, archive, suffix, kept, ok := splitCompactionMessages(req.Messages, keepUserTurns)
	if !ok || len(archive) == 0 {
		result.Reason = "nothing to compact"
		return result, nil
	}

	window := req.Budget.ContextWindow()
	if window <= 0 {
		window = c.ContextWindowTokens(req.Options)
	}
	var chopped bool
	if limit := c.chopHistoryTokens(window); limit >= 0 && estimateMessagesTokens(req.Messages) > limit {
		// Small windows archive even the current turn. Keep its latest results
		// available to the summarizer when there is no verbatim suffix.
		keepResults := 0
		if len(suffix) == 0 {
			keepResults = 2
		}
		archive, chopped = chopArchiveToolExchanges(archive, keepResults)
		result.Chopped = chopped
	}

	summary, err := c.summarize(ctx, req, previousSummary, archive, chopped)
	if err != nil {
		result.Reason = err.Error()
		return result, err
	}
	summary = strings.TrimSpace(summary)
	if summary == "" {
		summary, err = c.summarizeEmptyFallback(ctx, req, previousSummary, archive, chopped)
		if err != nil {
			result.Reason = err.Error()
			return result, err
		}
		summary = strings.TrimSpace(summary)
	}
	if summary == "" {
		result.Reason = "summary was empty"
		return result, nil
	}
	// A short summary can lose the exact diagnostic even when the model
	// saw it. Keep one bounded excerpt with the archived work.
	if chopped {
		for _, msg := range slices.Backward(archive) {
			if msg.Role != "tool" || !strings.HasPrefix(msg.Content, "Error:") {
				continue
			}
			excerpt := truncateRunes(msg.Content, 512)
			note := "\n\nEarlier tool error (may be resolved)\n" + excerpt
			if !strings.Contains(summary, excerpt) && utf8.RuneCountInString(summary)+utf8.RuneCountInString(note) <= maxCompactionSummaryRunes {
				summary += note
			}
			break
		}
	}

	// When the whole active turn was summarized, retain its request before
	// the summary so the model can see both the goal and the work already done.
	compacted := make([]api.Message, 0, len(prefix)+len(suffix)+3)
	compacted = append(compacted, prefix...)
	if req.ContinueTask && len(suffix) == 0 {
		for i := len(archive) - 1; i >= 0; i-- {
			if archive[i].Role == "user" {
				compacted = append(compacted, archive[i])
				break
			}
		}
	}
	compacted = append(compacted, CompactionSummaryMessages(summary, req.ContinueTask)...)
	compacted = append(compacted, suffix...)
	before, after := req.Budget.Estimate(req.Messages), req.Budget.Estimate(compacted)
	if after >= window || after >= before {
		result.Reason = "compaction did not free enough context"
		return result, nil
	}
	result.Messages = compacted
	result.CompactionStats = CompactionStats{BeforeTokens: before, AfterTokens: after, KeptTurns: kept}
	result.Compacted = true
	result.Summary = summary
	return result, nil
}

func (c *SimpleCompactor) ShouldCompact(req CompactionRequest) (CompactionTrigger, bool) {
	if c == nil {
		return "", false
	}
	if req.Force {
		return CompactionTriggerForce, true
	}
	threshold := req.Budget.Threshold()
	if threshold <= 0 {
		threshold = int(float64(c.ContextWindowTokens(req.Options)) * c.Threshold())
		if threshold <= 0 {
			return "", false
		}
	}
	if req.Latest.PromptEvalCount > 0 && req.Latest.PromptEvalCount >= threshold {
		return CompactionTriggerPromptEval, true
	}
	if req.Budget.Estimate(req.Messages) >= threshold {
		return CompactionTriggerEstimate, true
	}
	return "", false
}

func (c *SimpleCompactor) ContextWindowTokens(options map[string]any) int {
	if c == nil {
		return 0
	}
	return ResolveContextWindowTokens(options, c.Options.ContextWindowTokens)
}

func (c *SimpleCompactor) Threshold() float64 {
	if c == nil {
		return 0
	}
	return ResolveCompactionThreshold(c.Options.Threshold)
}

func (c *SimpleCompactor) chopHistoryTokens(window int) int {
	if c.Options.ChopToolExchangeHistoryTokens < 0 {
		return -1
	}
	if c.Options.ChopToolExchangeHistoryTokens > 0 {
		return c.Options.ChopToolExchangeHistoryTokens
	}
	return min(window/2, maxCompactionChopHistoryTokens)
}

func (c *SimpleCompactor) keepUserTurns(options map[string]any) int {
	contextWindow := c.ContextWindowTokens(options)
	if contextWindow > 0 && contextWindow < compactOnlySummaryContextTokens {
		return 0
	}
	if c.Options.KeepUserTurns > 0 {
		return c.Options.KeepUserTurns
	}
	return defaultCompactionKeepUserTurns
}

func ResolveContextWindowTokens(options map[string]any, configured int) int {
	if n := intOption(options, "num_ctx"); n > 0 {
		return n
	}
	if configured > 0 {
		return configured
	}
	return defaultCompactionContextWindowTokens
}

func ResolveCompactionThreshold(configured float64) float64 {
	if configured > 0 {
		return configured
	}
	return defaultCompactionThreshold
}

func (c *SimpleCompactor) summarize(ctx context.Context, req CompactionRequest, previousSummary string, archive []api.Message, chopped bool) (string, error) {
	budget := c.compactionPromptBodyBudgetTokens(req.Options)
	if chopped {
		budget -= ApproximateTokens(utf8.RuneCountInString(compactionChopNotice + "\n\n"))
	}
	body, err := compactionPrompt(previousSummary, archive, budget)
	if err != nil {
		return "", err
	}
	if chopped {
		body = compactionChopNotice + "\n\n" + body
	}

	chatReq := &api.ChatRequest{
		Model: req.Model,
		Messages: []api.Message{
			{
				Role:    "system",
				Content: compactionSystemPrompt,
			},
			{
				Role:    "user",
				Content: body,
			},
		},
		Options: make(map[string]any, len(req.Options)+1),
		Think:   req.Think,
	}
	maps.Copy(chatReq.Options, req.Options)
	delete(chatReq.Options, "stop")
	remaining := c.ContextWindowTokens(req.Options) - estimateMessagesTokens(chatReq.Messages)
	if remaining <= 1 {
		return "", errors.New("no room for the compaction summary in the current context")
	}
	chatReq.Options["num_predict"] = min(maxCompactionSummaryRunes/4, remaining)
	if req.KeepAlive != nil {
		chatReq.KeepAlive = req.KeepAlive
	}

	var summary strings.Builder
	var done bool
	if err := c.Client.Chat(ctx, chatReq, func(response api.ChatResponse) error {
		if response.DoneReason == "length" {
			return errors.New("compaction summary reached the output limit")
		}
		done = response.Done
		summary.WriteString(response.Message.Content)
		if req.Progress != nil {
			tokens := response.EvalCount
			if tokens <= 0 {
				tokens = estimateCompactionTokens(summary.String())
			}
			req.Progress(CompactionProgress{Tokens: tokens})
		}
		return nil
	}); err != nil {
		return "", err
	}
	if !done {
		return "", errors.New("compaction summary stream ended early")
	}
	if utf8.RuneCountInString(summary.String()) > maxCompactionSummaryRunes {
		return "", errors.New("compaction summary was too long")
	}
	return summary.String(), nil
}

func (c *SimpleCompactor) summarizeEmptyFallback(ctx context.Context, req CompactionRequest, previousSummary string, archive []api.Message, chopped bool) (string, error) {
	retry := req
	retry.Think = &api.ThinkValue{Value: false}
	summary, err := c.summarize(ctx, retry, previousSummary, archive, chopped)
	if err == nil {
		return summary, nil
	}
	if !isUnsupportedThinkError(err) {
		return "", err
	}
	if req.Think == nil {
		return "", nil
	}
	retry.Think = nil
	return c.summarize(ctx, retry, previousSummary, archive, chopped)
}

func isUnsupportedThinkError(err error) bool {
	if err == nil {
		return false
	}
	text := strings.ToLower(err.Error())
	if !strings.Contains(text, "think") {
		return false
	}
	var statusErr api.StatusError
	if errors.As(err, &statusErr) && statusErr.StatusCode != 0 {
		return statusErr.StatusCode == http.StatusBadRequest
	}
	return strings.Contains(text, "does not support") || strings.Contains(text, "not supported") || strings.Contains(text, "unsupported")
}

func compactionSummaryMessageForTask(summary string, continueTask bool) string {
	content := CompactionSummaryMessagePrefix + strings.TrimSpace(summary)
	if continueTask {
		content = strings.TrimSpace(content) + "\n\n" + CompactionContinueInstruction
	}
	return content
}

// CompactionSummaryMessages encodes a summary as a matched tool call and result in history.
func CompactionSummaryMessages(summary string, continueTask bool) []api.Message {
	return []api.Message{
		{
			Role: "assistant",
			ToolCalls: []api.ToolCall{{
				ID: CompactionToolCallID,
				Function: api.ToolCallFunction{
					Name: CompactionToolName,
				},
			}},
		},
		{
			Role:       "tool",
			ToolName:   CompactionToolName,
			ToolCallID: CompactionToolCallID,
			Content:    compactionSummaryMessageForTask(summary, continueTask),
		},
	}
}

func textCompactionSummaries(messages []api.Message) []api.Message {
	out := messages[:0]
	for i := 0; i < len(messages); i++ {
		msg := messages[i]
		if IsCompactionToolCall(msg) && i+1 < len(messages) && IsCompactionToolResult(messages[i+1]) {
			i++
			msg = api.Message{Role: "user", Content: messages[i].Content}
		}
		out = append(out, msg)
	}
	return out
}

func (c *SimpleCompactor) compactionPromptBodyBudgetTokens(options map[string]any) int {
	contextWindow := c.ContextWindowTokens(options)
	threshold := int(float64(contextWindow) * c.Threshold())
	if threshold <= 0 {
		return 0
	}
	systemTokens := estimateCompactionTokens("system") + estimateCompactionTokens(compactionSystemPrompt)
	userRoleTokens := estimateCompactionTokens("user")
	budget := threshold - systemTokens - userRoleTokens
	if budget <= 0 {
		return 0
	}
	return budget
}

func estimateCompactionTokens(text string) int {
	text = strings.TrimSpace(text)
	if text == "" {
		return 0
	}
	return ApproximateTokens(len([]rune(text)))
}

func estimateMessagesTokens(messages []api.Message) int {
	var total int
	for _, msg := range messages {
		total += estimateCompactionTokens(msg.Role)
		total += estimateCompactionTokens(msg.Content)
		total += estimateCompactionTokens(msg.Thinking)
		total += estimateCompactionTokens(msg.ToolName)
		total += estimateCompactionTokens(msg.ToolCallID)
		for _, call := range msg.ToolCalls {
			total += estimateCompactionTokens(call.Function.Name)
			total += estimateCompactionTokens(call.Function.Arguments.String())
		}
	}
	return total
}

func estimatePromptTokens(systemPrompt string, messages []api.Message, tools api.Tools, format string) int {
	requestMessages := make([]api.Message, 0, len(messages)+1)
	if system := strings.TrimSpace(systemPrompt); system != "" {
		requestMessages = append(requestMessages, api.Message{Role: "system", Content: system})
	}
	for _, msg := range messages {
		// Image bytes would inflate the text estimate. Image token counts depend on the model.
		msg.Images = nil
		requestMessages = append(requestMessages, sanitizeMessageForRun(msg))
	}

	payload := struct {
		Messages []api.Message   `json:"messages,omitempty"`
		Tools    api.Tools       `json:"tools,omitempty"`
		Format   json.RawMessage `json:"format,omitempty"`
	}{
		Messages: requestMessages,
		Tools:    tools,
	}
	if rawFormat, ok := compactionFormatForEstimate(format); ok {
		payload.Format = rawFormat
	}
	if data, err := json.Marshal(payload); err == nil {
		return estimateCompactionTokens(string(data))
	}

	total := estimateMessagesTokens(requestMessages)
	total += estimateCompactionTokens(tools.String())
	total += estimateCompactionTokens(format)
	return total
}

func (s *Session) checkPreflightPromptBudget(budget PromptBudget, opts RunOptions, messages []api.Message) error {
	if budget.ContextWindow() <= 0 {
		return nil
	}
	estimated := budget.Estimate(messages)
	if estimated < budget.ContextWindow() {
		return nil
	}
	return fmt.Errorf("prompt is too large for the current context (~%d/%d tokens). Reduce the system prompt or message history, compact the conversation, or use a model with a larger context", estimated, budget.ContextWindow())
}

func compactionFormatForEstimate(format string) (json.RawMessage, bool) {
	format = strings.TrimSpace(format)
	if format == "" {
		return nil, false
	}
	if format == "json" {
		return json.RawMessage(`"json"`), true
	}
	if !json.Valid([]byte(format)) {
		return nil, false
	}
	return json.RawMessage(format), true
}

func compactionPrompt(previousSummary string, archive []api.Message, maxTokens int) (string, error) {
	messages := make([]api.Message, 0, len(archive))
	for _, msg := range archive {
		msg.Thinking = ""
		msg.Images = nil
		messages = append(messages, msg)
	}
	// The serialized body includes the previous summary and tool arguments.
	// Fit a private copy and check the actual result before every return.
	for attempt := 0; attempt < 16 && maxTokens > 0; attempt++ {
		body, err := renderCompactionPrompt(previousSummary, messages)
		if err != nil {
			return "", err
		}
		over := estimateCompactionTokens(body) - maxTokens
		if over <= 0 {
			return body, nil
		}
		if attempt == 0 {
			changed := false
			for i, msg := range messages {
				if calls, trimmed := chopToolArguments(msg.ToolCalls); trimmed {
					messages[i].ToolCalls = calls
					changed = true
				}
			}
			if changed {
				continue
			}
		}
		// Reserve space for the truncation marker. Keep the beginning and
		// end of the largest remaining text rather than cutting the JSON.
		largest := &previousSummary
		size := utf8.RuneCountInString(previousSummary)
		for i := range messages {
			if n := utf8.RuneCountInString(messages[i].Content); n > size {
				largest, size = &messages[i].Content, n
			}
		}
		if size == 0 {
			break
		}
		limit := max(size/2, size-over*4-256)
		var trimmed string
		if largest == &previousSummary {
			trimmed = Truncate(previousSummary, TruncateConfig{MaxRunes: limit, HeadTail: true, HeadPct: 75, Label: "previous summary"})
		} else {
			trimmed = truncateToolResultContentTo(*largest, limit)
		}
		if utf8.RuneCountInString(trimmed) >= size {
			break
		}
		*largest = trimmed
	}
	return "", fmt.Errorf("compaction prompt cannot fit in the available budget of %d tokens", max(0, maxTokens))
}

func renderCompactionPrompt(previousSummary string, messages []api.Message) (string, error) {
	payload, err := json.MarshalIndent(messages, "", "  ")
	if err != nil {
		return "", fmt.Errorf("marshal compaction messages: %w", err)
	}

	var b strings.Builder
	if strings.TrimSpace(previousSummary) != "" {
		b.WriteString("Previous summary:\n")
		b.WriteString(strings.TrimSpace(previousSummary))
		b.WriteString("\n\n")
	}
	b.WriteString("Messages to archive as JSON:\n")
	b.Write(payload)
	return b.String(), nil
}

// Copy the argument maps so fitting the summary never alters a saved tool call.
func chopToolArguments(calls []api.ToolCall) ([]api.ToolCall, bool) {
	var trimmed []api.ToolCall
	for i, call := range calls {
		args := api.NewToolCallFunctionArguments()
		changed := false
		for key, value := range call.Function.Arguments.All() {
			text, ok := value.(string)
			if !ok {
				// Edits can be arrays of objects containing long replacements.
				data, err := json.Marshal(value)
				if err == nil {
					text = string(data)
				}
			}
			if utf8.RuneCountInString(text) > compactionChoppedToolCallArgumentRunes {
				value = Truncate(text, TruncateConfig{MaxRunes: compactionChoppedToolCallArgumentRunes, Label: "tool argument"})
				changed = true
			}
			args.Set(key, value)
		}
		if changed {
			if trimmed == nil {
				trimmed = slices.Clone(calls)
			}
			trimmed[i].Function.Arguments = args
		}
	}
	return trimmed, trimmed != nil
}

// Chop a copy for the summarizer so the caller retains the original tool exchanges.
func chopArchiveToolExchanges(archive []api.Message, keepResults int) ([]api.Message, bool) {
	chopped := slices.Clone(archive)
	didChop := false
	for i, msg := range slices.Backward(archive) {
		if IsCompactionToolResult(msg) || isCompactionToolCall(msg) {
			continue
		}
		if msg.Role == "tool" {
			if keepResults > 0 {
				keepResults--
				continue
			}
			// toolFailed puts the failure first, even if its output was truncated.
			if strings.HasPrefix(msg.Content, "Error:") || utf8.RuneCountInString(msg.Content) <= compactionSmallResultRunes {
				continue
			}
			msg.Content = truncateToolResultContentTo(msg.Content, 0)
			didChop = true
		}
		if calls, trimmed := chopToolArguments(msg.ToolCalls); trimmed {
			msg.ToolCalls = calls
			didChop = true
		}
		chopped[i] = msg
	}
	return chopped, didChop
}

func splitCompactionMessages(messages []api.Message, keepUserTurns int) (prefix []api.Message, previousSummary string, archive []api.Message, suffix []api.Message, keptUserTurns int, ok bool) {
	if keepUserTurns < 0 {
		keepUserTurns = defaultCompactionKeepUserTurns
	}

	start := 0
	for start < len(messages) && messages[start].Role == "system" && !isCompactionSummary(messages[start]) {
		prefix = append(prefix, messages[start])
		start++
	}

	candidates := make([]api.Message, 0, len(messages)-start)
	for i := start; i < len(messages); i++ {
		msg := messages[i]
		if isCompactionSummary(msg) {
			previousSummary = CompactionSummaryText(msg.Content)
			continue
		}
		if isCompactionToolCall(msg) {
			if i+1 < len(messages) && isCompactionSummary(messages[i+1]) {
				previousSummary = CompactionSummaryText(messages[i+1].Content)
				i++
			}
			continue
		}
		candidates = append(candidates, msg)
	}

	userTurnIndexes := make([]int, 0, keepUserTurns)
	for i := len(candidates) - 1; i >= 0; i-- {
		if candidates[i].Role == "user" {
			userTurnIndexes = append(userTurnIndexes, i)
		}
	}
	keptUserTurns = keepUserTurns
	if len(userTurnIndexes) <= keptUserTurns {
		keptUserTurns = len(userTurnIndexes) - 1
	}
	if keptUserTurns < 0 {
		keptUserTurns = 0
	}

	suffixStart := len(candidates)
	if keptUserTurns > 0 {
		suffixStart = userTurnIndexes[keptUserTurns-1]
	}
	if suffixStart <= 0 || len(candidates[:suffixStart]) == 0 {
		return prefix, previousSummary, nil, nil, keptUserTurns, false
	}

	return prefix, previousSummary, candidates[:suffixStart], candidates[suffixStart:], keptUserTurns, true
}

func isCompactionToolName(name string) bool {
	return name == CompactionToolName
}

func isCompactionSummary(msg api.Message) bool {
	return (msg.Role == "user" || msg.Role == "system" || (msg.Role == "tool" && isCompactionToolName(msg.ToolName))) &&
		strings.HasPrefix(msg.Content, CompactionSummaryMessagePrefix)
}

func IsCompactionSummary(msg api.Message) bool {
	return isCompactionSummary(msg)
}

func CompactionSummaryContent(msg api.Message) (string, bool) {
	if !isCompactionSummary(msg) {
		return "", false
	}
	return CompactionSummaryText(msg.Content), true
}

func IsCompactionToolResult(msg api.Message) bool {
	return msg.Role == "tool" && (isCompactionToolName(msg.ToolName) || msg.ToolCallID == CompactionToolCallID)
}

func IsCompactionToolCall(msg api.Message) bool {
	return isCompactionToolCall(msg)
}

func isCompactionToolCall(msg api.Message) bool {
	if msg.Role != "assistant" {
		return false
	}
	for _, call := range msg.ToolCalls {
		if isCompactionToolName(call.Function.Name) {
			return true
		}
	}
	return false
}

// CompactionSummaryText strips the history prefix and continuation instruction for display.
func CompactionSummaryText(content string) string {
	return strings.TrimSpace(strings.TrimSuffix(
		strings.TrimSpace(strings.TrimPrefix(content, CompactionSummaryMessagePrefix)),
		CompactionContinueInstruction,
	))
}

func intOption(options map[string]any, key string) int {
	if options == nil {
		return 0
	}
	switch v := options[key].(type) {
	case int:
		return v
	case int64:
		return int(v)
	case float64:
		return int(v)
	case float32:
		return int(v)
	case json.Number:
		n, _ := v.Int64()
		return int(n)
	default:
		return 0
	}
}
