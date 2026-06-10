package parsers

import (
	"testing"

	"github.com/ollama/ollama/api"
)

// Model output begins inside <|START_THINKING|> when reasoning is on (the
// generation prompt ends with that tag).

func cohereAddAll(t *testing.T, p *CohereParser, chunks []string) (content, thinking string, calls []api.ToolCall) {
	t.Helper()
	for i, c := range chunks {
		done := i == len(chunks)-1
		ct, th, tc, err := p.Add(c, done)
		if err != nil {
			t.Fatal(err)
		}
		content += ct
		thinking += th
		calls = append(calls, tc...)
	}
	return content, thinking, calls
}

func TestCohereParseThinkingThenText(t *testing.T) {
	p := &CohereParser{}
	p.Init(nil, nil, nil)

	content, thinking, calls := cohereAddAll(t, p, []string{
		"Let me think", " about this.<|END_THINKING|>",
		"<|START_TEXT|>Hello", " world!<|END_TEXT|>",
	})
	if thinking != "Let me think about this." {
		t.Errorf("thinking = %q", thinking)
	}
	if content != "Hello world!" {
		t.Errorf("content = %q", content)
	}
	if len(calls) != 0 {
		t.Errorf("unexpected calls: %v", calls)
	}
}

func TestCohereParseSplitTags(t *testing.T) {
	p := &CohereParser{}
	p.Init(nil, nil, nil)

	// Tags split across chunk boundaries must not leak into output.
	content, thinking, _ := cohereAddAll(t, p, []string{
		"think<|END_TH", "INKING|><|STAR", "T_TEXT|>ans", "wer<|END_", "TEXT|>",
	})
	if thinking != "think" {
		t.Errorf("thinking = %q", thinking)
	}
	if content != "answer" {
		t.Errorf("content = %q", content)
	}
}

func TestCohereParseToolCall(t *testing.T) {
	p := &CohereParser{}
	p.Init(nil, nil, nil)

	content, thinking, calls := cohereAddAll(t, p, []string{
		"plan<|END_THINKING|><|START_ACTION|>[\n",
		`    {"tool_call_id": "0", "tool_name": "get_weather", "parameters": {"city": "Paris"}},`,
		`    {"tool_call_id": "1", "tool_name": "get_time", "parameters": {}}`,
		"\n]<|END_ACTION|>",
	})
	if thinking != "plan" {
		t.Errorf("thinking = %q", thinking)
	}
	if content != "" {
		t.Errorf("content = %q", content)
	}
	if len(calls) != 2 {
		t.Fatalf("calls = %d, want 2", len(calls))
	}
	if calls[0].Function.Name != "get_weather" || calls[1].Function.Name != "get_time" {
		t.Errorf("call names = %q, %q", calls[0].Function.Name, calls[1].Function.Name)
	}
	if v, ok := calls[0].Function.Arguments.Get("city"); !ok || v != "Paris" {
		t.Errorf("call 0 city = %v %v", v, ok)
	}
	if calls[0].Function.Index != 0 || calls[1].Function.Index != 1 {
		t.Errorf("call indices = %d, %d", calls[0].Function.Index, calls[1].Function.Index)
	}
}

func TestCohereParseReasoningOff(t *testing.T) {
	p := &CohereParser{}
	think := &api.ThinkValue{Value: false}
	p.Init(nil, nil, think)

	content, thinking, _ := cohereAddAll(t, p, []string{
		"<|START_TEXT|>direct answer<|END_TEXT|>",
	})
	if thinking != "" {
		t.Errorf("thinking = %q", thinking)
	}
	if content != "direct answer" {
		t.Errorf("content = %q", content)
	}
}

func TestCohereParseBareContent(t *testing.T) {
	// Models occasionally skip the START_TEXT wrapper; treat raw text after
	// thinking as content.
	p := &CohereParser{}
	p.Init(nil, nil, nil)

	content, thinking, _ := cohereAddAll(t, p, []string{
		"thought<|END_THINKING|>", "Just plain text", " output",
	})
	if thinking != "thought" {
		t.Errorf("thinking = %q", thinking)
	}
	if content != "Just plain text output" {
		t.Errorf("content = %q", content)
	}
}

func TestCohereParseEndOfTurnWithoutEndText(t *testing.T) {
	p := &CohereParser{}
	p.Init(nil, nil, nil)

	content, _, _ := cohereAddAll(t, p, []string{
		"t<|END_THINKING|><|START_TEXT|>answer<|END_OF_TURN_TOKEN|>",
	})
	if content != "answer" {
		t.Errorf("content = %q", content)
	}
}

func TestCohereParsePrefillContinuation(t *testing.T) {
	p := &CohereParser{}
	last := &api.Message{Role: "assistant", Content: "partial"}
	p.Init(nil, last, nil)

	content, thinking, _ := cohereAddAll(t, p, []string{" continued<|END_TEXT|>"})
	if thinking != "" {
		t.Errorf("thinking = %q", thinking)
	}
	if content != " continued" {
		t.Errorf("content = %q", content)
	}
}

func TestCohereParserRegistered(t *testing.T) {
	p := ParserForName("cohere")
	if p == nil {
		t.Fatal("cohere parser not registered")
	}
	if !p.HasToolSupport() || !p.HasThinkingSupport() {
		t.Error("cohere parser should support tools and thinking")
	}
}
