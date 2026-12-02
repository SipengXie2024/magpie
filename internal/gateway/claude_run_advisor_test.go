package gateway

import (
	"encoding/json"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/tidwall/gjson"

	"github.com/yetone/magpie/internal/provider"
	"github.com/yetone/magpie/internal/usage"
)

// The advisor's call and its sealed result as Anthropic's server writes
// them in the assistant's message (Claude Code 2.1.333's transcript, the
// encrypted advice cut short).
const (
	servedAdvisorCall   = `{"type":"server_tool_use","id":"srvtoolu_01Adv","name":"advisor","input":{}}`
	servedAdvisorResult = `{"type":"advisor_tool_result","tool_use_id":"srvtoolu_01Adv","content":{"type":"advisor_redacted_result","encrypted_content":"EqQBCkgIBxABGAIqQ"}}`
)

// runAdvisorSetup saves a Claude subscription's provider whose models
// include the advisor's, and returns it.
func runAdvisorSetup(t *testing.T) provider.Provider {
	t.Helper()
	fresh(t)
	p := provider.Provider{ID: "sub", Name: "Sub", Key: "k", Anthropic: "http://127.0.0.1:9", Models: []string{"claude-opus-5-5", "claude-fable-5-2"}}
	if err := provider.Save(p); err != nil {
		t.Fatal(err)
	}
	return p
}

// advisedHistory is advisorTurn with a reply that called the advisor and a
// client tool, and that tool's result: the turn after it, as Claude Code
// sends it.
func advisedHistory(t *testing.T, model, advisor string, served bool) string {
	t.Helper()
	var body map[string]any
	if err := json.Unmarshal([]byte(advisorTurn(model, advisor)), &body); err != nil {
		t.Fatal(err)
	}
	reply := []any{json.RawMessage(`{"type":"text","text":"Let me ask."}`)}
	if served {
		reply = append(reply, json.RawMessage(servedAdvisorCall), json.RawMessage(servedAdvisorResult))
	}
	reply = append(reply, json.RawMessage(`{"type":"text","text":"Reading it."}`),
		json.RawMessage(`{"type":"tool_use","id":"toolu_01Read","name":"Read","input":{"file_path":"/a"}}`))
	body["messages"] = append(body["messages"].([]any),
		map[string]any{"role": "assistant", "content": reply},
		map[string]any{"role": "user", "content": []any{map[string]any{"type": "tool_result", "tool_use_id": "toolu_01Read", "content": "a"}}})
	b, err := json.Marshal(body)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// Claude Code's advisor through a Claude subscription, its model a Claude
// model of the same subscription: the run's own Claude Code declares
// Anthropic's advisor (RunAdvisor) by the model's tier alias, the newest
// of that family it knows, so magpie offers no advisor tool of its own and
// asks no model. The advisor's call and result the client
// echoes stay in the reply's message, whole, and the conversation a run is
// matched by is the one without them: a side request after an advisor
// call (Claude Code's agent summary) goes on in a branch of the run, where
// the result read as a user message of its own had cut the reply in two
// and the run was told the whole conversation anew.
func TestBridgeRequestAsksTheRunsOwnAdvisor(t *testing.T) {
	p := runAdvisorSetup(t)
	r := httptest.NewRequest("POST", "/v1/messages", nil)
	r = r.WithContext(withRunAdvisor(r.Context(), p))
	req, err := bridgeRequest(r, provider.Anthropic, "Claude Code", []byte(advisedHistory(t, "sub/claude-opus-5-5", "sub/claude-fable-5-2[1m]", true)))
	if err != nil {
		t.Fatal(err)
	}
	if req.RunAdvisor != "fable" || req.Advisor != "" {
		t.Fatalf("run advisor %q, magpie's %q", req.RunAdvisor, req.Advisor)
	}
	if words := allText(req); !strings.Contains(words, advisorNote) || strings.Contains(words, advisorGone) {
		t.Fatalf("the advisor's instructions were changed:\n%s", words)
	}
	var assistants int
	var served []string
	for _, m := range req.Messages {
		if m.Role == "assistant" {
			assistants++
		}
		for _, pt := range m.Parts {
			switch {
			case pt.Kind == ServerBlock:
				served = append(served, string(pt.Sealed))
			case pt.Kind == ToolCall && pt.Name == advisorTool, pt.Kind == ToolResult && pt.CallID != "toolu_01Read":
				t.Fatalf("the advisor was read as a tool of the model's: %+v", pt)
			}
		}
	}
	if assistants != 1 || len(served) != 2 || served[0] != servedAdvisorCall || served[1] != servedAdvisorResult {
		t.Fatalf("%d assistant messages, served blocks %q", assistants, served)
	}
	plain, err := bridgeRequest(r, provider.Anthropic, "Claude Code", []byte(advisedHistory(t, "sub/claude-opus-5-5", "sub/claude-fable-5-2[1m]", false)))
	if err != nil {
		t.Fatal(err)
	}
	if historyKey(req.Messages) != historyKey(plain.Messages) {
		t.Fatal("the advisor's blocks changed the conversation a run is matched by")
	}

	// without a subscription's run, or with an advisor of another
	// provider's, magpie runs it as before
	other := httptest.NewRequest("POST", "/v1/messages", nil)
	req, err = bridgeRequest(other, provider.Anthropic, "Claude Code", []byte(advisedHistory(t, "sub/claude-opus-5-5", "sub/claude-fable-5-2", true)))
	if err != nil {
		t.Fatal(err)
	}
	if req.RunAdvisor != "" || req.Advisor != "sub/claude-fable-5-2" {
		t.Fatalf("outside a run: run advisor %q, magpie's %q", req.RunAdvisor, req.Advisor)
	}
}

// The run's settings name the advisor's model when it asks Anthropic's,
// and nothing else changes.
func TestClaudeCLIArgsAdvisorModel(t *testing.T) {
	settings := func(args []string) string {
		for i, a := range args {
			if a == "--settings" {
				return args[i+1]
			}
		}
		t.Fatalf("no --settings in %q", args)
		return ""
	}
	with := settings(claudeCLIArgs("claude-opus-5-5", `{}`, "", false, "claude-fable-5-2"))
	if got := gjson.Get(with, "advisorModel").String(); got != "claude-fable-5-2" {
		t.Fatalf("advisorModel %q in %s", got, with)
	}
	if without := settings(claudeCLIArgs("claude-opus-5-5", `{}`, "", false, "")); without != claudeRunSettings {
		t.Fatalf("settings without an advisor: %s", without)
	}
	var a, b map[string]any
	if json.Unmarshal([]byte(with), &a) != nil || json.Unmarshal([]byte(claudeRunSettings), &b) != nil {
		t.Fatal("settings are not JSON")
	}
	delete(a, "advisorModel")
	if !reflect.DeepEqual(a, b) {
		t.Fatalf("settings with an advisor: %s", with)
	}
}

// The run's reply calls Anthropic's advisor: its call and sealed result go
// to the client whole, as the server wrote them, whether the run's
// message is streamed or written whole, and the client is told no call of
// its own.
func TestClaudeRunTellsAnthropicsAdvisorWhole(t *testing.T) {
	check := func(t *testing.T, raw string) {
		t.Helper()
		var call, result int
		for _, l := range strings.Split(raw, "\n") {
			data, ok := strings.CutPrefix(l, "data: ")
			if !ok {
				continue
			}
			b := gjson.Get(data, "content_block")
			switch {
			case b.Get("type").String() == "server_tool_use" && b.Get("name").String() == advisorTool:
				call++
				if b.Get("id").String() != "srvtoolu_01Adv" {
					t.Fatalf("the call's id: %s", b.Raw)
				}
			case b.Get("type").String() == "advisor_tool_result":
				result++
				if b.Raw != servedAdvisorResult {
					t.Fatalf("the result was changed: %s", b.Raw)
				}
			case b.Get("type").String() == "tool_use":
				t.Fatalf("the client was told a call of its own:\n%s", raw)
			case gjson.Get(data, "delta.type").String() == "input_json_delta" && gjson.Get(data, "delta.partial_json").String() != "":
				t.Fatalf("the advisor's input went on as a delta:\n%s", raw)
			}
		}
		if call != 1 || result != 1 {
			t.Fatalf("told %d calls and %d results:\n%s", call, result, raw)
		}
	}
	t.Run("whole", func(t *testing.T) {
		c := newTUICalls(t)
		first := c.run.segment
		c.write(tuiRow("msg_w", `{"type":"text","text":"Let me ask."},`+servedAdvisorCall+`,`+servedAdvisorResult+`,{"type":"text","text":"Done."}`, "end_turn", 9), tuiDone)
		text, calls, stop, _, raw := c.reply(first)
		if len(calls) != 0 || stop != "end_turn" || !strings.Contains(text, "Done.") {
			t.Fatalf("the reply %q %v %q:\n%s", text, calls, stop, raw)
		}
		check(t, raw)
	})
	t.Run("streamed", func(t *testing.T) {
		c := newTUICalls(t)
		first := c.run.segment
		ev := func(e string) string { return `{"type":"stream_event","event":` + e + `}` }
		c.write(
			ev(`{"type":"message_start","message":{"id":"msg_s","model":"claude-opus-5-5","usage":{"input_tokens":2,"output_tokens":1}}}`),
			ev(`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`),
			ev(`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Let me ask."}}`),
			ev(`{"type":"content_block_stop","index":0}`),
			ev(`{"type":"content_block_start","index":1,"content_block":`+servedAdvisorCall+`}`),
			ev(`{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{}"}}`),
			ev(`{"type":"content_block_stop","index":1}`),
			ev(`{"type":"content_block_start","index":2,"content_block":`+servedAdvisorResult+`}`),
			ev(`{"type":"content_block_stop","index":2}`),
			ev(`{"type":"content_block_start","index":3,"content_block":{"type":"text","text":""}}`),
			ev(`{"type":"content_block_delta","index":3,"delta":{"type":"text_delta","text":"Done."}}`),
			ev(`{"type":"content_block_stop","index":3}`),
			ev(`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":9,"iterations":[{"type":"message","input_tokens":2,"output_tokens":3},{"type":"advisor_message","model":"claude-fable-5-2","input_tokens":500,"output_tokens":40},{"type":"message","input_tokens":2,"output_tokens":6}]}}`),
			ev(`{"type":"message_stop"}`),
			tuiDone)
		text, calls, stop, _, raw := c.reply(first)
		if len(calls) != 0 || stop != "end_turn" || !strings.Contains(text, "Done.") {
			t.Fatalf("the reply %q %v %q:\n%s", text, calls, stop, raw)
		}
		check(t, raw)
	})
}

// The run's usage lists the advisor's calls Anthropic's server made
// (iterations): each is a usage row of the advisor's model of its own
// (advisorRows), as on a relayed request.
func TestClaudeRunUsageCountsTheAdvisor(t *testing.T) {
	var u cliUsage
	if err := json.Unmarshal([]byte(`{"input_tokens":4,"output_tokens":9,"cache_read_input_tokens":100,"output_tokens_details":{"thinking_tokens":3},"iterations":[{"type":"message","input_tokens":2,"output_tokens":3},{"type":"advisor_message","model":"claude-fable-5-2","input_tokens":500,"output_tokens":40}]}`), &u); err != nil {
		t.Fatal(err)
	}
	g := u.gateway()
	if g.Input != 4 || g.Output != 9 || g.CacheRead != 100 || g.Reasoning != 3 {
		t.Fatalf("the run's own counts: %+v", g)
	}
	rows := advisorRows(usage.Record{Provider: "claude"}, g)
	if len(rows) != 1 || rows[0].Served != "claude-fable-5-2" || rows[0].Input != 500 || rows[0].Output != 40 {
		t.Fatalf("advisor rows %+v", rows)
	}
}

// A run whose Claude Code declares Anthropic's advisor is offered no
// advisor tool of magpie's, yet its model may call one by the run's MCP
// name (a Haiku did, 2026-12-01). That call is no tool of the client's:
// its Claude Code answers "No such tool available", and the reply goes on
// in its next message, Anthropic's advisor called there. Handed over, the
// client answered it so, the result found no run waiting, and the turn
// was cut.
func TestClaudeRunGuessedAdvisorToolIsNotTheClients(t *testing.T) {
	c := newTUICalls(t)
	c.run.mu.Lock()
	c.run.tools = map[string]bool{"Read": true}
	c.run.mu.Unlock()
	first := c.run.segment
	c.write(
		tuiRow("msg_g", `{"type":"tool_use","id":"toolu_guess","name":"mcp__magpie__advisor","input":{}}`, "tool_use", 3),
		tuiRow("msg_n", `{"type":"text","text":"Asking it."},`+servedAdvisorCall+`,`+servedAdvisorResult+`,{"type":"text","text":"Done."}`, "end_turn", 9),
		tuiDone)
	text, calls, stop, _, raw := c.reply(first)
	if len(calls) != 0 || stop != "end_turn" || !strings.Contains(text, "Done.") {
		t.Fatalf("the reply %q %v %q:\n%s", text, calls, stop, raw)
	}
	if !strings.Contains(raw, `"advisor_tool_result"`) {
		t.Fatalf("Anthropic's advisor was not told:\n%s", raw)
	}
}

// The run's advisor is the tier of the model the client named, by Claude
// Code's alias: an older version (the fable tier's Fable 5.1, whose limit
// was spent) is asked as fable, the newest Fable the run's Claude Code
// knows, and a release keeps it up to date with no setting changed. A
// Claude model of no tier goes by its id.
func TestBridgeRequestRunAdvisorByItsTier(t *testing.T) {
	fresh(t)
	p := provider.Provider{ID: "sub", Name: "Sub", Key: "k", Anthropic: "http://127.0.0.1:9", Models: []string{"claude-opus-5-5", "claude-fable-5-1", "claude-mythos-5-1"}}
	if err := provider.Save(p); err != nil {
		t.Fatal(err)
	}
	r := httptest.NewRequest("POST", "/v1/messages", nil)
	r = r.WithContext(withRunAdvisor(r.Context(), p))
	for _, c := range []struct{ advisor, want string }{
		{"sub/claude-fable-5-1[1m]", "fable"},
		{"sub/claude-opus-5-5", "opus"},
		{"claude-fable-5-1", "fable"},
		{"sub/claude-mythos-5-1", "claude-mythos-5-1"},
	} {
		req, err := bridgeRequest(r, provider.Anthropic, "Claude Code", []byte(advisedHistory(t, "sub/claude-opus-5-5", c.advisor, false)))
		if err != nil {
			t.Fatal(err)
		}
		if req.RunAdvisor != c.want {
			t.Errorf("advisor %s: the run asks %q, want %q", c.advisor, req.RunAdvisor, c.want)
		}
	}
}
