package gateway

import (
	"strings"
	"testing"
)

// Claude Code 2.1.332's batching reminder, which it sends Fable 5.1 and
// Mythos 5.1: a {role: "system"} message after the last boundary of each
// request, taken out of the next one (messageParts).
const batchingReminder = `{"role":"system","content":"First privately list what you need next; then request every item that doesn't depend on another's result in this one response."}`

// claudeCodeRequest is a Messages request as Claude Code sends it, its
// messages given as JSON.
func claudeCodeRequest(t *testing.T, msgs ...string) *Request {
	t.Helper()
	req, err := parseAnthropic([]byte(`{"model":"claude-mythos-5-1","max_tokens":64000,"system":"You are Claude Code.","messages":[` + strings.Join(msgs, ",") + `]}`))
	if err != nil {
		t.Fatal(err)
	}
	return req
}

const (
	noticeAsk     = `{"role":"user","content":[{"type":"text","text":"run the tests"}]}`
	noticeCall1   = `{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"Bash","input":{"command":"make test"}}]}`
	noticeResult1 = `{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"1 failed"}]}`
	noticeCall2   = `{"role":"assistant","content":[{"type":"tool_use","id":"toolu_2","name":"Read","input":{"file_path":"/repo/a_test.go"}}]}`
	noticeResult2 = `{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_2","content":"package a"}]}`
	noticeReply   = `{"role":"assistant","content":[{"type":"text","text":"The test expects 2."}]}`
	noticeNext    = `{"role":"user","content":[{"type":"text","text":"fix it"}]}`
)

// Tool results whose request no longer carries the notice the request
// before ended with go on in the run that made the calls, which heard that
// request: the conversation is the one it holds.
func TestClaudeToolResultsGoOnPastTheNoticeTheClientTookOut(t *testing.T) {
	before := claudeCodeRequest(t, noticeAsk, noticeCall1, noticeResult1, batchingReminder)
	if got := before.Messages[len(before.Messages)-1].Role; got != "system" {
		t.Fatalf("the notice reads as role %q, want system", got)
	}
	r := &subscriptionRun{}
	r.heard(before.Messages)
	now := claudeCodeRequest(t, noticeAsk, noticeCall1, noticeResult1, noticeCall2, noticeResult2, batchingReminder)
	if !r.follows(now.Messages) {
		t.Fatal("the run's conversation, the notice taken out, was not the one the request goes on from")
	}
	// the conversation itself changed is still another one
	other := claudeCodeRequest(t, noticeAsk, noticeCall1, strings.Replace(noticeResult1, "1 failed", "all passed", 1), noticeCall2, noticeResult2, batchingReminder)
	if r.follows(other.Messages) {
		t.Fatal("a request whose tool result changed went on in the run")
	}
}

// The next turn finds the run its reply ended in: ended keeps it under the
// conversation that turn heard and the reply, and the next request carries
// that reply without the notice before it.
func TestClaudeNextTurnFindsTheRunPastTheNotice(t *testing.T) {
	turn := claudeCodeRequest(t, noticeAsk, noticeCall1, noticeResult1, batchingReminder)
	reply := claudeCodeRequest(t, noticeReply).Messages[0]
	kept := turnKey("claude/me", turn, append(turn.Messages, reply))
	next := claudeCodeRequest(t, noticeAsk, noticeCall1, noticeResult1, noticeReply, noticeNext, batchingReminder)
	key, since := nextTurn(next, "claude/me")
	if key != kept {
		t.Fatal("the next turn's key is not the one its run was kept under")
	}
	if len(since) != 2 || since[0].Role != "user" || since[1].Role != "system" {
		t.Fatalf("the turn's messages: %+v, want the user's and the notice", since)
	}
}
