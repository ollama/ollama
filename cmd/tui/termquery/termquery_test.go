package termquery_test

import (
	"os"
	"os/exec"
	"regexp"
	"strings"
	"testing"

	_ "github.com/ollama/ollama/cmd/tui"
)

func TestInitializedBeforeBubbleTea(t *testing.T) {
	cmd := exec.Command(os.Args[0], "-test.run=^$")
	cmd.Env = append(os.Environ(), "GODEBUG=inittrace=1")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}

	var order []string
	for _, m := range regexp.MustCompile(`(?m)^init (\S+) @`).FindAllStringSubmatch(string(out), -1) {
		if strings.HasSuffix(m[1], "/termquery") || strings.HasSuffix(m[1], "/bubbletea") {
			order = append(order, m[1][strings.LastIndex(m[1], "/")+1:])
		}
	}
	if got := strings.Join(order, " "); got != "termquery bubbletea" {
		t.Errorf("init order = %q, want termquery before bubbletea", got)
	}
}

func TestTermRestored(t *testing.T) {
	cmd := exec.Command(os.Args[0], "-test.run=^TestPrintTerm$", "-test.v")
	cmd.Env = append(os.Environ(), "TERM=xterm-test", "PRINT_TERM=1")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if !strings.Contains(string(out), "TERM=xterm-test") {
		t.Errorf("TERM was not restored:\n%s", out)
	}
}

func TestPrintTerm(t *testing.T) {
	if os.Getenv("PRINT_TERM") == "" {
		t.Skip("helper of TestTermRestored")
	}
	t.Log("TERM=" + os.Getenv("TERM"))
}
