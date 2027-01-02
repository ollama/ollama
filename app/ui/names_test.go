//go:build windows || darwin || linux

package ui

import "testing"

// TestSentenceCase checks a model's Title Case title is written as the
// app's titles are, keeping names.
func TestSentenceCase(t *testing.T) {
	for _, c := range []struct{ title, said, want string }{
		{"Eggs Added To List Md", "User: echo eggs >> list.md\nAssistant: Done.", "Eggs added to list md"},
		{"Plan A Trip To Lisbon", "User: plan a trip to Lisbon for me", "Plan a trip to Lisbon"},
		{"Llamas HTML Page Created", "User: make an html page about llamas", "Llamas HTML page created"},
		{"Hello Sam", "User: hi", "Hello Sam"},
		{"What I Do When I'm Bored", "User: what do i do when i'm bored", "What I do when I'm bored"},
		{"Fix the cart total", "User: Fix The Cart", "Fix the cart total"},
		{"Set Up iPhone Backup", "User: set up my iPhone backup", "Set up iPhone backup"},
		{"Plan a Trip to Lisbon", "User: plan a trip to Lisbon", "Plan a trip to Lisbon"},
		{"Comparing Python, Ruby and Go", "User: compare Python, Ruby and Go", "Comparing Python, Ruby and Go"},
		{"Planning Alice's Trip To Lisbon", "User: plan Alice's trip to Lisbon", "Planning Alice's trip to Lisbon"},
		{"Learning C# With Visual Studio", "User: teach me C# with Visual Studio", "Learning C# with Visual Studio"},
		{"List Of Eggs, Milk And Bread", "User: list eggs, milk and bread", "List of eggs, milk and bread"},
	} {
		if got := sentenceCase(c.title, c.said); got != c.want {
			t.Errorf("sentenceCase(%q) = %q, want %q", c.title, got, c.want)
		}
	}
}
