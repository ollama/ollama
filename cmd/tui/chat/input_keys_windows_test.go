package chat

import "testing"

func TestConsoleKeys(t *testing.T) {
	key := func(char uint16) inputRecord { return inputRecord{kind: keyRecord, down: 1, repeat: 1, char: char} }
	up := key('x')
	up.down = 0
	held := key('z')
	held.repeat = 3
	alt := inputRecord{kind: keyRecord, key: altKey, char: 'é'}
	shift := inputRecord{kind: keyRecord, down: 1, repeat: 1, key: 0x10}

	var in consoleInput
	if in.add([]inputRecord{key('a'), up, shift, alt, held, key('\x1b'), key('['), key('A'), key(0xd83d)}) {
		t.Fatal("the window didn't change size")
	}
	if !in.add([]inputRecord{key(0xdc4d), {kind: sizeRecord}}) {
		t.Fatal("missed the new size")
	}
	if got := string(in.text); got != "aézzz\x1b[A👍" {
		t.Fatalf("typed %q", got)
	}
}
