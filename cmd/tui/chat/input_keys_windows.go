package chat

import (
	"bytes"
	"io"
	"os"
	"sync"
	"time"
	"unicode/utf16"
	"unicode/utf8"
	"unsafe"

	"golang.org/x/sys/windows"
	"golang.org/x/term"
)

// consoleInput reads keys the moment they're typed.
type consoleInput struct {
	keys    windows.Handle
	stop    windows.Handle // an event that ends a read
	reading sync.Mutex
	resized func()
	text    []byte // typed, but not read yet
	half    rune   // the first half of a letter that takes two
}

// newConsoleInput returns nil if keys don't come from a console.
func newConsoleInput() *consoleInput {
	if !term.IsTerminal(int(os.Stdin.Fd())) {
		return nil
	}
	stop, err := windows.CreateEvent(nil, 1, 0, nil)
	if err != nil {
		return nil
	}
	return &consoleInput{keys: windows.Handle(os.Stdin.Fd()), stop: stop}
}

// pause returns once nothing reads keys anymore, so another program can.
func (in *consoleInput) pause() {
	if in != nil {
		_ = windows.SetEvent(in.stop)
		in.reading.Lock()
		defer in.reading.Unlock()
	}
}

func (in *consoleInput) resume() {
	if in != nil {
		_ = windows.ResetEvent(in.stop)
	}
}

func (in *consoleInput) Read(buf []byte) (int, error) {
	in.reading.Lock()
	defer in.reading.Unlock()
	for len(in.text) == 0 {
		event, err := windows.WaitForMultipleObjects([]windows.Handle{in.stop, in.keys}, false, windows.INFINITE)
		if err != nil {
			return 0, err
		}
		if event == windows.WAIT_OBJECT_0 {
			return 0, io.EOF
		}
		if err := in.take(); err != nil {
			return 0, err
		}
		if err := in.finishEscape(); err != nil {
			return 0, err
		}
	}
	n := copy(buf, in.text)
	in.text = in.text[n:]
	return n, nil
}

// finishEscape waits a moment after an escape, which is a key of its own or the
// start of a longer one. Letting go of a key counts as input too, so it looks until
// there's a letter.
func (in *consoleInput) finishEscape() error {
	until := time.Now().Add(25 * time.Millisecond)
	for bytes.HasSuffix(in.text, []byte{'\x1b'}) && time.Now().Before(until) {
		left := time.Until(until)/time.Millisecond + 1
		if event, err := windows.WaitForSingleObject(in.keys, uint32(left)); err != nil || event != windows.WAIT_OBJECT_0 {
			return err
		}
		if err := in.take(); err != nil {
			return err
		}
	}
	return nil
}

// Here Read already waited for the rest.
func (*keyInput) escapeContinues() bool { return false }

// inputRecord is an INPUT_RECORD with a key in it.
type inputRecord struct {
	kind              uint16
	_                 uint16
	down              int32
	repeat, key, scan uint16
	char              uint16
	control           uint32
}

const (
	keyRecord  = 1
	sizeRecord = 4
	altKey     = 0x12
)

var readConsoleInput = windows.NewLazySystemDLL("kernel32.dll").NewProc("ReadConsoleInputW")

// take reads everything the console has. It must have something.
func (in *consoleInput) take() error {
	var records [128]inputRecord
	var n uint32
	if ok, _, err := readConsoleInput.Call(uintptr(in.keys), uintptr(unsafe.Pointer(&records[0])), uintptr(len(records)), uintptr(unsafe.Pointer(&n))); ok == 0 {
		return err
	}
	if in.add(records[:n]) && in.resized != nil {
		in.resized()
	}
	return nil
}

// add keeps what the keys type, and reports whether the window changed size.
func (in *consoleInput) add(records []inputRecord) (resized bool) {
	for _, r := range records {
		resized = resized || r.kind == sizeRecord
		// A letter typed as alt and its number comes when alt is let go.
		if r.kind != keyRecord || r.char == 0 || r.down == 0 && r.key != altKey {
			continue
		}
		letter := rune(r.char)
		if utf16.IsSurrogate(letter) {
			if in.half == 0 {
				in.half = letter
				continue
			}
			letter, in.half = utf16.DecodeRune(in.half, letter), 0
		}
		for range max(1, r.repeat) {
			in.text = utf8.AppendRune(in.text, letter)
		}
	}
	return resized
}
