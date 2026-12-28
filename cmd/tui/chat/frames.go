package chat

import (
	"io"
	"sync"
	"time"
)

// frameEvery is the least time between frames, about what a screen shows.
const frameEvery = 16 * time.Millisecond

// frameWriter writes frames to the terminal, one at a time and on its own
// goroutine, so a slow terminal holds up neither typing nor the answer.
//
// Nothing queues up. Before making a frame, ask if it's ready. If it isn't, wake
// is called when it's time, and the frame made then shows everything since.
type frameWriter struct {
	out    io.Writer
	wake   func()
	frames chan frame

	mu    sync.Mutex
	open  bool
	busy  bool      // a frame is being written
	late  bool      // another one waits for it
	key   bool      // the one that waits shows a key
	timer bool      // wake will be called
	drawn time.Time // the last frame
	typed time.Time // the last frame that showed a key
}

type frame struct {
	bytes []byte
	shown func() // called once it's written
	half  bool   // the next one can come at once
}

func newFrameWriter(out io.Writer, wake func()) *frameWriter {
	w := &frameWriter{out: out, wake: wake, frames: make(chan frame)}
	go w.run()
	return w
}

func (w *frameWriter) run() {
	for frame := range w.frames {
		if frame.bytes == nil { // See drain.
			continue
		}
		if _, err := w.out.Write(frame.bytes); err == nil && frame.shown != nil {
			frame.shown()
		}
		w.mu.Lock()
		late := w.late
		w.busy, w.late = false, false
		w.mu.Unlock()
		if late {
			go w.wake() // The program can be waiting for this goroutine.
		}
	}
}

// ready reports whether to make a frame now. A key doesn't wait for the frame
// before it, only for the last key.
func (w *frameWriter) ready(typed bool) bool {
	w.mu.Lock()
	defer w.mu.Unlock()
	if !w.open {
		return false
	}
	typed = typed || w.key
	if w.busy {
		w.late, w.key = true, typed
		return false
	}
	now := time.Now()
	wait := frameEvery - now.Sub(w.drawn)
	if wait <= 0 || typed && now.Sub(w.typed) >= frameEvery {
		if typed {
			w.typed, w.key = now, false
		}
		return true
	}
	if !w.timer {
		w.timer = true
		time.AfterFunc(wait, func() {
			w.mu.Lock()
			w.timer = false
			w.mu.Unlock()
			w.wake()
		})
	}
	return false
}

// write hands over a frame. Only call it after ready said so.
func (w *frameWriter) write(frame frame) {
	w.mu.Lock()
	if w.busy, w.drawn = true, time.Now(); frame.half {
		w.drawn = time.Time{}
	}
	w.mu.Unlock()
	w.frames <- frame
}

// drain waits until the last frame is written.
func (w *frameWriter) drain() { w.frames <- frame{} }

func (w *frameWriter) setOpen(open bool) (was bool) {
	w.mu.Lock()
	defer w.mu.Unlock()
	was, w.open = w.open, open
	return was
}
