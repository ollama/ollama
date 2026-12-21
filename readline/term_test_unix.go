//go:build !windows

package readline

func testTermios() any {
	return new(Termios)
}
