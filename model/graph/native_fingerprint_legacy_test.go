package graph

import (
	"bytes"
	"crypto/sha256"
	"debug/macho"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"strings"
	"testing"
)

func TestValidateLegacyNativeLibraryThin(t *testing.T) {
	image := legacyTestThin(binary.LittleEndian, true,
		legacyTestStringCommand(binary.LittleEndian, 0xc, 24, "/usr/lib/libSystem.B.dylib"),
		legacyTestStringCommand(binary.LittleEndian, 0xd, 24, "@rpath/libwrapper.dylib"),
		legacyTestStringCommand(binary.LittleEndian, 0x8000001c, 12, "@loader_path"))
	if err := validateLegacyNativeLibrary(bytes.NewReader(image)); err != nil {
		t.Fatalf("system-only legacy dylib rejected: %v", err)
	}
}

func TestValidateLegacyNativeLibraryImports(t *testing.T) {
	for _, cmd := range []uint32{0xc, 0x80000018, 0x8000001f, 0x20, 0x80000023} {
		t.Run(fmt.Sprintf("command-%x", cmd), func(t *testing.T) {
			for _, name := range []string{"/usr/lib/libSystem.B.dylib", "/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation"} {
				legacyTestCheck(t, legacyTestThin(binary.LittleEndian, true, legacyTestStringCommand(binary.LittleEndian, cmd, 24, name)), "")
			}
			for _, name := range []string{"@rpath/libmlx.dylib", "@loader_path/libmlx.dylib", "@executable_path/libmlx.dylib", "libmlx.dylib", "/opt/libmlx.dylib", "/usr/libevil/a", "/System/LibraryExtra/a", "/usr/lib/../local/a", "/usr/lib/./a", "/usr/lib//a", "//usr/lib/a", "/usr/lib/", "/System/Library/", ""} {
				t.Run(name, func(t *testing.T) {
					want := "non-system"
					if name == "" {
						want = "string termination"
					}
					legacyTestCheck(t, legacyTestThin(binary.LittleEndian, true, legacyTestStringCommand(binary.LittleEndian, cmd, 24, name)), want)
				})
			}
		})
	}
}

func TestValidateLegacyNativeLibraryDylibUse(t *testing.T) {
	for _, cmd := range []uint32{0xc, 0x80000018} {
		command := legacyTestStringCommand(binary.LittleEndian, cmd, 28, "/usr/lib/libSystem.B.dylib")
		binary.LittleEndian.PutUint32(command[12:], 0x1a741800)
		binary.LittleEndian.PutUint32(command[24:], 0xf)
		legacyTestCheck(t, legacyTestThin(binary.LittleEndian, true, command), "")
		binary.LittleEndian.PutUint32(command[24:], 0x10)
		legacyTestCheck(t, legacyTestThin(binary.LittleEndian, true, command), "dylib-use")
	}
}

func TestValidateLegacyNativeLibraryHeader(t *testing.T) {
	for _, order := range []binary.ByteOrder{binary.LittleEndian, binary.BigEndian} {
		for _, wide := range []bool{false, true} {
			image := legacyTestThin(order, wide, legacyTestStringCommand(order, 0xc, 24, "/usr/lib/libSystem.B.dylib"))
			legacyTestCheck(t, image, "")
			order.PutUint32(image[12:], uint32(macho.TypeExec))
			legacyTestCheck(t, image, "must be a dylib")
			order.PutUint32(image[12:], uint32(macho.TypeDylib))
			for _, flags := range []uint32{macho.FlagNoUndefs, macho.FlagTwoLevel, macho.FlagNoUndefs | macho.FlagTwoLevel | macho.FlagForceFlat} {
				order.PutUint32(image[24:], flags)
				legacyTestCheck(t, image, "linkage")
			}
		}
	}
}

func TestValidateLegacyNativeLibraryFat(t *testing.T) {
	first := legacyTestThin(binary.LittleEndian, true, legacyTestStringCommand(binary.LittleEndian, 0xc, 24, "/usr/lib/libSystem.B.dylib"))
	second := bytes.Clone(first)
	binary.LittleEndian.PutUint32(second[4:], uint32(macho.CpuAmd64))
	legacyTestCheck(t, legacyTestFat(first, second), "")
	bad := legacyTestThin(binary.LittleEndian, true, legacyTestStringCommand(binary.LittleEndian, 0x80000018, 24, "@rpath/libmlx.dylib"))
	legacyTestCheck(t, legacyTestFat(bad, second), "non-system")
	binary.LittleEndian.PutUint32(bad[4:], uint32(macho.CpuAmd64))
	legacyTestCheck(t, legacyTestFat(first, bad), "non-system")
	binary.LittleEndian.PutUint32(second[24:], macho.FlagTwoLevel)
	legacyTestCheck(t, legacyTestFat(first, second), "linkage")
}

func TestValidateLegacyNativeLibraryMetadata(t *testing.T) {
	var commands [][]byte
	for _, entry := range []struct{ cmd, size uint32 }{
		{0x1, 56},
		{0x19, 72},
		{0x2, 24},
		{0xb, 80},
		{0x1b, 24},
		{0x1d, 16},
		{0x1e, 16},
		{0x22, 48},
		{0x80000022, 48},
		{0x24, 16},
		{0x26, 16},
		{0x29, 16},
		{0x2a, 16},
		{0x2b, 16},
		{0x32, 24},
		{0x80000033, 16},
		{0x80000034, 16},
	} {
		commands = append(commands, legacyTestCommand(entry.cmd, entry.size))
	}
	commands = append(commands, legacyTestStringCommand(binary.LittleEndian, 0x80000018, 24, "/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation"))
	legacyTestCheck(t, legacyTestThin(binary.LittleEndian, true, commands...), "")
	for _, cmd := range []uint32{0x6, 0xe, 0x10, 0x12, 0x15, 0x27, 0x3a, 0x7f, 0x8000007f} {
		t.Run(fmt.Sprintf("unsupported-%x", cmd), func(t *testing.T) {
			legacyTestCheck(t, legacyTestThin(binary.LittleEndian, true, legacyTestCommand(cmd, 16)), "unsupported")
		})
	}
}

func TestValidateLegacyNativeLibraryMalformed(t *testing.T) {
	command := legacyTestStringCommand(binary.LittleEndian, 0xc, 24, "/usr/lib/libSystem.B.dylib")
	image := legacyTestThin(binary.LittleEndian, true, command)
	for _, size := range []int{0, 3, 20, len(image) - 1} {
		t.Run(fmt.Sprintf("truncated-%d", size), func(t *testing.T) {
			legacyTestCheck(t, image[:size], "legacy native")
		})
	}
	for _, cmd := range []uint32{0xc, 0xd, 0x80000018, 0x8000001f, 0x20, 0x80000023, 0x8000001c} {
		t.Run(fmt.Sprintf("strings-%x", cmd), func(t *testing.T) {
			minimum := 24
			if cmd == 0x8000001c {
				minimum = 12
			}
			for _, offset := range []uint32{0, uint32(minimum - 1), 1024} {
				bad := legacyTestStringCommand(binary.LittleEndian, cmd, minimum, "/usr/lib/a")
				binary.LittleEndian.PutUint32(bad[8:], offset)
				legacyTestCheck(t, legacyTestThin(binary.LittleEndian, true, bad), "legacy native")
			}
			bad := legacyTestStringCommand(binary.LittleEndian, cmd, minimum, "/usr/lib/a")
			for i := minimum; i < len(bad); i++ {
				bad[i] = 'x'
			}
			legacyTestCheck(t, legacyTestThin(binary.LittleEndian, true, bad), "string termination")
			legacyTestCheck(t, legacyTestThin(binary.LittleEndian, true, legacyTestCommand(cmd, 8)), "legacy native")
		})
	}
	for _, size := range []uint32{0, 7, uint32(len(command) + 8)} {
		bad := bytes.Clone(command)
		binary.LittleEndian.PutUint32(bad[4:], size)
		legacyTestCheck(t, legacyTestThin(binary.LittleEndian, true, bad), "command")
	}
	bad := append(bytes.Clone(command), 0, 0, 0, 0)
	binary.LittleEndian.PutUint32(bad[4:], uint32(len(bad)))
	legacyTestCheck(t, legacyTestThin(binary.LittleEndian, true, bad), "command length")
	bad = append(bytes.Clone(image), make([]byte, 8)...)
	binary.LittleEndian.PutUint32(bad[20:], uint32(len(bad)-32))
	legacyTestCheck(t, bad, "command coverage")
	legacyTestCheck(t, legacyTestThin(binary.LittleEndian, true, legacyTestCommand(0x1b, 16)), "command length")
	bad = legacyTestCommand(0x32, 24)
	binary.LittleEndian.PutUint32(bad[20:], 1)
	legacyTestCheck(t, legacyTestThin(binary.LittleEndian, true, bad), "command length")
}

func TestValidateLegacyNativeLibraryInvalidFormats(t *testing.T) {
	for _, magic := range []uint32{0x464c457f, 0x00005a4d, 0xcafebabf, 0xbebafeca, 0} {
		data := make([]byte, 32)
		binary.BigEndian.PutUint32(data, magic)
		legacyTestCheck(t, data, "Mach-O")
	}
	legacyTestCheck(t, legacyTestFat(), "no images")
	image := legacyTestThin(binary.LittleEndian, true)
	legacyTestCheck(t, legacyTestFat(image, image), "duplicate architecture")
	fat := legacyTestFat(image)
	legacyTestCheck(t, fat[:12], "fat_arch header")
	legacyTestCheck(t, fat[:len(fat)-8], "Mach-O")
	binary.BigEndian.PutUint32(fat[16:], 0xfffffff0)
	legacyTestCheck(t, fat, "Mach-O")
}

func TestValidateLegacyNativeLibraryRetained(t *testing.T) {
	name, enabled := os.LookupEnv("OLLAMA_TEST_LEGACY_NATIVE_LIBRARY")
	if !enabled {
		t.Skip("optional read-only retained-library metadata check")
	}
	f, err := os.Open(name)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := f.Close(); err != nil {
			t.Error(err)
		}
	}()
	if err := validateLegacyNativeLibrary(f); err != nil {
		t.Fatalf("retained legacy metadata rejected: %v", err)
	}
	fingerprint, err := NativeLibraryFingerprint(name, "")
	if err != nil {
		t.Fatal(err)
	}
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		t.Fatal(err)
	}
	if want := fmt.Sprintf("%x", h.Sum(nil)); fingerprint != want {
		t.Fatalf("retained fingerprint = %s, want raw SHA256 %s", fingerprint, want)
	}
}

func legacyTestCommand(cmd, size uint32) []byte {
	data := make([]byte, size)
	binary.LittleEndian.PutUint32(data, cmd)
	binary.LittleEndian.PutUint32(data[4:], size)
	return data
}

func legacyTestFat(images ...[]byte) []byte {
	data := bytes.Repeat([]byte{0}, (8+20*len(images)+7)&^7)
	binary.BigEndian.PutUint32(data, macho.MagicFat)
	binary.BigEndian.PutUint32(data[4:], uint32(len(images)))
	for i, image := range images {
		header := data[8+i*20:]
		binary.BigEndian.PutUint32(header, binary.LittleEndian.Uint32(image[4:]))
		binary.BigEndian.PutUint32(header[4:], binary.LittleEndian.Uint32(image[8:]))
		binary.BigEndian.PutUint32(header[8:], uint32(len(data)))
		binary.BigEndian.PutUint32(header[12:], uint32(len(image)))
		binary.BigEndian.PutUint32(header[16:], 3)
		data = append(data, image...)
		for len(data)%8 != 0 {
			data = append(data, 0)
		}
	}
	return data
}

func legacyTestCheck(t *testing.T, image []byte, want string) {
	t.Helper()
	err := validateLegacyNativeLibrary(bytes.NewReader(image))
	if want == "" {
		if err != nil {
			t.Fatalf("valid legacy metadata rejected: %v", err)
		}
	} else if err == nil || !strings.Contains(err.Error(), want) {
		t.Fatalf("invalid metadata accepted or wrong rejection: got %v, want %q", err, want)
	}
}

func legacyTestThin(order binary.ByteOrder, wide bool, commands ...[]byte) []byte {
	headerSize, magic, cpu := 28, macho.Magic32, macho.Cpu386
	if wide {
		headerSize, magic, cpu = 32, macho.Magic64, macho.CpuArm64
	}
	image := bytes.Repeat([]byte{0}, headerSize)
	order.PutUint32(image[0:], magic)
	order.PutUint32(image[4:], uint32(cpu))
	order.PutUint32(image[12:], uint32(macho.TypeDylib))
	order.PutUint32(image[16:], uint32(len(commands)))
	order.PutUint32(image[24:], macho.FlagNoUndefs|macho.FlagTwoLevel|macho.FlagDyldLink)
	for _, command := range commands {
		image = append(image, command...)
	}
	order.PutUint32(image[20:], uint32(len(image)-headerSize))
	return image
}

func legacyTestStringCommand(order binary.ByteOrder, command uint32, offset int, name string) []byte {
	data := make([]byte, (offset+len(name)+1+7)&^7)
	order.PutUint32(data[0:], command)
	order.PutUint32(data[4:], uint32(len(data)))
	order.PutUint32(data[8:], uint32(offset))
	copy(data[offset:], name)
	return data
}
