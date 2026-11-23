package graph

import (
	"bytes"
	"debug/macho"
	"encoding/binary"
	"fmt"
	"io"
	"path"
	"strings"
)

// validateLegacyNativeLibrary admits trusted, immutable legacy Mach-O metadata.
// It does not attest to runtime dlopen, interposition, or system library bytes.
func validateLegacyNativeLibrary(reader io.ReaderAt) error {
	var magic [4]byte
	if _, err := reader.ReadAt(magic[:], 0); err != nil {
		return fmt.Errorf("legacy native Mach-O header: %w", err)
	}
	if binary.BigEndian.Uint32(magic[:]) == macho.MagicFat {
		fat, err := macho.NewFatFile(reader)
		if err != nil {
			return fmt.Errorf("legacy native fat Mach-O: %w", err)
		}
		for i, arch := range fat.Arches {
			if err := validateLegacyNativeMachO(arch.File); err != nil {
				return fmt.Errorf("legacy native fat slice %d: %w", i, err)
			}
		}
		return nil
	}
	f, err := macho.NewFile(reader)
	if err != nil {
		return fmt.Errorf("legacy native Mach-O: %w", err)
	}
	return validateLegacyNativeMachO(f)
}

func validateLegacyNativeMachO(f *macho.File) error {
	if f.Type != macho.TypeDylib {
		return fmt.Errorf("legacy native Mach-O must be a dylib")
	}
	if f.Flags&(macho.FlagTwoLevel|macho.FlagNoUndefs) != macho.FlagTwoLevel|macho.FlagNoUndefs || f.Flags&macho.FlagForceFlat != 0 {
		return fmt.Errorf("legacy native Mach-O requires two-level linkage, NOUNDEFS, and no forced-flat linkage")
	}
	align := 4
	if f.Magic == macho.Magic64 {
		align = 8
	}
	var commandBytes uint64
	for _, load := range f.Loads {
		raw := load.Raw()
		if len(raw) < 8 || len(raw)%align != 0 || uint64(f.ByteOrder.Uint32(raw[4:8])) != uint64(len(raw)) {
			return fmt.Errorf("invalid legacy native load command length")
		}
		commandBytes += uint64(len(raw))
		cmd := f.ByteOrder.Uint32(raw[:4])
		minimum := uint32(24)
		dependency := false
		switch cmd {
		case 0xc, 0x80000018, 0x8000001f, 0x20, 0x80000023: // Ordinary, weak, reexport, lazy, upward.
			dependency = true
			if (cmd == 0xc || cmd == 0x80000018) && len(raw) >= 24 && f.ByteOrder.Uint32(raw[12:16]) == 0x1a741800 {
				if len(raw) < 28 || f.ByteOrder.Uint32(raw[8:12]) != 28 || f.ByteOrder.Uint32(raw[24:28]) & ^uint32(0xf) != 0 {
					return fmt.Errorf("unsupported legacy native dylib-use command")
				}
				minimum = 28
			}
		case 0xd: // LC_ID_DYLIB
		case 0x8000001c: // LC_RPATH
			minimum = 12
		default:
			if err := validateLegacyNativeMetadataCommand(raw, f.ByteOrder); err != nil {
				return err
			}
			continue
		}
		name, err := legacyNativeCommandString(raw, f.ByteOrder, minimum)
		if err != nil {
			return err
		}
		if dependency && (path.Clean(name) != name || !path.IsAbs(name) || !(strings.HasPrefix(name, "/System/Library/") || strings.HasPrefix(name, "/usr/lib/"))) {
			return fmt.Errorf("non-system legacy native dependency %q", name)
		}
	}
	if commandBytes != uint64(f.Cmdsz) {
		return fmt.Errorf("invalid legacy native load command coverage")
	}
	return nil
}

func legacyNativeCommandString(raw []byte, order binary.ByteOrder, minimum uint32) (string, error) {
	if uint64(len(raw)) < uint64(minimum) {
		return "", fmt.Errorf("invalid legacy native string command length")
	}
	offset := order.Uint32(raw[8:12])
	if offset < minimum || uint64(offset) >= uint64(len(raw)) {
		return "", fmt.Errorf("invalid legacy native string offset")
	}
	end := bytes.IndexByte(raw[offset:], 0)
	if end <= 0 {
		return "", fmt.Errorf("invalid legacy native string termination")
	}
	return string(raw[offset : uint64(offset)+uint64(end)]), nil
}

func validateLegacyNativeMetadataCommand(raw []byte, order binary.ByteOrder) error {
	cmd := order.Uint32(raw[:4])
	var size uint64
	switch cmd {
	case 0x1: // LC_SEGMENT
		size = 56
	case 0x19: // LC_SEGMENT_64
		size = 72
	case 0x2, 0x1b, 0x32: // Symbol table, UUID, build version.
		size = 24
	case 0xb: // LC_DYSYMTAB
		size = 80
	case 0x22, 0x80000022: // LC_DYLD_INFO, LC_DYLD_INFO_ONLY
		size = 48
	case 0x1d, 0x1e, 0x24, 0x26, 0x29, 0x2a, 0x2b, 0x80000033, 0x80000034:
		// Code signature, split info, macOS version, starts, data, source,
		// signing requirements, export trie, and chained fixups.
		size = 16
	default:
		return fmt.Errorf("unsupported legacy native load command %#x", cmd)
	}
	if uint64(len(raw)) < size {
		return fmt.Errorf("invalid legacy native metadata command length")
	}
	switch cmd {
	case 0x1:
		size += 68 * uint64(order.Uint32(raw[48:52]))
	case 0x19:
		size += 80 * uint64(order.Uint32(raw[64:68]))
	case 0x32:
		size += 8 * uint64(order.Uint32(raw[20:24]))
	}
	if uint64(len(raw)) != size {
		return fmt.Errorf("invalid legacy native metadata command length")
	}
	return nil
}
