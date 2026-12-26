package tokenizer

import (
	"encoding/json"
	"errors"
	"strconv"
	"strings"
	"unicode/utf8"
)

var errMalformedJSON = errors.New("malformed JSON")

// The vocabulary and merges hold nearly all of a tokenizer.json. Reading
// just those two shapes directly is 2-5 times faster than encoding/json.
// With Go 1.27, encoding/json/jsontext can replace this.
type jsonScanner struct {
	data []byte
	pos  int
	text strings.Builder // strings share blocks instead of allocating each
}

func (s *jsonScanner) next() byte {
	for ; s.pos < len(s.data); s.pos++ {
		if b := s.data[s.pos]; b != ' ' && b != '\n' && b != '\t' && b != '\r' {
			return b
		}
	}
	return 0
}

func (s *jsonScanner) accept(b byte) bool {
	if s.next() != b {
		return false
	}
	s.pos++
	return true
}

func (s *jsonScanner) quoted() (raw []byte, escaped bool, err error) {
	if !s.accept('"') {
		return nil, false, errMalformedJSON
	}
	start := s.pos - 1
	for i := s.pos; i < len(s.data); i++ {
		switch b := s.data[i]; {
		case b == '"':
			s.pos = i + 1
			return s.data[start:s.pos], escaped, nil
		case b == '\\':
			escaped = true
			i++
		case b < ' ':
			return nil, false, errMalformedJSON
		}
	}
	return nil, false, errMalformedJSON
}

func (s *jsonScanner) string() (string, error) {
	raw, escaped, err := s.quoted()
	if err != nil {
		return "", err
	}
	text := raw[1 : len(raw)-1]
	if escaped || !utf8.Valid(text) {
		var out string
		err := json.Unmarshal(raw, &out)
		return out, err
	}
	if s.text.Cap()-s.text.Len() < len(text) {
		s.text.Reset()
		s.text.Grow(max(64*1024, len(text)))
	}
	start := s.text.Len()
	s.text.Write(text)
	return s.text.String()[start:], nil
}

// list calls item at the start of each element, which must move past it.
func (s *jsonScanner) list(first, last byte, item func() error) error {
	if !s.accept(first) {
		return errMalformedJSON
	}
	if s.accept(last) {
		return nil
	}
	for {
		if err := item(); err != nil {
			return err
		}
		if s.accept(last) {
			return nil
		}
		if !s.accept(',') {
			return errMalformedJSON
		}
	}
}

func (s *jsonScanner) object(field func(key string) error) error {
	return s.list('{', '}', func() error {
		key, err := s.string()
		if err != nil {
			return err
		}
		if !s.accept(':') {
			return errMalformedJSON
		}
		s.next()
		return field(key)
	})
}

// skip moves past a value and leaves checking it to encoding/json.
func (s *jsonScanner) skip() error {
	for depth := 0; ; {
		switch b := s.next(); b {
		case 0:
			return errMalformedJSON
		case '"':
			if _, _, err := s.quoted(); err != nil {
				return err
			}
		case '{', '[':
			depth++
			s.pos++
			continue
		case '}', ']':
			depth--
			s.pos++
		case ',', ':':
			s.pos++
			continue
		default:
			for s.pos < len(s.data) && !strings.ContainsRune(" \t\r\n,:]}", rune(s.data[s.pos])) {
				s.pos++
			}
		}
		if depth <= 0 {
			return nil
		}
	}
}

func (s *jsonScanner) int() (int, error) {
	start := s.pos
	if s.pos < len(s.data) && s.data[s.pos] == '-' {
		s.pos++
	}
	digits := s.pos
	for s.pos < len(s.data) && s.data[s.pos]-'0' < 10 {
		s.pos++
	}
	if s.pos-digits > 1 && s.data[digits] == '0' {
		return 0, errMalformedJSON
	}
	n, err := strconv.ParseInt(string(s.data[start:s.pos]), 10, 32)
	return int(n), err
}

func (s *jsonScanner) vocab() (map[string]int32, error) {
	vocab := make(map[string]int32, min(len(s.data)/64, 256*1024))
	return vocab, s.object(func(key string) error {
		id, err := s.int()
		vocab[key] = int32(id)
		return err
	})
}

type tekkenEntry struct {
	rank  int
	token string // base64
}

// scanTekken reads the vocabulary of a tekken.json and returns the rest.
func scanTekken(data []byte) (rest []byte, vocab []tekkenEntry, err error) {
	s := jsonScanner{data: data}
	last := 0
	err = s.object(func(key string) error {
		if !strings.EqualFold(key, "vocab") || s.next() != '[' {
			return s.skip()
		}
		rest = append(append(rest, data[last:s.pos]...), "null"...)
		err := s.list('[', ']', func() error {
			e := tekkenEntry{rank: -1}
			err := s.object(func(key string) (err error) {
				switch {
				case strings.EqualFold(key, "rank"):
					e.rank, err = s.int()
				case strings.EqualFold(key, "token_bytes"):
					e.token, err = s.string()
				default:
					// The vocabulary is replaced with null, so encoding/json
					// won't otherwise validate these fields.
					start := s.pos
					err = s.skip()
					if err == nil && !json.Valid(s.data[start:s.pos]) {
						return errMalformedJSON
					}
				}
				return err
			})
			vocab = append(vocab, e)
			return err
		})
		last = s.pos
		return err
	})
	return append(rest, data[last:]...), vocab, err
}

// A merge is a pair of strings, or one string joined by a space.
func (s *jsonScanner) merges() (merges [][2]string, err error) {
	err = s.list('[', ']', func() error {
		var pair [2]string
		if s.next() == '"' {
			joined, err := s.string()
			pair[0], pair[1], _ = strings.Cut(joined, " ")
			merges = append(merges, pair)
			return err
		}
		n := 0
		err := s.list('[', ']', func() (err error) {
			if n == len(pair) {
				return errors.New("expected merge pair of length 2")
			}
			pair[n], err = s.string()
			n++
			return err
		})
		if err == nil && n != len(pair) {
			err = errors.New("expected merge pair of length 2")
		}
		merges = append(merges, pair)
		return err
	})
	return merges, err
}

// scanModel reads the vocabulary and merges. It returns the rest of a
// tokenizer.json as a small document for encoding/json.
func scanModel(data []byte) (rest []byte, vocab map[string]int32, merges [][2]string, err error) {
	s := jsonScanner{data: data}
	last := 0
	err = s.object(func(key string) error {
		if !strings.EqualFold(key, "model") || s.next() != '{' {
			return s.skip()
		}
		return s.object(func(key string) (err error) {
			start := s.pos
			switch {
			case strings.EqualFold(key, "vocab") && s.next() == '{':
				vocab, err = s.vocab()
			case strings.EqualFold(key, "merges") && s.next() == '[':
				merges, err = s.merges()
			default:
				return s.skip()
			}
			rest = append(append(rest, data[last:start]...), "null"...)
			last = s.pos
			s.text = strings.Builder{}
			return err
		})
	})
	return append(rest, data[last:]...), vocab, merges, err
}
