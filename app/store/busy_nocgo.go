//go:build (windows || darwin) && !cgo

package store

// The go-sqlite3 stub has no SQLite error codes.
func IsBusy(error) bool { return false }
