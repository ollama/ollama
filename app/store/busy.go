//go:build (windows || darwin) && cgo

package store

import (
	"errors"

	"github.com/mattn/go-sqlite3"
)

// IsBusy reports whether SQLite could not acquire a lock.
func IsBusy(err error) bool {
	var e sqlite3.Error
	return errors.As(err, &e) && (e.Code == sqlite3.ErrBusy || e.Code == sqlite3.ErrLocked)
}
