//go:build windows || darwin

// Package dialog asks the person to choose a folder or files, with the
// system's own dialog:
//
//	dir, err := dialog.Directory().Title("Where models are kept").Browse()
//	paths, err := dialog.Files().Title("Add files").Browse()
package dialog

import "errors"

// ErrCancelled is what Browse returns when the person cancels.
var ErrCancelled = errors.New("cancelled")

// DirectoryBuilder sets up a folder dialog.
type DirectoryBuilder struct {
	title  string
	hidden bool
}

// Directory begins a folder dialog.
func Directory() *DirectoryBuilder {
	return &DirectoryBuilder{}
}

// Title is the dialog's title.
func (b *DirectoryBuilder) Title(title string) *DirectoryBuilder {
	b.title = title
	return b
}

// ShowHidden shows hidden folders too, where the system can.
func (b *DirectoryBuilder) ShowHidden(show bool) *DirectoryBuilder {
	b.hidden = show
	return b
}

// Browse shows the dialog and returns the folder chosen, or ErrCancelled.
func (b *DirectoryBuilder) Browse() (string, error) {
	return b.browse()
}

// FilesBuilder sets up a dialog for choosing files, one or more.
type FilesBuilder struct {
	title string
}

// Files begins a dialog for choosing files.
func Files() *FilesBuilder {
	return &FilesBuilder{}
}

// Title is the dialog's title.
func (b *FilesBuilder) Title(title string) *FilesBuilder {
	b.title = title
	return b
}

// Browse shows the dialog and returns the files chosen, or ErrCancelled.
func (b *FilesBuilder) Browse() ([]string, error) {
	return b.browse()
}
