//go:build linux

package main

/*
#cgo pkg-config: gtk+-3.0
#include <gtk/gtk.h>
#include <stdlib.h>

static char *ollama_choose_files(void *parent, const char *title) {
	GtkWidget *dialog = gtk_file_chooser_dialog_new(
		title,
		GTK_WINDOW(parent),
		GTK_FILE_CHOOSER_ACTION_OPEN,
		"_Cancel", GTK_RESPONSE_CANCEL,
		"_Open", GTK_RESPONSE_ACCEPT,
		NULL);
	gtk_file_chooser_set_select_multiple(GTK_FILE_CHOOSER(dialog), TRUE);

	char *result = NULL;
	if (gtk_dialog_run(GTK_DIALOG(dialog)) == GTK_RESPONSE_ACCEPT) {
		GSList *files = gtk_file_chooser_get_filenames(GTK_FILE_CHOOSER(dialog));
		guint count = g_slist_length(files);
		char **parts = g_new0(char *, count + 1);
		guint i = 0;
		for (GSList *item = files; item != NULL; item = item->next) {
			parts[i++] = (char *)item->data;
		}
		result = g_strjoinv("\n", parts);
		g_free(parts);
		g_slist_free_full(files, g_free);
	}
	gtk_widget_destroy(dialog);
	return result;
}

static char *ollama_choose_folder(void *parent, const char *title, int show_hidden) {
	GtkWidget *dialog = gtk_file_chooser_dialog_new(
		title,
		GTK_WINDOW(parent),
		GTK_FILE_CHOOSER_ACTION_SELECT_FOLDER,
		"_Cancel", GTK_RESPONSE_CANCEL,
		"_Select", GTK_RESPONSE_ACCEPT,
		NULL);
	gtk_file_chooser_set_show_hidden(GTK_FILE_CHOOSER(dialog), show_hidden != 0);

	char *result = NULL;
	if (gtk_dialog_run(GTK_DIALOG(dialog)) == GTK_RESPONSE_ACCEPT) {
		result = gtk_file_chooser_get_filename(GTK_FILE_CHOOSER(dialog));
	}
	gtk_widget_destroy(dialog);
	return result;
}

static void ollama_free_string(char *value) {
	g_free(value);
}
*/
import "C"

import (
	"encoding/base64"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"unsafe"
)

const maxAttachedFileSize = 10 * 1024 * 1024

var allowedAttachmentExtensions = map[string]bool{
	"pdf": true, "docx": true, "txt": true, "md": true, "csv": true,
	"json": true, "xml": true, "html": true, "htm": true,
	"js": true, "jsx": true, "ts": true, "tsx": true, "py": true,
	"java": true, "cpp": true, "c": true, "cc": true, "h": true,
	"cs": true, "php": true, "rb": true, "go": true, "rs": true,
	"swift": true, "kt": true, "scala": true, "sh": true, "bat": true,
	"yaml": true, "yml": true, "toml": true, "ini": true, "cfg": true,
	"conf": true, "log": true, "rtf": true,
	"png": true, "jpg": true, "jpeg": true, "webp": true,
}

func chooseFiles(parent unsafe.Pointer, title string) []string {
	ctitle := C.CString(title)
	defer C.free(unsafe.Pointer(ctitle))

	result := C.ollama_choose_files(parent, ctitle)
	if result == nil {
		return nil
	}
	defer C.ollama_free_string(result)

	text := C.GoString(result)
	if text == "" {
		return nil
	}
	return strings.Split(text, "\n")
}

func chooseFolder(parent unsafe.Pointer, title string, showHidden bool) string {
	ctitle := C.CString(title)
	defer C.free(unsafe.Pointer(ctitle))

	show := C.int(0)
	if showHidden {
		show = 1
	}
	result := C.ollama_choose_folder(parent, ctitle, show)
	if result == nil {
		return ""
	}
	defer C.ollama_free_string(result)
	return C.GoString(result)
}

// readFiles converts selected paths into the data URLs expected by the UI.
// It mirrors the filtering done by the macOS and Windows app.
func readFiles(paths []string) []map[string]string {
	var files []map[string]string
	for _, path := range paths {
		ext := strings.ToLower(strings.TrimPrefix(filepath.Ext(path), "."))
		if !allowedAttachmentExtensions[ext] {
			continue
		}
		info, err := os.Stat(path)
		if err != nil || !info.Mode().IsRegular() || info.Size() > maxAttachedFileSize {
			continue
		}
		f, err := os.Open(path)
		if err != nil {
			continue
		}
		// Bound the read in case the file grows after the size check.
		data, err := io.ReadAll(io.LimitReader(f, maxAttachedFileSize+1))
		f.Close()
		if err != nil || len(data) > maxAttachedFileSize {
			continue
		}
		mimeType := http.DetectContentType(data)
		files = append(files, map[string]string{
			"filename": filepath.Base(path),
			"path":     path,
			"dataURL":  fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(data)),
		})
	}
	return files
}
