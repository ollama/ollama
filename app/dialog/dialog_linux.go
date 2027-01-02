//go:build linux

package dialog

/*
#cgo pkg-config: gtk+-3.0
#include <gtk/gtk.h>
#include <stdlib.h>

typedef struct {
	int kind, hidden;
	const char *title, *name;
	char *result;
	gboolean done;
	GMutex mutex;
	GCond cond;
} Dialog;

// show runs on the GTK thread. The native chooser is the desktop's own, where
// it has one.
static gboolean show(gpointer data) {
	Dialog *d = data;
	GtkWindow *parent = NULL;
	GList *windows = gtk_window_list_toplevels();
	for (GList *l = windows; l != NULL; l = l->next) {
		if (gtk_widget_get_visible(l->data) && gtk_window_get_window_type(l->data) == GTK_WINDOW_TOPLEVEL) {
			parent = l->data;
			break;
		}
	}
	g_list_free(windows);

	GtkFileChooserAction action = d->kind == 0 ? GTK_FILE_CHOOSER_ACTION_SELECT_FOLDER
		: d->kind == 1 ? GTK_FILE_CHOOSER_ACTION_OPEN : GTK_FILE_CHOOSER_ACTION_SAVE;
	GtkFileChooserNative *native = gtk_file_chooser_native_new(d->title, parent, action, NULL, NULL);
	GtkFileChooser *chooser = GTK_FILE_CHOOSER(native);
	gtk_file_chooser_set_show_hidden(chooser, d->hidden != 0);
	if (d->kind == 1) {
		gtk_file_chooser_set_select_multiple(chooser, TRUE);
	}
	if (d->kind == 2) {
		gtk_file_chooser_set_current_name(chooser, d->name);
		gtk_file_chooser_set_do_overwrite_confirmation(chooser, TRUE);
	}
	if (gtk_native_dialog_run(GTK_NATIVE_DIALOG(native)) == GTK_RESPONSE_ACCEPT) {
		// Paths are separated by NUL, which none can hold, and end with an
		// empty one.
		GSList *files = gtk_file_chooser_get_filenames(chooser);
		GString *all = g_string_new(NULL);
		for (GSList *l = files; l != NULL; l = l->next) {
			g_string_append(all, l->data);
			g_string_append_c(all, '\0');
		}
		g_slist_free_full(files, g_free);
		g_string_append_c(all, '\0');
		d->result = g_string_free(all, FALSE);
	}
	g_object_unref(native);

	g_mutex_lock(&d->mutex);
	d->done = TRUE;
	g_cond_signal(&d->cond);
	g_mutex_unlock(&d->mutex);
	return G_SOURCE_REMOVE;
}

// choose waits for the dialog. It must not be called on the GTK thread.
static char *choose(int kind, const char *title, const char *name, int hidden) {
	Dialog d = {.kind = kind, .hidden = hidden, .title = title, .name = name};
	g_mutex_init(&d.mutex);
	g_cond_init(&d.cond);
	g_idle_add(show, &d);
	g_mutex_lock(&d.mutex);
	while (!d.done) {
		g_cond_wait(&d.cond, &d.mutex);
	}
	g_mutex_unlock(&d.mutex);
	g_mutex_clear(&d.mutex);
	g_cond_clear(&d.cond);
	return d.result;
}
*/
import "C"

import (
	"errors"
	"sync/atomic"
	"unsafe"
)

const (
	chooseFolder = iota
	chooseFiles
	chooseSave
)

var available atomic.Bool

// Available says GTK is running, which the dialogs need.
func Available() { available.Store(true) }

func choose(kind int, title, name string, hidden bool) ([]string, error) {
	if !available.Load() {
		return nil, errors.New("there's no window to show the dialog on")
	}
	t, n := C.CString(title), C.CString(name)
	defer C.free(unsafe.Pointer(t))
	defer C.free(unsafe.Pointer(n))
	var h C.int
	if hidden {
		h = 1
	}
	result := C.choose(C.int(kind), t, n, h)
	if result == nil {
		return nil, ErrCancelled
	}
	defer C.g_free(C.gpointer(unsafe.Pointer(result)))
	var paths []string
	for p := result; *p != 0; {
		s := C.GoString(p)
		paths = append(paths, s)
		p = (*C.char)(unsafe.Add(unsafe.Pointer(p), len(s)+1))
	}
	return paths, nil
}

func one(paths []string, err error) (string, error) {
	if err != nil {
		return "", err
	}
	if len(paths) == 0 {
		return "", ErrCancelled
	}
	return paths[0], nil
}

func (b *DirectoryBuilder) browse() (string, error) {
	return one(choose(chooseFolder, b.title, "", b.hidden))
}

func (b *FilesBuilder) browse() ([]string, error) {
	return choose(chooseFiles, b.title, "", false)
}

func (b *SaveBuilder) browse() (string, error) {
	return one(choose(chooseSave, "Save", b.name, false))
}
