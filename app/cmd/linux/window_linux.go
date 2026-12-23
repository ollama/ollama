//go:build linux

package main

/*
#cgo pkg-config: gtk+-3.0
#include <gtk/gtk.h>

static void ollama_window_show(void *window) {
	if (window == NULL) {
		return;
	}
	gtk_widget_show_all(GTK_WIDGET(window));
	gtk_window_present(GTK_WINDOW(window));
}

static void ollama_window_hide(void *window) {
	if (window == NULL) {
		return;
	}
	gtk_widget_hide(GTK_WIDGET(window));
}

static gboolean ollama_window_delete(GtkWidget *widget, GdkEvent *event, gpointer data) {
	gtk_widget_hide(widget);
	return TRUE;
}

static void ollama_window_hide_on_close(void *window) {
	if (window == NULL) {
		return;
	}
	g_signal_connect(G_OBJECT(window), "delete-event", G_CALLBACK(ollama_window_delete), NULL);
}

static void ollama_set_program_name(void) {
	// Keep the X11 WM_CLASS stable no matter where the binary lives, so the
	// window keeps matching the installed .desktop entry (StartupWMClass).
	g_set_prgname("ollama-app");
	gdk_set_program_class("Ollama-app");
}

static void ollama_set_window_icon(void *window) {
	// Use the icon installed by the package so the window, the taskbar entry
	// and the launcher entry all show the same image.
	gtk_window_set_default_icon_name("ollama");
	if (window != NULL) {
		gtk_window_set_icon_name(GTK_WINDOW(window), "ollama");
	}
}
*/
import "C"

import "unsafe"

func showWindow(window unsafe.Pointer) {
	C.ollama_window_show(window)
}

func hideWindow(window unsafe.Pointer) {
	C.ollama_window_hide(window)
}

func setHideOnClose(window unsafe.Pointer) {
	C.ollama_window_hide_on_close(window)
}

// setProgramName fixes the WM_CLASS before any window is created.
func setProgramName() {
	C.ollama_set_program_name()
}

// setWindowIcon resolves the window icon from the desktop icon theme.
func setWindowIcon(window unsafe.Pointer) {
	C.ollama_set_window_icon(window)
}
