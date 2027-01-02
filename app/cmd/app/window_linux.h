#include <stdbool.h>

// The window shows the page in a WebKitGTK web view. GTK belongs to the
// thread that runs it; these run on any thread and hand their work to it,
// except initUI and runUI, which are that thread's.

// initUI starts GTK, and reports whether there's a display to show on.
bool initUI(void);
// runUI runs the windows until quitUI.
void runUI(void);
void quitUI(void);
// openWindow shows the window, making it and loading the page the first
// time. devURL loads the page from Vite's dev server instead of the binary.
void openWindow(const char *devURL, bool inspectable);
void hideWindow(void);
// setAppearance has the window light or dark, or with any other look, as the
// desktop is.
void setAppearance(const char *look);
// sendEvent passes an event to the page as an argument, never as script.
void sendEvent(const char *json);
// replyToPage answers the page's message call with a JSON result, or with
// an error when error isn't NULL.
void replyToPage(long call, const char *result, const char *error);
// setZoom makes the page bigger or smaller.
void setZoom(double factor);

// From Go.

// pageCall runs the page's message, a JSON object with op and args, and
// answers with replyToPage(call, ...).
void pageCall(long call, char *message);
// pageAsset returns one of the page's files, or NULL. The caller frees the
// bytes and the content type.
void *pageAsset(char *path, int *length, char **contentType);
// openLink opens a link that leaves the page.
void openLink(char *url);
// windowClosing reports whether closing the window only hides it.
bool windowClosing(void);
// windowActive says whether the person is on the window.
void windowActive(bool active);
