#include <stdbool.h>
#include <stdint.h>

// The window shows the page in a WKWebView. These run on any thread.

// openWindow shows the window, making it and loading the page the first
// time. devURL loads the page from Vite's dev server instead of the binary.
void openWindow(const char *devURL, bool inspectable);
// foregroundPage returns a copy the caller frees, or NULL if in the background.
char *foregroundPage(void);
// quitToMenuBar hides the window and removes the app from the Dock and app switcher.
void quitToMenuBar(void);
// hideForRestart takes the window away as the new version opens. Pass false to
// bring it back if that failed.
void hideForRestart(bool hide);
// setAppearance has the window light or dark, or with any other look, as the
// Mac is.
void setAppearance(const char *look);
// sendEvent passes an event to the page as an argument, never as script.
void sendEvent(const char *json);
// replyToPage answers the page's message call with a JSON result, or with
// an error when error isn't NULL.
void replyToPage(long call, const char *result, const char *error);

// notifyPerson shows a notification about a chat, unless the person is
// looking at the window. Clicking it calls noticeClicked.
void notifyPerson(const char *chat, const char *title, const char *body);
// keepAwake keeps the Mac from going to sleep by itself, and the app from
// being slowed while its window is out of sight, or stops doing so.
void keepAwake(bool on);
// watchNotices has clicks on notifications come here. Call it as the app
// starts, as a click may be what starts it.
void watchNotices(void);

// askToRestartClaude shows the sheet when the Ollama window is in front.
void askToRestartClaude(void);
bool quitClaude(int pid);
bool claudeRunning(void);

// From Go.

void claudeRestartChoice(int pid, char *path);

// noticeClicked opens the window at the chat a clicked notification is
// about.
void noticeClicked(char *chat);
// pageCall runs the page's message, a JSON object with op and args, and
// answers with replyToPage(call, ...).
void pageCall(long call, char *message);
// pageAsset returns one of the page's files, or NULL. The caller frees the
// bytes and the content type.
void *pageAsset(char *path, int *length, char **contentType);
// toggleView turns one of the page's view options on or off, by name, as
// the menus do: thinking shows the model's thinking, developer is developer
// mode, and sidebar, changes and keys are what they name.
void toggleView(char *name);

// These tag View > Show Thinking and Help > Developer Mode, which the page
// ticks.
#define ShowThinkingMenuTag 7101
#define DeveloperModeMenuTag 7102

// From app_darwin.m.

// confirmAlert asks the person to confirm message, as the page's confirm()
// does.
bool confirmAlert(const char *message);
