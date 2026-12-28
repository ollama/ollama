#ifndef MENU_H
#define MENU_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct
{
    char *label;
    int enabled;
    int separator;
} menuItem;

// TODO (jmorganca): these need to be forward declared in the webview.h file
// for now but ideally they should be in this header file on windows too
#ifndef WIN32
void *menu_get_items(int *count);
void menu_free_items(void *items, int count);
void menu_handle_selection(char *item);
#endif

#ifdef __cplusplus
}
#endif

#endif
