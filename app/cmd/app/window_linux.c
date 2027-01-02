#include <gtk/gtk.h>
#include <webkit2/webkit2.h>
#include <stdlib.h>
#include <string.h>
#include "window_linux.h"

// The page is served from the binary under this scheme, so it needs no
// port and can't reach anything else.
#define PAGE_SCHEME "ollama-app"
#define PAGE_URL PAGE_SCHEME "://app/"

static const char *pagePolicy =
    "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: https://ollama.com; font-src 'self' data:; connect-src 'self'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

// Only the GTK thread reads or writes these.
static GtkWidget *window;
static WebKitWebView *page;
// base is where the page comes from: the binary, or Vite's dev server.
static char *base;
static gboolean loaded, wantsShow;
static double zoom = 1;
// replies holds each message's reply until Go answers it.
static GHashTable *replies;
static long calls;

typedef struct {
    WebKitScriptMessageReply *reply;
    JSCContext *context;
} Reply;

static void freeReply(gpointer data) {
    Reply *r = data;
    webkit_script_message_reply_unref(r->reply);
    g_object_unref(r->context);
    g_free(r);
}

static gboolean isPageURI(const char *uri) {
    return uri != NULL && base != NULL && g_str_has_prefix(uri, base);
}

static void leave(const char *uri) {
    if (uri != NULL && (g_str_has_prefix(uri, "http://") || g_str_has_prefix(uri, "https://") ||
                        g_str_has_prefix(uri, "mailto:"))) {
        openLink((char *)uri);
    }
}

static void present(void) {
    wantsShow = TRUE;
    if (!loaded) {
        return;
    }
    gtk_widget_show_all(window);
    gtk_window_present(GTK_WINDOW(window));
}

static void serve(WebKitURISchemeRequest *request, gpointer data) {
    const char *path = webkit_uri_scheme_request_get_path(request);
    if (path == NULL || *path == '\0') {
        path = "/";
    }
    int length = 0;
    char *type = NULL;
    void *bytes = pageAsset((char *)path, &length, &type);
    // Any path without a file is the page.
    if (bytes == NULL && strchr(path, '.') == NULL) {
        bytes = pageAsset("/index.html", &length, &type);
    }
    GInputStream *stream = bytes != NULL ? g_memory_input_stream_new_from_data(bytes, length, free)
                                         : g_memory_input_stream_new();
    WebKitURISchemeResponse *response = webkit_uri_scheme_response_new(stream, length);
    if (bytes != NULL) {
        webkit_uri_scheme_response_set_content_type(response, type);
        SoupMessageHeaders *headers = soup_message_headers_new(SOUP_MESSAGE_HEADERS_RESPONSE);
        soup_message_headers_append(headers, "Content-Security-Policy", pagePolicy);
        soup_message_headers_append(headers, "Cache-Control", "no-cache");
        webkit_uri_scheme_response_set_http_headers(response, headers);
    } else {
        webkit_uri_scheme_response_set_status(response, 404, NULL);
    }
    webkit_uri_scheme_request_finish_with_response(request, response);
    free(type);
    g_object_unref(response);
    g_object_unref(stream);
}

// Messages from the page are operations, answered through the reply.
static gboolean message(WebKitUserContentManager *manager, JSCValue *value,
                        WebKitScriptMessageReply *reply, gpointer data) {
    if (!isPageURI(webkit_web_view_get_uri(page)) || !jsc_value_is_object(value)) {
        webkit_script_message_reply_return_error_message(reply, "This page can't do that.");
        return TRUE;
    }
    char *json = jsc_value_to_json(value, 0);
    if (json == NULL) {
        webkit_script_message_reply_return_error_message(reply, "The message isn't JSON.");
        return TRUE;
    }
    Reply *r = g_new(Reply, 1);
    r->reply = webkit_script_message_reply_ref(reply);
    r->context = g_object_ref(jsc_value_get_context(value));
    long call = ++calls;
    g_hash_table_insert(replies, GSIZE_TO_POINTER(call), r);
    pageCall(call, json);
    g_free(json);
    return TRUE;
}

// Links leave the page for the browser.
static gboolean decide(WebKitWebView *view, WebKitPolicyDecision *decision,
                       WebKitPolicyDecisionType type, gpointer data) {
    if (type == WEBKIT_POLICY_DECISION_TYPE_RESPONSE) {
        return FALSE;
    }
    WebKitNavigationAction *action = webkit_navigation_policy_decision_get_navigation_action(
        WEBKIT_NAVIGATION_POLICY_DECISION(decision));
    const char *uri = webkit_uri_request_get_uri(webkit_navigation_action_get_request(action));
    if (type == WEBKIT_POLICY_DECISION_TYPE_NAVIGATION_ACTION && isPageURI(uri)) {
        return FALSE;
    }
    leave(uri);
    webkit_policy_decision_ignore(decision);
    return TRUE;
}

// The menu keeps what works on text and images, not what would leave the
// page or open other windows.
static gboolean menu(WebKitWebView *view, WebKitContextMenu *items, GdkEvent *event,
                     WebKitHitTestResult *hit, gpointer data) {
    GList *list = g_list_copy(webkit_context_menu_get_items(items));
    for (GList *l = list; l != NULL; l = l->next) {
        switch (webkit_context_menu_item_get_stock_action(l->data)) {
        case WEBKIT_CONTEXT_MENU_ACTION_GO_BACK:
        case WEBKIT_CONTEXT_MENU_ACTION_GO_FORWARD:
        case WEBKIT_CONTEXT_MENU_ACTION_STOP:
        case WEBKIT_CONTEXT_MENU_ACTION_RELOAD:
        case WEBKIT_CONTEXT_MENU_ACTION_OPEN_LINK:
        case WEBKIT_CONTEXT_MENU_ACTION_OPEN_LINK_IN_NEW_WINDOW:
        case WEBKIT_CONTEXT_MENU_ACTION_DOWNLOAD_LINK_TO_DISK:
        case WEBKIT_CONTEXT_MENU_ACTION_OPEN_IMAGE_IN_NEW_WINDOW:
        case WEBKIT_CONTEXT_MENU_ACTION_DOWNLOAD_IMAGE_TO_DISK:
        case WEBKIT_CONTEXT_MENU_ACTION_OPEN_FRAME_IN_NEW_WINDOW:
            webkit_context_menu_remove(items, l->data);
            break;
        default:
            break;
        }
    }
    g_list_free(list);
    return webkit_context_menu_get_n_items(items) == 0;
}

static void changed(WebKitWebView *view, WebKitLoadEvent event, gpointer data) {
    if (event != WEBKIT_LOAD_FINISHED) {
        return;
    }
    loaded = TRUE;
    webkit_web_view_set_zoom_level(page, zoom);
    if (wantsShow) {
        present();
    }
}

static void terminated(WebKitWebView *view, WebKitWebProcessTerminationReason reason, gpointer data) {
    webkit_web_view_reload(view);
}

// Show the window even if the page is slow to load.
static gboolean overdue(gpointer data) {
    if (!loaded) {
        loaded = TRUE;
        if (wantsShow) {
            present();
        }
    }
    return G_SOURCE_REMOVE;
}

static gboolean closing(GtkWidget *widget, GdkEvent *event, gpointer data) {
    wantsShow = FALSE;
    if (windowClosing()) {
        gtk_widget_hide(widget);
    } else {
        gtk_main_quit();
    }
    return TRUE;
}

static void focus(GObject *object, GParamSpec *spec, gpointer data) {
    windowActive(gtk_window_is_active(GTK_WINDOW(object)));
}

static void create(const char *dev, bool inspectable) {
    base = g_strdup(dev != NULL ? dev : PAGE_URL);
    replies = g_hash_table_new_full(g_direct_hash, g_direct_equal, NULL, freeReply);

    window = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(window), "Ollama");
    gtk_window_set_icon_name(GTK_WINDOW(window), "ollama");
    gtk_window_set_default_size(GTK_WINDOW(window), 1200, 820);
    gtk_window_set_position(GTK_WINDOW(window), GTK_WIN_POS_CENTER);
    gtk_widget_set_size_request(window, 720, 520);
    g_signal_connect(window, "delete-event", G_CALLBACK(closing), NULL);
    g_signal_connect(window, "notify::is-active", G_CALLBACK(focus), NULL);

    WebKitWebContext *context = webkit_web_context_get_default();
    webkit_web_context_register_uri_scheme(context, PAGE_SCHEME, serve, NULL, NULL);
    WebKitSecurityManager *security = webkit_web_context_get_security_manager(context);
    webkit_security_manager_register_uri_scheme_as_secure(security, PAGE_SCHEME);
    webkit_security_manager_register_uri_scheme_as_cors_enabled(security, PAGE_SCHEME);

    WebKitUserContentManager *manager = webkit_user_content_manager_new();
    g_signal_connect(manager, "script-message-with-reply-received::ollama", G_CALLBACK(message), NULL);
    webkit_user_content_manager_register_script_message_handler_with_reply(manager, "ollama", NULL);

    page = WEBKIT_WEB_VIEW(webkit_web_view_new_with_user_content_manager(manager));
    WebKitSettings *settings = webkit_web_view_get_settings(page);
    webkit_settings_set_javascript_can_access_clipboard(settings, TRUE);
    webkit_settings_set_enable_developer_extras(settings, inspectable);
    webkit_settings_set_enable_back_forward_navigation_gestures(settings, FALSE);
    g_signal_connect(page, "decide-policy", G_CALLBACK(decide), NULL);
    g_signal_connect(page, "context-menu", G_CALLBACK(menu), NULL);
    g_signal_connect(page, "load-changed", G_CALLBACK(changed), NULL);
    g_signal_connect(page, "web-process-terminated", G_CALLBACK(terminated), NULL);
    gtk_container_add(GTK_CONTAINER(window), GTK_WIDGET(page));

    webkit_web_view_load_uri(page, base);
    g_timeout_add_seconds(3, overdue, NULL);
}

bool initUI(void) {
    // Keep the window matching the installed .desktop entry wherever the
    // binary lives.
    g_set_prgname("ollama-app");
    if (!gtk_init_check(NULL, NULL)) {
        return false;
    }
    gdk_set_program_class("Ollama-app");
    return true;
}

void runUI(void) {
    gtk_main();
}

static gboolean quitting(gpointer data) {
    gtk_main_quit();
    return G_SOURCE_REMOVE;
}

void quitUI(void) {
    g_idle_add(quitting, NULL);
}

typedef struct {
    char *dev;
    bool inspectable;
} Open;

static gboolean opening(gpointer data) {
    Open *o = data;
    if (window == NULL) {
        create(o->dev, o->inspectable);
    }
    present();
    g_free(o->dev);
    g_free(o);
    return G_SOURCE_REMOVE;
}

void openWindow(const char *devURL, bool inspectable) {
    Open *o = g_new(Open, 1);
    o->dev = g_strdup(devURL);
    o->inspectable = inspectable;
    g_idle_add(opening, o);
}

static gboolean hiding(gpointer data) {
    wantsShow = FALSE;
    if (window != NULL) {
        gtk_widget_hide(window);
    }
    return G_SOURCE_REMOVE;
}

void hideWindow(void) {
    g_idle_add(hiding, NULL);
}

// GTK 3 picks light or dark by a preference and by the theme's name, so
// both are set, from what the desktop had.
static gboolean appearing(gpointer data) {
    static char *theme;
    static gboolean preferDark;
    const char *look = data;
    GtkSettings *settings = gtk_settings_get_default();
    if (settings == NULL) {
        return G_SOURCE_REMOVE;
    }
    if (theme == NULL) {
        g_object_get(settings, "gtk-theme-name", &theme, "gtk-application-prefer-dark-theme", &preferDark, NULL);
    }
    if (strcmp(look, "dark") == 0) {
        g_object_set(settings, "gtk-theme-name", theme, "gtk-application-prefer-dark-theme", TRUE, NULL);
    } else if (strcmp(look, "light") == 0) {
        char *light = g_strdup(theme);
        size_t n = strlen(light);
        if (n > 5 && g_ascii_strcasecmp(light + n - 5, "-dark") == 0) {
            light[n - 5] = '\0';
        }
        g_object_set(settings, "gtk-theme-name", light, "gtk-application-prefer-dark-theme", FALSE, NULL);
        g_free(light);
    } else {
        g_object_set(settings, "gtk-theme-name", theme, "gtk-application-prefer-dark-theme", preferDark, NULL);
    }
    g_free(data);
    return G_SOURCE_REMOVE;
}

void setAppearance(const char *look) {
    g_idle_add(appearing, g_strdup(look));
}

static gboolean eventing(gpointer data) {
    // The page asks for what it needs when it loads.
    if (page != NULL && loaded) {
        GVariantDict arguments;
        g_variant_dict_init(&arguments, NULL);
        g_variant_dict_insert(&arguments, "e", "s", (const char *)data);
        webkit_web_view_call_async_javascript_function(page, "window.ollama?.event(JSON.parse(e))", -1,
                                                       g_variant_dict_end(&arguments), NULL, NULL, NULL,
                                                       NULL, NULL);
    }
    g_free(data);
    return G_SOURCE_REMOVE;
}

void sendEvent(const char *json) {
    g_idle_add(eventing, g_strdup(json));
}

typedef struct {
    long call;
    char *result, *error;
} Answer;

static gboolean answering(gpointer data) {
    Answer *a = data;
    Reply *r = replies != NULL ? g_hash_table_lookup(replies, GSIZE_TO_POINTER(a->call)) : NULL;
    if (r != NULL) {
        if (a->error != NULL) {
            webkit_script_message_reply_return_error_message(r->reply, a->error);
        } else {
            JSCValue *value = a->result != NULL && *a->result != '\0'
                                  ? jsc_value_new_from_json(r->context, a->result)
                                  : jsc_value_new_null(r->context);
            webkit_script_message_reply_return_value(r->reply, value);
            g_object_unref(value);
        }
        g_hash_table_remove(replies, GSIZE_TO_POINTER(a->call));
    }
    g_free(a->result);
    g_free(a->error);
    g_free(a);
    return G_SOURCE_REMOVE;
}

void replyToPage(long call, const char *result, const char *error) {
    Answer *a = g_new(Answer, 1);
    a->call = call;
    a->result = g_strdup(result);
    a->error = g_strdup(error);
    g_idle_add(answering, a);
}

static gboolean zooming(gpointer data) {
    zoom = *(double *)data;
    if (page != NULL) {
        webkit_web_view_set_zoom_level(page, zoom);
    }
    g_free(data);
    return G_SOURCE_REMOVE;
}

void setZoom(double factor) {
    double *z = g_new(double, 1);
    *z = factor;
    g_idle_add(zooming, z);
}
