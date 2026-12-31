#import <Cocoa/Cocoa.h>
#import <UserNotifications/UserNotifications.h>
#import <WebKit/WebKit.h>
#include <stdlib.h>
#include <string.h>
#include "window_darwin.h"

// The page is served from the binary under this scheme, so it needs no
// port and can't reach anything else.
static NSString *const PageScheme = @"ollama-app";
static NSString *const PageHost = @"app";
static NSString *const PagePolicy =
    @"default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    @"img-src 'self' data: https://ollama.com; font-src 'self' data:; connect-src 'self'; "
    @"base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

// Context menu items that would leave the page or open other windows.
static BOOL hiddenMenuItem(NSMenuItem *item) {
    static NSSet<NSString *> *identifiers;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
      identifiers = [[NSSet alloc] initWithArray:@[
          @"WKMenuItemIdentifierGoBack", @"WKMenuItemIdentifierGoForward",
          @"WKMenuItemIdentifierReload", @"WKMenuItemIdentifierOpenLinkInNewWindow",
          @"WKMenuItemIdentifierDownloadLinkedFile", @"WKMenuItemIdentifierOpenImageInNewWindow",
          @"WKMenuItemIdentifierDownloadImage", @"WKMenuItemIdentifierOpenFrameInNewWindow",
          @"WKMenuItemIdentifierOpenMediaInNewWindow", @"WKMenuItemIdentifierDownloadMedia",
      ]];
    });
    if (item.identifier != nil && [identifiers containsObject:item.identifier]) {
        return YES;
    }
    return [item.title containsString:@"Copy Link with Highlight"] ||
           [item.title isEqualToString:@"Services"] || [item.title isEqualToString:@"Share"];
}

// symbol is an SF Symbol as Swift would write
// Image(systemName:).font(.system(size:weight:)), or nil if macOS doesn't
// know it.
static NSImage *symbol(NSString *name, CGFloat size, NSString *weight) {
    static NSDictionary<NSString *, NSNumber *> *weights;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
      weights = [@{
          @"ultralight" : @(NSFontWeightUltraLight), @"thin" : @(NSFontWeightThin),
          @"light" : @(NSFontWeightLight), @"regular" : @(NSFontWeightRegular),
          @"medium" : @(NSFontWeightMedium), @"semibold" : @(NSFontWeightSemibold),
          @"bold" : @(NSFontWeightBold), @"heavy" : @(NSFontWeightHeavy),
          @"black" : @(NSFontWeightBlack),
      } retain];
    });
    NSImage *image = [NSImage imageWithSystemSymbolName:name accessibilityDescription:nil];
    NSImageSymbolConfiguration *config = [NSImageSymbolConfiguration
        configurationWithPointSize:MIN(MAX(size, 1), 256)
                            weight:(weights[weight] ?: @(NSFontWeightRegular)).doubleValue
                             scale:NSImageSymbolScaleMedium];
    return [image imageWithSymbolConfiguration:config];
}

// symbolImage draws an SF Symbol for the page's icons, so they're the very
// glyphs a native app shows. The page asks for
// /symbol/<name>?size=<points>&weight=<weight>&scale=<pixels per point>.
// It's a PNG at that scale (three times by default), in black on clear:
// the page tints it with a mask, and takes its size from the image's. The
// page asks for its screen's scale, which zooming the page raises, so the
// icons stay sharp.
static NSData *symbolImage(NSURL *url) {
    CGFloat size = 15, scale = 3;
    NSString *weight = @"regular";
    NSURLComponents *parts = [NSURLComponents componentsWithURL:url resolvingAgainstBaseURL:NO];
    for (NSURLQueryItem *item in parts.queryItems) {
        if ([item.name isEqualToString:@"size"] && item.value.doubleValue > 0) {
            size = item.value.doubleValue;
        } else if ([item.name isEqualToString:@"weight"] && item.value != nil) {
            weight = item.value;
        } else if ([item.name isEqualToString:@"scale"] && item.value.doubleValue > 0) {
            scale = MIN(MAX(round(item.value.doubleValue), 1), 8);
        }
    }
    NSImage *image = symbol(url.lastPathComponent, size, weight);
    if (image == nil) return nil;

    NSSize points = image.size;
    NSInteger wide = (NSInteger)ceil(points.width * scale), high = (NSInteger)ceil(points.height * scale);
    NSBitmapImageRep *rep = [[[NSBitmapImageRep alloc] initWithBitmapDataPlanes:NULL
                                                                     pixelsWide:wide
                                                                     pixelsHigh:high
                                                                  bitsPerSample:8
                                                                samplesPerPixel:4
                                                                       hasAlpha:YES
                                                                       isPlanar:NO
                                                                 colorSpaceName:NSDeviceRGBColorSpace
                                                                    bytesPerRow:0
                                                                   bitsPerPixel:0] autorelease];
    rep.size = NSMakeSize(wide / scale, high / scale);
    [NSGraphicsContext saveGraphicsState];
    NSGraphicsContext.currentContext = [NSGraphicsContext graphicsContextWithBitmapImageRep:rep];
    [image drawInRect:NSMakeRect((rep.size.width - points.width) / 2, (rep.size.height - points.height) / 2,
                                 points.width, points.height)];
    [NSGraphicsContext restoreGraphicsState];
    return [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
}

// noticeCenter is the system's notifications, or nil when the app runs
// outside a bundle, as it does in development, where asking for it crashes.
static UNUserNotificationCenter *noticeCenter(void) {
    if (NSBundle.mainBundle.bundleIdentifier == nil || ![NSBundle.mainBundle.bundlePath hasSuffix:@".app"]) {
        return nil;
    }
    return UNUserNotificationCenter.currentNotificationCenter;
}

@interface Notices : NSObject <UNUserNotificationCenterDelegate>
@end

@implementation Notices
- (void)userNotificationCenter:(UNUserNotificationCenter *)center
    didReceiveNotificationResponse:(UNNotificationResponse *)response
             withCompletionHandler:(void (^)(void))completionHandler {
    noticeClicked((char *)response.notification.request.identifier.UTF8String);
    completionHandler();
}

- (void)userNotificationCenter:(UNUserNotificationCenter *)center
       willPresentNotification:(UNNotification *)notification
         withCompletionHandler:(void (^)(UNNotificationPresentationOptions))completionHandler {
    completionHandler(UNNotificationPresentationOptionBanner | UNNotificationPresentationOptionList);
}
@end

@interface PageView : WKWebView
@end

@implementation PageView
- (void)willOpenMenu:(NSMenu *)menu withEvent:(NSEvent *)event {
    [super willOpenMenu:menu withEvent:event];
    for (NSMenuItem *item in [NSArray arrayWithArray:menu.itemArray]) {
        if (hiddenMenuItem(item)) {
            [menu removeItem:item];
        }
    }
}

// The button macOS shows beside selected text comes from this, whatever
// writingToolsBehavior says.
- (BOOL)allowsWritingToolsAffordance {
    return NO;
}
@end

@interface PageWindow : NSObject <NSWindowDelegate, WKNavigationDelegate, WKUIDelegate,
                                  WKScriptMessageHandlerWithReply, WKURLSchemeHandler>
@property(retain) NSWindow *window;
@property(retain) PageView *page;
// side is the system's sidebar, behind the page's.
@property(retain) NSSplitViewController *side;
// dev is Vite's dev server, when the page comes from there.
@property(retain) NSURL *dev;
@property(assign) BOOL loaded;
@property(assign) BOOL wantsShow;
@property(copy) NSString *reopen;
@property(assign) BOOL full;
// replies holds each message's reply handler until Go answers it.
@property(retain) NSMutableDictionary<NSNumber *, id> *replies;
@property(assign) long calls;
@end

// pageColor is the page's own (--color-page in index.css), so what a resize
// uncovers, or a window coming back from another Space, matches it until the
// page draws.
static NSColor *pageColor(void) {
    return [NSColor colorWithName:nil
                  dynamicProvider:^NSColor *(NSAppearance *appearance) {
                    NSString *look = [appearance bestMatchFromAppearancesWithNames:@[
                        NSAppearanceNameAqua, NSAppearanceNameDarkAqua
                    ]];
                    BOOL dark = [look isEqualToString:NSAppearanceNameDarkAqua];
                    CGFloat gray = dark ? 22 / 255.0 : 1;
                    return [NSColor colorWithSRGBRed:gray green:gray blue:gray alpha:1];
                  }];
}

// pageWindow is made on the main thread the first time the window opens,
// and kept for the app's life.
static PageWindow *pageWindow;

char *foregroundPage(void) {
    __block char *result = NULL;
    void (^read)(void) = ^{
        NSWindow *window = pageWindow.window;
        if (NSApp.active && window.keyWindow && window.visible && !window.miniaturized) {
            result = strdup((pageWindow.reopen ?: @"new").UTF8String);
        }
    };
    if ([NSThread isMainThread]) {
        read();
    } else {
        dispatch_sync(dispatch_get_main_queue(), read);
    }
    return result;
}

// pageAppearance is the window's, light or dark, if it isn't the Mac's own. The
// page takes its colors from the window.
static NSAppearance *pageAppearance;

static void offerClaudeRestart(void);

@implementation PageWindow

- (instancetype)initWithDev:(NSURL *)dev inspectable:(BOOL)inspectable {
    self = [super init];
    self.dev = dev;
    self.replies = [NSMutableDictionary dictionary];

    // The page reaches up into the title bar, which keeps only the window's
    // buttons. The page drags the window from its own empty spaces.
    NSWindowStyleMask style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                              NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable |
                              NSWindowStyleMaskFullSizeContentView;
    NSWindow *window = [[[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 1200, 820)
                                                    styleMask:style
                                                      backing:NSBackingStoreBuffered
                                                        defer:NO] autorelease];
    window.title = @"Ollama";
    window.titleVisibility = NSWindowTitleHidden;
    window.titlebarAppearsTransparent = YES;
    window.appearance = pageAppearance;
    window.backgroundColor = pageColor();
    window.releasedWhenClosed = NO;
    window.minSize = NSMakeSize(720, 520);
    window.delegate = self;
    [window center];
    [window setFrameAutosaveName:@"OllamaWindow"];
    self.window = window;

    WKWebViewConfiguration *config = [[[WKWebViewConfiguration alloc] init] autorelease];
    [config setURLSchemeHandler:self forURLScheme:PageScheme];
    [config.userContentController addScriptMessageHandlerWithReply:self
                                                      contentWorld:WKContentWorld.pageWorld
                                                              name:@"ollama"];
    // Keep Apple's Writing Tools button out of the page's text fields. The
    // setting is new in macOS 15, so it's set by name.
    if ([config respondsToSelector:NSSelectorFromString(@"setWritingToolsBehavior:")]) {
        [config setValue:@(-1) forKey:@"writingToolsBehavior"];
    }

    // On macOS 27 the page's sidebar shows the system's own, whose glass
    // catches the light around the window. It's as wide as the page's gets
    // (400, at 110%), and the chat covers the rest.
    if (@available(macOS 27.0, *)) {
        NSViewController *empty = [[[NSViewController alloc] init] autorelease];
        empty.view = [[[NSView alloc] init] autorelease];
        self.side = [[[NSSplitViewController alloc] init] autorelease];
        [self.side addSplitViewItem:[NSSplitViewItem sidebarWithViewController:empty]];
        self.side.splitView.accessibilityElement = NO;
        self.side.view.frame = NSMakeRect(0, 0, 440, NSHeight(window.contentView.bounds));
        self.side.view.autoresizingMask = NSViewHeightSizable;
        [window.contentView addSubview:self.side.view];
        [config.userContentController
            addUserScript:[[[WKUserScript alloc]
                              initWithSource:@"document.documentElement.dataset.glass = ''"
                               injectionTime:WKUserScriptInjectionTimeAtDocumentStart
                            forMainFrameOnly:YES] autorelease]];
    }

    PageView *page = [[[PageView alloc] initWithFrame:window.contentView.bounds
                                        configuration:config] autorelease];
    page.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    page.navigationDelegate = self;
    page.UIDelegate = self;
    page.allowsBackForwardNavigationGestures = NO;
    page.allowsMagnification = NO;
    // The page is as big as the person last made it with ⌘+ and ⌘-,
    // which make it at most 110%, as zoom.ts says.
    double zoom = [[NSUserDefaults standardUserDefaults] doubleForKey:@"PageZoom"];
    if (zoom >= 0.5) {
        page.pageZoom = MIN(zoom, 1.1);
    }
    [page setValue:@NO forKey:@"drawsBackground"];
    if (@available(macOS 13.3, *)) {
        page.inspectable = inspectable;
    }
    [window.contentView addSubview:page];
    self.page = page;

    [self placeTrafficLights];
    for (NSNotificationName name in @[
             NSWindowDidResizeNotification, NSWindowDidExitFullScreenNotification,
             NSWindowDidBecomeKeyNotification
         ]) {
        [[NSNotificationCenter defaultCenter] addObserver:self
                                                 selector:@selector(windowChanged:)
                                                     name:name
                                                   object:window];
    }
    NSView *bar = [window standardWindowButton:NSWindowCloseButton].superview.superview;
    bar.postsFrameChangedNotifications = YES;
    [[NSNotificationCenter defaultCenter] addObserver:self
                                             selector:@selector(placeTrafficLights)
                                                 name:NSViewFrameDidChangeNotification
                                               object:bar];

    NSURL *url = dev;
    if (url == nil) {
        NSURLComponents *c = [[[NSURLComponents alloc] init] autorelease];
        c.scheme = PageScheme;
        c.host = PageHost;
        c.path = @"/";
        url = c.URL;
    }
    [page loadRequest:[NSURLRequest requestWithURL:url]];

    // Show the window even if the page is slow to load.
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{
      if (!self.loaded) {
          self.loaded = YES;
          if (self.wantsShow) {
              [self show];
          }
      }
    });
    return self;
}

// The window's buttons sit lower than a plain title bar's, level with the
// page's buttons at the window's top. AppKit lays them out again as
// the window changes, or goes light or dark, so this runs again each time.
static const CGFloat TrafficLightsX = 20, TrafficLightsY = 17;

- (void)placeTrafficLights {
    NSWindow *window = self.window;
    if (window.styleMask & NSWindowStyleMaskFullScreen) {
        return;
    }
    NSButton *close = [window standardWindowButton:NSWindowCloseButton];
    NSButton *mini = [window standardWindowButton:NSWindowMiniaturizeButton];
    NSButton *zoom = [window standardWindowButton:NSWindowZoomButton];
    NSView *bar = close.superview.superview;
    if (bar == nil || mini == nil || zoom == nil) {
        return;
    }
    NSRect frame = bar.frame;
    frame.size.height = NSHeight(close.frame) + 2 * TrafficLightsY;
    frame.origin.y = NSHeight(window.frame) - NSHeight(frame);
    bar.frame = frame;
    CGFloat gap = NSMinX(mini.frame) - NSMaxX(close.frame);
    CGFloat x = TrafficLightsX;
    for (NSButton *button in @[ close, mini, zoom ]) {
        [button setFrameOrigin:NSMakePoint(x, TrafficLightsY)];
        x += NSWidth(button.frame) + gap;
    }
}

// In full screen the window's buttons are gone, and the page's take their room.
- (void)sendFull {
    [self event:self.full ? @"{\"type\":\"window.full\",\"on\":true}"
                          : @"{\"type\":\"window.full\",\"on\":false}"];
}

- (void)windowChanged:(NSNotification *)notification {
    [self placeTrafficLights];
    BOOL full = (self.window.styleMask & NSWindowStyleMaskFullScreen) != 0;
    if (full != self.full) {
        self.full = full;
        [self sendFull];
    }
    if ([notification.name isEqualToString:NSWindowDidBecomeKeyNotification]) {
        [noticeCenter() removeAllDeliveredNotifications];
        offerClaudeRestart();
    }
}

// show brings the window forward once the page has loaded, so it never
// flashes blank.
- (void)show {
    self.wantsShow = YES;
    if (!self.loaded) {
        return;
    }
    [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
    [NSApp unhide:nil];
    [NSApp activateIgnoringOtherApps:YES];
    [self.window makeKeyAndOrderFront:nil];
}

- (void)hide {
    self.wantsShow = NO;
    [self.window orderOut:nil];
}

// Cmd+W and the close button keep the app in the Dock and the page ready
// to reopen.
- (BOOL)windowShouldClose:(NSWindow *)sender {
    [self hide];
    return NO;
}

// trusted reports whether a message or navigation comes from the page.
- (BOOL)trusted:(WKSecurityOrigin *)origin {
    if (self.dev != nil) {
        return [origin.protocol isEqualToString:self.dev.scheme] && [origin.host isEqualToString:self.dev.host] &&
               origin.port == self.dev.port.integerValue;
    }
    return [origin.protocol isEqualToString:PageScheme] && [origin.host isEqualToString:PageHost];
}

- (BOOL)isPageURL:(NSURL *)url {
    if (self.dev != nil) {
        return [url.scheme isEqualToString:self.dev.scheme] && [url.host isEqualToString:self.dev.host] &&
               [url.port isEqual:self.dev.port];
    }
    return [url.scheme isEqualToString:PageScheme] && [url.host isEqualToString:PageHost];
}

// tick sets a menu item's check mark, if the page said whether it's on.
static void tick(NSInteger tag, id on) {
    if (![on isKindOfClass:[NSNumber class]]) {
        return;
    }
    for (NSMenuItem *top in NSApp.mainMenu.itemArray) {
        [top.submenu itemWithTag:tag].state = [on boolValue] ? NSControlStateValueOn : NSControlStateValueOff;
    }
}

// Messages from the page are operations, answered through replyHandler.
// The window answers its own: dragging the window, zooming it, what the page
// shows (window.view, for the menus), and how big the page is
// (window.scale, which sets it if given a factor and says what it is).
- (void)userContentController:(WKUserContentController *)controller
      didReceiveScriptMessage:(WKScriptMessage *)message
                 replyHandler:(void (^)(id reply, NSString *errorMessage))replyHandler {
    if (!message.frameInfo.isMainFrame || ![self trusted:message.frameInfo.securityOrigin] ||
        ![message.body isKindOfClass:[NSDictionary class]] ||
        ![NSJSONSerialization isValidJSONObject:message.body]) {
        replyHandler(nil, @"This page can't do that.");
        return;
    }
    NSDictionary *body = message.body;
    NSString *op = body[@"op"];
    if ([op isEqualToString:@"window.drag"]) {
        [self drag];
        replyHandler(nil, nil);
        return;
    }
    if ([op isEqualToString:@"window.zoom"]) {
        [self zoom];
        replyHandler(nil, nil);
        return;
    }
    // The page says what it shows, so the menus can tick it.
    if ([op isEqualToString:@"window.view"]) {
        NSDictionary *args = [body[@"args"] isKindOfClass:[NSDictionary class]] ? body[@"args"] : nil;
        if ([args[@"reopen"] isKindOfClass:[NSString class]]) {
            self.reopen = args[@"reopen"];
        }
        tick(ShowThinkingMenuTag, args[@"thinking"]);
        tick(DeveloperModeMenuTag, args[@"developer"]);
        replyHandler(nil, nil);
        return;
    }
    if ([op isEqualToString:@"window.scale"]) {
        NSDictionary *args = [body[@"args"] isKindOfClass:[NSDictionary class]] ? body[@"args"] : nil;
        NSNumber *factor = [args[@"factor"] isKindOfClass:[NSNumber class]] ? args[@"factor"] : nil;
        if (factor != nil) {
            self.page.pageZoom = MIN(MAX(factor.doubleValue, 0.5), 1.1);
            [[NSUserDefaults standardUserDefaults] setDouble:self.page.pageZoom forKey:@"PageZoom"];
        }
        replyHandler(@(self.page.pageZoom), nil);
        return;
    }
    NSData *data = [NSJSONSerialization dataWithJSONObject:body options:0 error:nil];
    if (data == nil) {
        replyHandler(nil, @"The message isn't JSON.");
        return;
    }
    long call = ++self.calls;
    self.replies[@(call)] = [[replyHandler copy] autorelease];
    NSString *json = [[[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding] autorelease];
    pageCall(call, (char *)json.UTF8String);
}

- (void)reply:(long)call result:(NSString *)result error:(NSString *)error {
    void (^handler)(id, NSString *) = [[self.replies[@(call)] retain] autorelease];
    [self.replies removeObjectForKey:@(call)];
    if (handler == nil) {
        return;
    }
    if (error != nil) {
        handler(nil, error);
        return;
    }
    id value = nil;
    if (result.length > 0) {
        value = [NSJSONSerialization JSONObjectWithData:[result dataUsingEncoding:NSUTF8StringEncoding]
                                                options:NSJSONReadingFragmentsAllowed
                                                  error:nil];
    }
    handler(value ?: [NSNull null], nil);
}

// drag moves the window from where the mouse went down on the page.
- (void)drag {
    NSWindow *w = self.window;
    NSPoint at = [w convertPointFromScreen:[NSEvent mouseLocation]];
    NSEvent *e = [NSEvent mouseEventWithType:NSEventTypeLeftMouseDown
                                    location:at
                               modifierFlags:0
                                   timestamp:NSProcessInfo.processInfo.systemUptime
                                windowNumber:w.windowNumber
                                     context:nil
                                 eventNumber:0
                                  clickCount:1
                                    pressure:1.0];
    [w performWindowDragWithEvent:e];
}

// zoom does what double-clicking a title bar does, as the person chose.
- (void)zoom {
    NSString *action = [[NSUserDefaults standardUserDefaults] stringForKey:@"AppleActionOnDoubleClick"];
    if ([action isEqualToString:@"Minimize"]) {
        [self.window performMiniaturize:nil];
    } else {
        [self.window performZoom:nil];
    }
}

- (void)event:(NSString *)json {
    if (!self.loaded) {
        // The page asks for what it needs when it loads.
        return;
    }
    [self.page callAsyncJavaScript:@"window.ollama?.event(JSON.parse(e))"
                         arguments:@{@"e" : json}
                           inFrame:nil
                    inContentWorld:WKContentWorld.pageWorld
                 completionHandler:nil];
}

// Links leave the page for the browser.
- (void)webView:(WKWebView *)webView
    decidePolicyForNavigationAction:(WKNavigationAction *)action
                    decisionHandler:(void (^)(WKNavigationActionPolicy))decisionHandler {
    NSURL *url = action.request.URL;
    if ([self isPageURL:url]) {
        decisionHandler(WKNavigationActionPolicyAllow);
        return;
    }
    if ([url.scheme isEqualToString:@"http"] || [url.scheme isEqualToString:@"https"] ||
        [url.scheme isEqualToString:@"mailto"]) {
        [[NSWorkspace sharedWorkspace] openURL:url];
    }
    decisionHandler(WKNavigationActionPolicyCancel);
}

- (WKWebView *)webView:(WKWebView *)webView
    createWebViewWithConfiguration:(WKWebViewConfiguration *)configuration
               forNavigationAction:(WKNavigationAction *)action
                    windowFeatures:(WKWindowFeatures *)features {
    NSURL *url = action.request.URL;
    if ([url.scheme isEqualToString:@"http"] || [url.scheme isEqualToString:@"https"]) {
        [[NSWorkspace sharedWorkspace] openURL:url];
    }
    return nil;
}

- (void)webView:(WKWebView *)webView didFinishNavigation:(WKNavigation *)navigation {
    self.loaded = YES;
    [self sendFull];
    if (self.wantsShow) {
        [self show];
    }
}

- (void)webViewWebContentProcessDidTerminate:(WKWebView *)webView {
    [webView reload];
}

- (void)webView:(WKWebView *)webView
    runJavaScriptConfirmPanelWithMessage:(NSString *)message
                        initiatedByFrame:(WKFrameInfo *)frame
                       completionHandler:(void (^)(BOOL))completionHandler {
    completionHandler(confirmAlert(message.UTF8String));
}

- (void)webView:(WKWebView *)webView
    runJavaScriptAlertPanelWithMessage:(NSString *)message
                      initiatedByFrame:(WKFrameInfo *)frame
                     completionHandler:(void (^)(void))completionHandler {
    NSAlert *alert = [[[NSAlert alloc] init] autorelease];
    alert.messageText = message;
    [alert beginSheetModalForWindow:self.window
                  completionHandler:^(NSModalResponse response) {
                    completionHandler();
                  }];
}

// The page's files come from Go. Any path without a file is the page. Its
// icons are SF Symbols, drawn here.
- (void)webView:(WKWebView *)webView startURLSchemeTask:(id<WKURLSchemeTask>)task {
    NSURL *url = task.request.URL;
    NSString *path = url.path.length > 0 ? url.path : @"/";
    if ([url.host isEqualToString:PageHost] && [path hasPrefix:@"/symbol/"]) {
        NSData *png = symbolImage(url);
        // In development the page is from Vite, and a mask from elsewhere
        // shows only if it's allowed.
        NSDictionary *headers = @{
            @"Content-Type" : @"image/png",
            @"Cache-Control" : @"max-age=31536000, immutable",
            @"Access-Control-Allow-Origin" : @"*",
        };
        NSHTTPURLResponse *response = [[[NSHTTPURLResponse alloc] initWithURL:url
                                                                    statusCode:png ? 200 : 404
                                                                   HTTPVersion:@"HTTP/1.1"
                                                                  headerFields:png ? headers : @{}] autorelease];
        [task didReceiveResponse:response];
        if (png) [task didReceiveData:png];
        [task didFinish];
        return;
    }
    int length = 0;
    char *type = NULL;
    void *bytes = NULL;
    if ([url.host isEqualToString:PageHost]) {
        bytes = pageAsset((char *)path.UTF8String, &length, &type);
        if (bytes == NULL && path.pathExtension.length == 0) {
            bytes = pageAsset("/index.html", &length, &type);
        }
    }
    if (bytes == NULL) {
        NSHTTPURLResponse *response = [[[NSHTTPURLResponse alloc] initWithURL:url
                                                                    statusCode:404
                                                                   HTTPVersion:@"HTTP/1.1"
                                                                  headerFields:@{}] autorelease];
        [task didReceiveResponse:response];
        [task didFinish];
        return;
    }
    NSString *contentType = [NSString stringWithUTF8String:type];
    free(type);
    NSData *data = [NSData dataWithBytesNoCopy:bytes length:length freeWhenDone:YES];
    NSDictionary *headers = @{
        @"Content-Type" : contentType,
        @"Content-Security-Policy" : PagePolicy,
        @"Cache-Control" : @"no-cache",
    };
    NSHTTPURLResponse *response = [[[NSHTTPURLResponse alloc] initWithURL:url
                                                                statusCode:200
                                                               HTTPVersion:@"HTTP/1.1"
                                                              headerFields:headers] autorelease];
    [task didReceiveResponse:response];
    [task didReceiveData:data];
    [task didFinish];
}

- (void)webView:(WKWebView *)webView stopURLSchemeTask:(id<WKURLSchemeTask>)task {
}

@end

void openWindow(const char *devURL, bool inspectable) {
    @autoreleasepool {
        NSString *dev = devURL != NULL ? [NSString stringWithUTF8String:devURL] : nil;
        dispatch_async(dispatch_get_main_queue(), ^{
          if (pageWindow == nil) {
              pageWindow = [[PageWindow alloc] initWithDev:(dev.length > 0 ? [NSURL URLWithString:dev] : nil)
                                               inspectable:inspectable];
          }
          [pageWindow show];
        });
    }
}

void setAppearance(const char *look) {
    NSString *name = [NSString stringWithUTF8String:look];
    dispatch_async(dispatch_get_main_queue(), ^{
      NSString *is = @{@"light" : NSAppearanceNameAqua, @"dark" : NSAppearanceNameDarkAqua}[name];
      [pageAppearance release];
      pageAppearance = is != nil ? [[NSAppearance appearanceNamed:is] retain] : nil;
      pageWindow.window.appearance = pageAppearance;
    });
}

void quitToMenuBar(void) {
    @autoreleasepool {
        dispatch_async(dispatch_get_main_queue(), ^{
          [pageWindow hide];
          [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
        });
    }
}

void hideForRestart(bool hide) {
    dispatch_async(dispatch_get_main_queue(), ^{
      static BOOL hidden;
      if (hide && pageWindow.window.visible) {
          [pageWindow hide];
          hidden = YES;
      } else if (!hide && hidden) {
          [pageWindow show];
          hidden = NO;
      }
    });
}

void sendEvent(const char *json) {
    @autoreleasepool {
        NSString *e = [NSString stringWithUTF8String:json];
        dispatch_async(dispatch_get_main_queue(), ^{
          [pageWindow event:e];
        });
    }
}

void replyToPage(long call, const char *result, const char *error) {
    @autoreleasepool {
        NSString *r = result != NULL ? [NSString stringWithUTF8String:result] : nil;
        NSString *e = error != NULL ? [NSString stringWithUTF8String:error] : nil;
        dispatch_async(dispatch_get_main_queue(), ^{
          [pageWindow reply:call result:r error:e];
        });
    }
}

void watchNotices(void) {
    noticeCenter().delegate = [[Notices alloc] init];
}

void keepAwake(bool on) {
    static id<NSObject> working;
    @synchronized([NSProcessInfo class]) {
        if (on && !working) {
            working = [[[NSProcessInfo processInfo] beginActivityWithOptions:NSActivityUserInitiated
                                                                      reason:@"Ollama is working"] retain];
        } else if (!on && working) {
            [[NSProcessInfo processInfo] endActivity:working];
            [working release];
            working = nil;
        }
    }
}

void notifyPerson(const char *chat, const char *title, const char *body) {
    @autoreleasepool {
        UNMutableNotificationContent *content = [[[UNMutableNotificationContent alloc] init] autorelease];
        content.title = [NSString stringWithUTF8String:title];
        content.body = [NSString stringWithUTF8String:body];
        // One chat has one notification, its latest.
        UNNotificationRequest *request =
            [UNNotificationRequest requestWithIdentifier:[NSString stringWithUTF8String:chat] content:content trigger:nil];
        dispatch_async(dispatch_get_main_queue(), ^{
          UNUserNotificationCenter *center = noticeCenter();
          if (center == nil || (NSApp.active && pageWindow.window.keyWindow)) {
              return;
          }
          // macOS asks the person the first time, and remembers.
          [center requestAuthorizationWithOptions:UNAuthorizationOptionAlert
                                completionHandler:^(BOOL granted, NSError *error) {
                                  if (granted) {
                                      [center addNotificationRequest:request withCompletionHandler:nil];
                                  }
                                }];
        });
    }
}

// Never bring up our window to ask, including when starting at login.
static BOOL askClaude;

static NSArray<NSRunningApplication *> *claudeApps(void) {
    return [NSRunningApplication runningApplicationsWithBundleIdentifier:@"com.anthropic.claudefordesktop"];
}

bool claudeRunning(void) {
    @autoreleasepool {
        for (NSRunningApplication *app in claudeApps()) {
            if (!app.isTerminated) {
                return true;
            }
        }
        return false;
    }
}

bool quitClaude(int pid) {
    __block BOOL quitting = NO;
    dispatch_sync(dispatch_get_main_queue(), ^{
      NSArray<NSRunningApplication *> *apps = claudeApps();
      NSRunningApplication *app = apps.firstObject;
      if (apps.count == 1 && app.processIdentifier == pid && !app.isTerminated) {
          quitting = [app terminate];
      }
    });
    return quitting;
}

static void offerClaudeRestart(void) {
    NSWindow *window = pageWindow.window;
    if (!askClaude || !window.isKeyWindow || !window.isVisible || window.attachedSheet) {
        return;
    }
    askClaude = NO;
    NSRunningApplication *app = claudeApps().firstObject;
    if (!app || app.isTerminated) {
        claudeRestartChoice(0, NULL);
        return;
    }
    NSAlert *alert = [[[NSAlert alloc] init] autorelease];
    alert.messageText = @"Restart Claude required";
    alert.informativeText = @"Claude Desktop needs to restart to continue using Ollama models.";
    [[alert addButtonWithTitle:@"Restart Claude"] setKeyEquivalent:@""];
    [alert beginSheetModalForWindow:window
                  completionHandler:^(NSModalResponse response) {
                    if (response == NSAlertFirstButtonReturn && !app.isTerminated) {
                        claudeRestartChoice(app.processIdentifier, (char *)app.bundleURL.fileSystemRepresentation);
                    } else {
                        claudeRestartChoice(0, NULL);
                    }
                  }];
}

void askToRestartClaude(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
      askClaude = YES;
      offerClaudeRestart();
    });
}
