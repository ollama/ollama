#import "app_darwin.h"
#import "window_darwin.h"
#import "../../updater/updater_darwin.h"
#import <AppKit/AppKit.h>
#import <Cocoa/Cocoa.h>
#import <CoreServices/CoreServices.h>
#import <Security/Security.h>
#import <objc/runtime.h>
#include <errno.h>
#include <libproc.h>
#include <stdlib.h>
#include <sys/file.h>
#include <unistd.h>

extern NSString *SystemWidePath;

@interface AppDelegate ()
@property(strong, nonatomic) NSStatusItem *statusItem;
@property(assign, nonatomic) BOOL updateAvailable;
@property(assign, nonatomic) BOOL systemShutdownInProgress;
@property(strong, nonatomic) NSMenuItem *updateAvailableMenuItem;
@property(strong, nonatomic) NSMenuItem *restartMenuItem;
@end

@implementation AppDelegate

bool startHidden; // Set in run before initialization

static NSBundle *OllamaResourceBundle(void) {
    NSBundle *bundle = [NSBundle mainBundle];
    if ([bundle.bundlePath hasSuffix:@".app"]) {
        return bundle;
    }

    NSString *cwdPath = [[NSFileManager defaultManager] currentDirectoryPath];
    NSArray<NSString *> *bundlePaths = @[
        [cwdPath stringByAppendingPathComponent:@"darwin/Ollama.app"],
        [cwdPath stringByAppendingPathComponent:@"app/darwin/Ollama.app"],
    ];
    for (NSString *bundlePath in bundlePaths) {
        if ([[NSFileManager defaultManager] fileExistsAtPath:bundlePath]) {
            return [NSBundle bundleWithPath:bundlePath];
        }
    }

    return bundle;
}

static NSImage *ollamaApplicationIcon(void) {
    NSBundle *bundle = OllamaResourceBundle();
    NSString *iconPath = [bundle pathForResource:@"icon" ofType:@"icns"];
    if (iconPath == nil) {
        return [NSApp applicationIconImage];
    }
    return [[NSImage alloc] initWithContentsOfFile:iconPath];
}

- (void)application:(NSApplication *)application openURLs:(NSArray<NSURL *> *)urls {
    for (NSURL *url in urls) {
        if ([url.scheme isEqualToString:@"ollama"]) {
            NSString *path = url.path;

            if (path && ([path isEqualToString:@"/connect"] || [url.host isEqualToString:@"connect"])) {
                // Special case: handle connect by opening browser instead of app
                handleConnectURL();
            } else if (path && ([path isEqualToString:@"/apps"] || [url.host isEqualToString:@"apps"])) {
                [self appsUI];
            } else {
                [self openUI];
            }

            break;
        }
    }
}

- (void)applicationDidFinishLaunching:(NSNotification *)aNotification {
    watchNotices();
    // Register for system shutdown/restart notification so we can allow termination
    [[[NSWorkspace sharedWorkspace] notificationCenter]
        addObserver:self
           selector:@selector(systemWillPowerOff:)
               name:NSWorkspaceWillPowerOffNotification
             object:nil];

    // if we're in development mode, set the app icon
    NSString *bundlePath = [[NSBundle mainBundle] bundlePath];
    if (![bundlePath hasSuffix:@".app"]) {
        NSImage *customIcon = ollamaApplicationIcon();
        if (customIcon != nil) {
            [NSApp setApplicationIconImage:customIcon];
        }
    }

    // Create status item and menu
    NSMenu *menu = [[NSMenu alloc] init];
    [menu setAutoenablesItems:NO];

    NSMenuItem *appsMenuItem =
        [[NSMenuItem alloc] initWithTitle:@"Open Ollama"
                                   action:@selector(openUI)
                            keyEquivalent:@""];
    [appsMenuItem setTarget:self];
    [menu addItem:appsMenuItem];

    [menu addItemWithTitle:@"Settings"
                    action:@selector(settingsUI)
             keyEquivalent:@","];
    [menu addItem:[NSMenuItem separatorItem]];

    self.updateAvailableMenuItem =
        [[NSMenuItem alloc] initWithTitle:@"An update is available"
                                   action:nil
                            keyEquivalent:@""];
    [self.updateAvailableMenuItem setEnabled:NO];
    [self.updateAvailableMenuItem setHidden:YES];
    [menu addItem:self.updateAvailableMenuItem];

    self.restartMenuItem =
        [[NSMenuItem alloc] initWithTitle:@"Restart to update"
                                   action:@selector(startUpdate)
                            keyEquivalent:@""];
    [self.restartMenuItem setTarget:self];
    [self.restartMenuItem setHidden:YES];
    [menu addItem:self.restartMenuItem];

    [menu addItem:[NSMenuItem separatorItem]];

    [menu addItemWithTitle:@"Quit Ollama"
                    action:@selector(quit)
             keyEquivalent:@"q"];

    self.statusItem = [[NSStatusBar systemStatusBar]
        statusItemWithLength:NSVariableStatusItemLength];
    [self.statusItem addObserver:self
                      forKeyPath:@"button.effectiveAppearance"
                         options:NSKeyValueObservingOptionNew |
                                 NSKeyValueObservingOptionInitial
                         context:nil];

    self.statusItem.menu = menu;
    [self refreshStatusItem];

    // Application menu
    NSString *appName = @"Ollama";

    NSMenu *mainMenu = [[NSMenu alloc] init];
    NSMenuItem *appMenuItem = [[NSMenuItem alloc] initWithTitle:appName
                                                        action:nil
                                                 keyEquivalent:@""];
    NSMenu *appMenu = [[NSMenu alloc] initWithTitle:appName];
    [appMenuItem setSubmenu:appMenu];
    [mainMenu addItem:appMenuItem];

    [appMenu addItemWithTitle:[NSString stringWithFormat:@"About %@", appName]
                       action:@selector(aboutOllama)
                keyEquivalent:@""];
    [appMenu addItem:[NSMenuItem separatorItem]];
    [appMenu addItemWithTitle:@"Settings..."
                    action:@selector(settingsUI)
                keyEquivalent:@","];
    [appMenu addItem:[NSMenuItem separatorItem]];
    [appMenu addItemWithTitle:[NSString stringWithFormat:@"Hide %@", appName]
                       action:@selector(hide:)
                keyEquivalent:@"h"];

    NSMenuItem *hideOthers = [[NSMenuItem alloc] initWithTitle:@"Hide Others" action:@selector(hideOtherApplications:) keyEquivalent:@"h"];
    hideOthers.keyEquivalentModifierMask = NSEventModifierFlagOption | NSEventModifierFlagCommand;
    [appMenu addItem:hideOthers];
    [appMenu addItemWithTitle:@"Show All"
                       action:@selector(unhideAllApplications:)
                keyEquivalent:@""];
    [appMenu addItem:[NSMenuItem separatorItem]];
    [appMenu addItemWithTitle:[NSString stringWithFormat:@"Quit %@", appName]
                       action:@selector(terminate:)
                keyEquivalent:@"q"];

    NSMenuItem *fileMenuItem = [[NSMenuItem alloc] init];
    NSMenu *fileMenu        = [[NSMenu alloc] initWithTitle:@"File"];

    NSMenuItem *newChatItem = [[NSMenuItem alloc] initWithTitle:@"New Chat"
                                                    action:@selector(newChat)
                                                keyEquivalent:@"n"];
    [newChatItem setTarget:self];
    [fileMenu addItem:newChatItem];
    // An incognito chat isn't kept or listed (app/ui's incognito chats).
    NSMenuItem *incognitoItem = [[NSMenuItem alloc] initWithTitle:@"New Incognito Chat"
                                                         action:@selector(newIncognitoChat)
                                                  keyEquivalent:@"N"];
    [incognitoItem setTarget:self];
    [fileMenu addItem:incognitoItem];
    [fileMenu addItem:[NSMenuItem separatorItem]];

    NSMenuItem *closeItem = [[NSMenuItem alloc] initWithTitle:@"Close Window" action:@selector(performClose:) keyEquivalent:@"w"];
    [fileMenu addItem:closeItem];
    [fileMenuItem setSubmenu:fileMenu];
    [mainMenu addItem:fileMenuItem];

    NSMenuItem *editMenuItem = [[NSMenuItem alloc] init];
    NSMenu *editMenu = [[NSMenu alloc] initWithTitle:@"Edit"];

    [editMenu addItemWithTitle:@"Undo"
                        action:@selector(undo:)
                 keyEquivalent:@"z"];
    [editMenu addItemWithTitle:@"Redo"
                        action:@selector(redo:)
                 keyEquivalent:@"Z"];
    [editMenu addItem:[NSMenuItem separatorItem]];
    [editMenu addItemWithTitle:@"Cut"
                        action:@selector(cut:)
                 keyEquivalent:@"x"];
    [editMenu addItemWithTitle:@"Copy"
                        action:@selector(copy:)
                 keyEquivalent:@"c"];
    [editMenu addItemWithTitle:@"Paste"
                        action:@selector(paste:)
                 keyEquivalent:@"v"];
    [editMenu addItemWithTitle:@"Select All"
                        action:@selector(selectAll:)
                 keyEquivalent:@"a"];

    [editMenuItem setSubmenu:editMenu];
    [mainMenu addItem:editMenuItem];

    // View: what the chat shows. The page ticks Show Thinking.
    NSMenuItem *viewMenuItem = [[NSMenuItem alloc] init];
    NSMenu *viewMenu = [[NSMenu alloc] initWithTitle:@"View"];
    NSMenuItem *sidebarItem = [[NSMenuItem alloc] initWithTitle:@"Sidebar"
                                                        action:@selector(toggleSidebar)
                                                 keyEquivalent:@"b"];
    [sidebarItem setTarget:self];
    [viewMenu addItem:sidebarItem];
    NSMenuItem *changesItem = [[NSMenuItem alloc] initWithTitle:@"Changes"
                                                        action:@selector(toggleChanges)
                                                 keyEquivalent:@"D"];
    [changesItem setTarget:self];
    [viewMenu addItem:changesItem];
    [viewMenu addItem:[NSMenuItem separatorItem]];
    NSMenuItem *thinkingItem = [[NSMenuItem alloc] initWithTitle:@"Show Thinking"
                                                         action:@selector(toggleThinking)
                                                  keyEquivalent:@"t"];
    thinkingItem.keyEquivalentModifierMask = NSEventModifierFlagControl;
    [thinkingItem setTarget:self];
    thinkingItem.tag = ShowThinkingMenuTag;
    [viewMenu addItem:thinkingItem];
    [viewMenuItem setSubmenu:viewMenu];
    [mainMenu addItem:viewMenuItem];

    NSMenuItem *windowMenuItem = [[NSMenuItem alloc] init];
    NSMenu *windowMenu         = [[NSMenu alloc] initWithTitle:@"Window"];
    [windowMenu addItemWithTitle:@"Minimize"
                          action:@selector(performMiniaturize:)
                   keyEquivalent:@"m"];
    [windowMenu addItemWithTitle:@"Zoom"
                          action:@selector(performZoom:)
                   keyEquivalent:@""];
    [windowMenu addItem:[NSMenuItem separatorItem]];
    [windowMenu addItemWithTitle:@"Bring All to Front"
                          action:@selector(arrangeInFront:)
                   keyEquivalent:@""];
    [windowMenuItem setSubmenu:windowMenu];
    [mainMenu addItem:windowMenuItem];
    [NSApp setWindowsMenu:windowMenu];

    NSMenuItem *helpMenuItem = [[NSMenuItem alloc] init];
    NSMenu *helpMenu         = [[NSMenu alloc] initWithTitle:@"Help"];
    [helpMenu addItemWithTitle:[NSString stringWithFormat:@"%@ Help", appName]
                        action:@selector(openHelp:)
                 keyEquivalent:@"?"];
    NSMenuItem *keysItem = [[NSMenuItem alloc] initWithTitle:@"Keyboard Shortcuts"
                                                     action:@selector(toggleKeys)
                                              keyEquivalent:@"/"];
    [keysItem setTarget:self];
    [helpMenu addItem:keysItem];
    [helpMenu addItem:[NSMenuItem separatorItem]];
    NSMenuItem *developerItem = [[NSMenuItem alloc] initWithTitle:@"Developer Mode"
                                                          action:@selector(toggleDeveloper)
                                                   keyEquivalent:@""];
    [developerItem setTarget:self];
    developerItem.tag = DeveloperModeMenuTag;
    [helpMenu addItem:developerItem];
    [helpMenuItem setSubmenu:helpMenu];
    [mainMenu addItem:helpMenuItem];
    [NSApp setHelpMenu:helpMenu];
    [NSApp setMainMenu:mainMenu];

    BOOL hidden = [NSApp isHidden];
    dispatch_async(dispatch_get_main_queue(), ^{
        if (hidden || startHidden) {
            darwinStartHiddenTasks();
        } else {
            darwinShowPendingUpdate();
            // A new chat, where onboarding happens too the first time, or
            // what an ollama:// link asked for.
            StartUI("/");
        }
    });
}

- (BOOL)applicationShouldHandleReopen:(NSApplication *)sender hasVisibleWindows:(BOOL)hasVisibleWindows {
    ShowUI();
    return YES;
}

- (void)aboutOllama {
    [[NSApplication sharedApplication] orderFrontStandardAboutPanel:nil];
    [NSApp activateIgnoringOtherApps:YES];
}

- (void)openHelp:(id)sender {
    NSURL *url = [NSURL URLWithString:@"https://docs.ollama.com/"];
    [[NSWorkspace sharedWorkspace] openURL:url];
}

- (void)settingsUI {
    [self uiRequest:@"/settings"];
}

- (void)toggleThinking {
    toggleView("thinking");
}

- (void)toggleSidebar {
    toggleView("sidebar");
}

- (void)toggleChanges {
    toggleView("changes");
}

- (void)toggleKeys {
    toggleView("keys");
}

- (void)toggleDeveloper {
    toggleView("developer");
}

- (void)openUI {
    [self uiRequest:@"/"];
}

- (void)appsUI {
    [self uiRequest:@"/connect"];
}

- (void)newChat {
    [self uiRequest:@"/c/new"];
}

- (void)newIncognitoChat {
    [self uiRequest:@"/c/incognito"];
}

- (void)uiRequest:(NSString *)path {
    StartUI([path UTF8String]);
}

- (void)startUpdate {
    StartUpdate();
}

- (void)systemWillPowerOff:(NSNotification *)notification {
    // Set flag so applicationShouldTerminate: knows to allow termination.
    // The system will call applicationShouldTerminate: after posting this notification.
    self.systemShutdownInProgress = YES;
}

- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication *)sender {
    if (self.systemShutdownInProgress) {
        // AppKit exits directly at logout. The code after [NSApp run]
        // that saves the chats on a normal Quit won't run.
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            CloseChats();
            // AppKit is waiting in its termination run loop.
            CFRunLoopPerformBlock(CFRunLoopGetMain(), kCFRunLoopCommonModes, ^{
                [sender replyToApplicationShouldTerminate:YES];
            });
            CFRunLoopWakeUp(CFRunLoopGetMain());
        });
        return NSTerminateLater;
    }
    // Cmd+Q can arrive from the app switcher even after Cmd+W closed the
    // window. Leave the server running until Quit from the status item.
    quitToMenuBar();
    // Dismiss standalone panels like About Ollama as well.
    for (NSWindow *window in sender.windows) {
        if ([window isKindOfClass:[NSPanel class]] && !window.isSheet && window != sender.modalWindow) {
            [window orderOut:nil];
        }
    }
    return NSTerminateCancel;
}

- (void)refreshStatusItem {
    [self.updateAvailableMenuItem setHidden:!self.updateAvailable];
    [self.restartMenuItem setHidden:!self.updateAvailable];

    NSAppearance *appearance = self.statusItem.button.effectiveAppearance;
    NSString *appearanceName = (NSString *)(appearance.name);
    NSString *iconName = @"ollama";
    if (self.updateAvailable) {
        iconName = [iconName stringByAppendingString:@"Update"];
    }
    if ([appearanceName containsString:@"Dark"]) {
        iconName = [iconName stringByAppendingString:@"Dark"];
    }

    NSImage *statusImage;
    statusImage = [OllamaResourceBundle() imageForResource:iconName];
    if (statusImage) {
        [statusImage setTemplate:YES];
        self.statusItem.button.title = @"";
        self.statusItem.button.image = statusImage;
    } else {
        self.statusItem.button.image = nil;
        self.statusItem.button.title = @"Ollama";
    }
}

- (void)observeValueForKeyPath:(NSString *)keyPath
                      ofObject:(id)object
                        change:(NSDictionary<NSKeyValueChangeKey, id> *)change
                       context:(void *)context {
    [self refreshStatusItem];
}

- (void)quit {
    [NSApp stop:self];
    [NSApp postEvent:[NSEvent otherEventWithType:NSEventTypeApplicationDefined
                                        location:NSZeroPoint
                                   modifierFlags:0
                                       timestamp:0
                                    windowNumber:0
                                         context:nil
                                         subtype:0
                                           data1:0
                                           data2:0]
             atStart:YES];
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
/// Remove legacy Ollama login items now that we use a launch agent.
- (void)removeLegacyLoginItems {
    NSString *bundlePrefix = [SystemWidePath stringByDeletingPathExtension];

    LSSharedFileListRef loginItems =
        LSSharedFileListCreate(NULL, kLSSharedFileListSessionLoginItems, NULL);
    if (!loginItems) {
        return;
    }

    UInt32 seed;
    CFArrayRef currentItems = LSSharedFileListCopySnapshot(loginItems, &seed);

    // Mounting an unrelated network share here can block the main thread at launch.
    const LSSharedFileListResolutionFlags flags =
        kLSSharedFileListNoUserInteraction | kLSSharedFileListDoNotMountVolumes;
    for (id item in (__bridge NSArray *)currentItems) {
        CFURLRef itemURL = NULL;
        if (LSSharedFileListItemResolve((LSSharedFileListItemRef)item, flags,
                                        &itemURL, NULL) != noErr || !itemURL) {
            // An unmounted volume can have the same display name as the app.
            continue;
        }

        // Include copies created by Finder's Keep Both option, such as Ollama 2.app.
        NSString *loginPath = [(__bridge NSURL *)itemURL path];
        if ([loginPath hasPrefix:bundlePrefix]) {
            appLogInfo([NSString stringWithFormat:@"removing login item %@", loginPath]);
            LSSharedFileListItemRemove(loginItems, (LSSharedFileListItemRef)item);
        }
        CFRelease(itemURL);
    }
    if (currentItems) {
        CFRelease(currentItems);
    }
    CFRelease(loginItems);
}
#pragma clang diagnostic pop

@end

AppDelegate *appDelegate;
void run(bool sh) {
    // Retain update notifications that arrive while AppKit initializes.
    appDelegate = [[AppDelegate alloc] init];
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
    [NSApp setDelegate:appDelegate];
    startHidden = sh;
    [NSApp run];
    StopUI();
}

static BOOL isOllamaApplication(NSRunningApplication *app) {
    NSString *bundleId = app.bundleIdentifier;
    if (bundleId == nil || bundleId.length == 0) {
        return NO;
    }
    return [bundleId isEqualToString:[[NSBundle mainBundle] bundleIdentifier]] ||
        [bundleId isEqualToString:@"ai.ollama.ollama"] ||
        [bundleId isEqualToString:@"com.electron.ollama"] ||
        [bundleId isEqualToString:@"com.ollama.ollama"];
}

static int appProcessStartTime(pid_t pid, int64_t *startedAt) {
    struct proc_bsdinfo info;
    errno = 0;
    if (proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, sizeof(info)) == sizeof(info)) {
        *startedAt = (int64_t)info.pbi_start_tvsec * 1000000 + info.pbi_start_tvusec;
        return 0;
    }

    // A process can exit between the NSWorkspace snapshot and either
    // kernel lookup. proc_pidinfo can report ESRCH before kill(pid, 0) does.
    int error = errno;
    if (error == ESRCH || (kill(pid, 0) != 0 && errno == ESRCH)) {
        return ESRCH;
    }
    return error ? error : EIO;
}

bool otherOllamaProcesses(AppProcessIdentity **processes, size_t *count) {
    pid_t myPid = getpid();
    // NSWorkspace updates on the main run loop. During startup we may
    // need several fresh snapshots before NSApplication starts running.
    CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0, false);
    NSArray *apps = [[NSWorkspace sharedWorkspace] runningApplications];
    AppProcessIdentity *result = calloc(apps.count, sizeof(*result));
    if (result == NULL && apps.count > 0) {
        return false;
    }

    size_t resultCount = 0;
    for (NSRunningApplication *app in apps) {
        pid_t pid = app.processIdentifier;
        if (!isOllamaApplication(app) || pid == myPid || app.isTerminated) {
            continue;
        }
        if (pid <= 0) {
            appLogInfo([NSString stringWithFormat:
                @"skipping app with invalid pid: %@", app.bundleIdentifier]);
            continue;
        }

        // Tie the NSWorkspace match to the kernel process. Re-read the start
        // time after confirming the current app so PID reuse is rejected.
        int64_t before, after;
        int error = appProcessStartTime(pid, &before);
        if (!error) {
            NSRunningApplication *current =
                [NSRunningApplication runningApplicationWithProcessIdentifier:pid];
            if (!current || current.isTerminated || !isOllamaApplication(current)) {
                continue;
            }
            error = appProcessStartTime(pid, &after);
        }
        if (error == ESRCH || app.isTerminated) {
            continue;
        }
        if (error) {
            appLogInfo([NSString stringWithFormat:
                @"unable to inspect ollama instance %d: %s", pid, strerror(error)]);
            free(result);
            return false;
        }
        if (before == after) {
            result[resultCount++] = (AppProcessIdentity){.pid = pid, .started_at = after};
        }
    }

    *processes = result;
    *count = resultCount;
    return true;
}

AuthorizationRef getSymlinkAuthorization() {
    return getAuthorization(@"Ollama is trying to install its command line "
                            @"interface (CLI) tool.",
                            @"symlink");
}

// Prompt for authorization to install the staged app in /Applications.
//
// Note: this flow must not be executed from the old app instance
//       otherwise the malware scanner will trigger on subsequent
//       AuthorizationExecuteWithPrivileges calls as it can not
//       verify the calling app's signature on the filesystem
//       once the files are removed
bool moveToApplicationsWithAuthorization(const char *staged) {
    int pid, status;
    AuthorizationRef authRef = getAppInstallAuthorization();
    if (authRef == NULL) {
        return NO;
    }

    // Remove existing /Applications/Ollama.app (if any)
    //    - We do this via /bin/rm with elevated privileges
    //
    const char *rmTool = "/bin/rm";
    const char *rmArgs[] = {"-rf", [SystemWidePath UTF8String], NULL};

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    OSStatus err = AuthorizationExecuteWithPrivileges(
        authRef, rmTool, kAuthorizationFlagDefaults, (char *const *)rmArgs,
        NULL);
#pragma clang diagnostic pop

    if (err != errAuthorizationSuccess) {
        appLogInfo([NSString
            stringWithFormat:@"Failed to remove existing %@. err = %d",
                             SystemWidePath, err]);
        AuthorizationFree(authRef, kAuthorizationFlagDestroyRights);
        return NO;
    }

    // wait for the command to finish
    pid = wait(&status);
    if (pid == -1 || !WIFEXITED(status) || WEXITSTATUS(status)) {
        appLogInfo([NSString stringWithFormat:@"rm of %@ failed", SystemWidePath]);
        AuthorizationFree(authRef, kAuthorizationFlagDestroyRights);
        return NO;
    }
    appLogDebug([NSString
        stringWithFormat:@"finished cleaning up prior %@", SystemWidePath]);

    // The staged bundle is already on the destination volume.
    const char *mvArgs[] = {staged, SystemWidePath.fileSystemRepresentation, NULL};

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    err = AuthorizationExecuteWithPrivileges(authRef, "/bin/mv",
                                             kAuthorizationFlagDefaults,
                                             (char *const *)mvArgs, NULL);
#pragma clang diagnostic pop

    if (err != errAuthorizationSuccess) {
        appLogInfo(
            [NSString stringWithFormat:@"Failed to move %s -> %@. err = %d",
                                       staged, SystemWidePath, err]);
        AuthorizationFree(authRef, kAuthorizationFlagDestroyRights);
        return NO;
    }

    // Wait for the command to finish
    pid = wait(&status);
    AuthorizationFree(authRef, kAuthorizationFlagDestroyRights);
    if (pid == -1 || !WIFEXITED(status) || WEXITSTATUS(status)) {
        appLogInfo([NSString stringWithFormat:@"failed to move %s to %@", staged, SystemWidePath]);
        return NO;
    }
    return YES;
}

bool askToMoveToApplications(void) {
    NSAppleEventDescriptor *evt =
        [[NSAppleEventManager sharedAppleEventManager] currentAppleEvent];
    NSAppleEventDescriptor *prop =
        [evt paramDescriptorForKeyword:keyAEPropData];
    if (prop && [prop enumCodeValue] == keyAELaunchedAsLogInItem) {
        return false;
    }
    appLogInfo(@"asking to move to system wide location");

    NSAlert *alert = [[NSAlert alloc] init];
    [alert setMessageText:@"Move to Applications?"];
    [alert setInformativeText:
               @"Ollama works best when run from the Applications directory."];
    [alert addButtonWithTitle:@"Move to Applications"];
    [alert addButtonWithTitle:@"Don't move"];

    [NSApp activateIgnoringOtherApps:YES];

    return [alert runModal] == NSAlertFirstButtonReturn;
}

char *stageAppForMove(void) {
    @autoreleasepool {
        NSFileManager *files = NSFileManager.defaultManager;
        NSError *error = nil;
        NSURL *destination = [NSURL fileURLWithPath:SystemWidePath];
        NSURL *directory = [files URLForDirectory:NSItemReplacementDirectory
                                         inDomain:NSUserDomainMask
                                appropriateForURL:destination
                                           create:YES
                                            error:&error];
        NSURL *staged = [directory URLByAppendingPathComponent:destination.lastPathComponent];
        if (!directory || ![files copyItemAtURL:NSBundle.mainBundle.bundleURL toURL:staged error:&error]) {
            appLogInfo([NSString stringWithFormat:@"unable to stage Ollama: %@", error]);
            if (directory) {
                [files removeItemAtURL:directory error:nil];
            }
            return NULL;
        }
        return strdup(staged.fileSystemRepresentation);
    }
}

bool launchInstalledApp(const char *source, int moveLock) {
    // The new app stops this process on startup. Finish any Downloads
    // permission prompt before giving it control.
    NSFileManager *files = NSFileManager.defaultManager;
    NSURL *original = nil;
    NSURL *trashed = nil;
    NSError *error = nil;
    if (*source) {
        original = [NSURL fileURLWithPath:@(source)];
        if (![files trashItemAtURL:original resultingItemURL:&trashed error:&error]) {
            appLogInfo([NSString stringWithFormat:@"unable to trash %@: %@", original.path, error]);
        }
    }

    if (flock(moveLock, LOCK_UN) != 0) {
        appLogInfo([NSString stringWithFormat:@"unable to release app move lock: %s", strerror(errno)]);
    } else if (launchApp(SystemWidePath.UTF8String, NULL, NULL) > 0) {
        return true;
    }
    if (trashed && ![files moveItemAtURL:trashed toURL:original error:&error]) {
        appLogInfo([NSString stringWithFormat:@"unable to restore %@: %@", original.path, error]);
    }
    return false;
}

// Ordinary launches pass NULL. An update passes either the foreground
// page or an empty string for a background relaunch.
pid_t launchApp(const char *appPath, const char *pageKey, const char *reopen) {
    pid_t pid = getpid();
    appLogInfo([NSString
        stringWithFormat:@"Launching %@ from PID=%d", @(appPath), pid]);
    __block pid_t launchedPID = 0;
    void (^launch)(void) = ^{
        NSURL *url = [NSURL fileURLWithPath:@(appPath)];
        NSError *error = nil;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        NSWorkspaceLaunchOptions options = NSWorkspaceLaunchNewInstance | NSWorkspaceLaunchDefault;
        NSDictionary *configuration = @{};
        if (reopen && *reopen) {
            configuration = @{
                NSWorkspaceLaunchConfigurationArguments : @[ @"--fast-startup" ],
                NSWorkspaceLaunchConfigurationEnvironment : @{ @(pageKey) : @(reopen) },
            };
        } else if (reopen) {
            options |= NSWorkspaceLaunchWithoutActivation;
            configuration = @{ NSWorkspaceLaunchConfigurationArguments : @[ @"hidden", @"--fast-startup" ] };
        }
        NSRunningApplication *app = [[NSWorkspace sharedWorkspace] launchApplicationAtURL:url
            options:options configuration:configuration error:&error];
#pragma clang diagnostic pop
        if (app == nil) {
            appLogInfo([NSString stringWithFormat:@"Could not relaunch Ollama: %@", error]);
            return;
        }
        launchedPID = app.processIdentifier;
    };
    if ([NSThread isMainThread]) {
        launch();
    } else {
        dispatch_sync(dispatch_get_main_queue(), launch);
    }
    return launchedPID;
}

int installSymlink(const char *cliPath) {
    NSString *linkPath = @"/usr/local/bin/ollama";
    NSString *dirPath = @"/usr/local/bin";
    NSError *error = nil;

    NSFileManager *fileManager = [NSFileManager defaultManager];
    NSString *symlinkPath =
        [fileManager destinationOfSymbolicLinkAtPath:linkPath error:&error];
    NSString *resPath = [NSString stringWithUTF8String:cliPath];

    // if the symlink already exists and points to the right place, don't
    // prompt
    if ([symlinkPath isEqualToString:resPath]) {
        appLogDebug(
            @"symbolic link already exists and points to the right place");
        return 0;
    }

    // Get authorization once for both operations
    AuthorizationRef authRef = getSymlinkAuthorization();
    if (authRef == NULL) {
        return NO;
    }

    // Check if /usr/local/bin directory exists, create it if it doesn't
    BOOL isDirectory;
    if (![fileManager fileExistsAtPath:dirPath isDirectory:&isDirectory] || !isDirectory) {
        appLogInfo(@"/usr/local/bin directory does not exist, creating it");
        
        const char *mkdirTool = "/bin/mkdir";
        const char *mkdirArgs[] = {"-p", [dirPath UTF8String], NULL};
        
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        OSStatus err = AuthorizationExecuteWithPrivileges(
            authRef, mkdirTool, kAuthorizationFlagDefaults, (char *const *)mkdirArgs,
            NULL);
        if (err != errAuthorizationSuccess) {
            appLogInfo(@"Failed to create /usr/local/bin directory");
            AuthorizationFree(authRef, kAuthorizationFlagDestroyRights);
            return -1;
        }
        
        // Wait for mkdir to complete
        int status;
        wait(&status);
    }

    // Create the symlink using the same authorization
    const char *toolPath = "/bin/ln";
    const char *args[] = {"-s", "-F", [resPath UTF8String],
                          "/usr/local/bin/ollama", NULL};
    FILE *pipe = NULL;

#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    OSStatus err = AuthorizationExecuteWithPrivileges(
        authRef, toolPath, kAuthorizationFlagDefaults, (char *const *)args,
        &pipe);
    if (err != errAuthorizationSuccess) {
        appLogInfo(@"Failed to create symlink");
        AuthorizationFree(authRef, kAuthorizationFlagDestroyRights);
        return -1;
    }

    AuthorizationFree(authRef, kAuthorizationFlagDestroyRights);
    return 0;
}

void setUpdateAvailable(bool available) {
    dispatch_async(dispatch_get_main_queue(), ^{
        appDelegate.updateAvailable = available;
        [appDelegate refreshStatusItem];
    });
}

void showUpdateError(const char *text) {
    @autoreleasepool {
        NSString *message = @(text);
        dispatch_async(dispatch_get_main_queue(), ^{
            NSAlert *alert = [[[NSAlert alloc] init] autorelease];
            alert.messageText = @"Ollama update";
            alert.informativeText = message;
            [NSApp activateIgnoringOtherApps:YES];
            [alert runModal];
        });
    }
}

void quit() {
    dispatch_async(dispatch_get_main_queue(), ^{
      [appDelegate quit];
    });
}

static SMAppService *loginService(void) {
    return [SMAppService agentServiceWithPlistName:@"com.ollama.ollama.plist"];
}

SMAppServiceStatus loginItemStatus(void) {
    @autoreleasepool {
        return loginService().status;
    }
}

char *setLoginItemEnabled(bool enabled) {
    @autoreleasepool {
        SMAppService *service = loginService();
        NSError *error = nil;
        BOOL ok = enabled ? [service registerAndReturnError:&error]
                          : [service unregisterAndReturnError:&error];
        if (!ok) {
            return strdup(error.localizedDescription.UTF8String ?: "Couldn't change startup at login.");
        }
        return NULL;
    }
}

void removeLegacyLoginItems(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        [appDelegate removeLegacyLoginItems];
    });
}

// confirmAlert asks the person to confirm what the page asks.
bool confirmAlert(const char *text) {
    NSString *message = [NSString stringWithUTF8String:text];
    NSAlert *alert = [[NSAlert alloc] init];
    [alert setAlertStyle:NSAlertStyleWarning];
    [alert setIcon:ollamaApplicationIcon()];

    [alert setMessageText:message];
    [alert addButtonWithTitle:@"Confirm"];
    [alert addButtonWithTitle:@"Cancel"];

    return [alert runModal] == NSAlertFirstButtonReturn;
}
