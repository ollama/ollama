#import <Cocoa/Cocoa.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

// chooseFolder shows an open panel for folders, on the main thread, and
// returns the path chosen, which the caller frees, or NULL.
char *chooseFolder(const char *title, bool hidden) {
    __block char *path = NULL;
    NSString *t = title != NULL && title[0] != 0 ? [NSString stringWithUTF8String:title] : nil;
    void (^run)(void) = ^{
      NSOpenPanel *panel = [NSOpenPanel openPanel];
      panel.canChooseFiles = NO;
      panel.canChooseDirectories = YES;
      panel.canCreateDirectories = YES;
      panel.showsHiddenFiles = hidden;
      if (t != nil) {
          panel.title = t;
          panel.message = t;
      }
      if ([panel runModal] == NSModalResponseOK && panel.URL.path != nil) {
          path = strdup(panel.URL.path.fileSystemRepresentation);
      }
    };
    if ([NSThread isMainThread]) {
        run();
    } else {
        dispatch_sync(dispatch_get_main_queue(), run);
    }
    return path;
}

// chooseFiles shows an open panel for one or more files, on the main
// thread. Return a JSON array so that newlines in names survive.
char *chooseFiles(const char *title) {
    __block char *paths = NULL;
    NSString *t = title != NULL && title[0] != 0 ? [NSString stringWithUTF8String:title] : nil;
    void (^run)(void) = ^{
      NSOpenPanel *panel = [NSOpenPanel openPanel];
      panel.canChooseFiles = YES;
      panel.canChooseDirectories = NO;
      panel.allowsMultipleSelection = YES;
      if (t != nil) {
          panel.title = t;
          panel.prompt = t;
      }
      if ([panel runModal] != NSModalResponseOK || panel.URLs.count == 0) {
          return;
      }
      NSMutableArray<NSString *> *list = [NSMutableArray array];
      for (NSURL *url in panel.URLs) {
          if (url.path != nil) {
              [list addObject:url.path];
          }
      }
      if (list.count > 0) {
          NSData *data = [NSJSONSerialization dataWithJSONObject:list options:0 error:nil];
          if (data != nil) {
              paths = strndup(data.bytes, data.length);
          }
      }
    };
    if ([NSThread isMainThread]) {
        run();
    } else {
        dispatch_sync(dispatch_get_main_queue(), run);
    }
    return paths;
}

// chooseSave shows a save panel for a file called name, on the main thread,
// and returns the path chosen, which the caller frees, or NULL.
char *chooseSave(const char *name) {
    __block char *path = NULL;
    NSString *n = [NSString stringWithUTF8String:name];
    void (^run)(void) = ^{
      NSSavePanel *panel = [NSSavePanel savePanel];
      panel.canCreateDirectories = YES;
      panel.nameFieldStringValue = n;
      if ([panel runModal] == NSModalResponseOK && panel.URL.path != nil) {
          path = strdup(panel.URL.path.fileSystemRepresentation);
      }
    };
    if ([NSThread isMainThread]) {
        run();
    } else {
        dispatch_sync(dispatch_get_main_queue(), run);
    }
    return path;
}
