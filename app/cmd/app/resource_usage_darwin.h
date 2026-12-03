#import <Cocoa/Cocoa.h>

// ResourceUsageView draws loaded-model memory and model disk use as
// segmented bars, in the style of macOS storage settings.
@interface ResourceUsageView : NSView
// Called on the main thread with a model name when its eject button is
// pressed. The row shows "Unloading…" until the model stops being loaded.
@property(copy, nonatomic) void (^unloadHandler)(NSString *name);
// Called on the main thread with a model name when the delete button of a
// model that isn't loaded is pressed. The handler confirms before deleting.
@property(copy, nonatomic) void (^deleteHandler)(NSString *name);
// Clears hover highlighting, for when the menu closes.
- (void)resetHover;
// Restores a row's eject button after its unload request failed.
- (void)unloadFailed:(NSString *)name;
// usage is the object decoded from ResourceUsageJSON. Returns YES when the
// view's height changed.
- (BOOL)updateWithUsage:(NSDictionary *)usage;
@end
