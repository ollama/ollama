#import "resource_usage_darwin.h"

// cgo compiles this file without ARC, so autorelease what is allocated here.

static const CGFloat kViewWidth = 310;
static const CGFloat kInset = 16;
static const CGFloat kBarHeight = 10;
static const CGFloat kSegmentGap = 1.5;
static const NSUInteger kMaxModelRows = 8;
static const CGFloat kCountColumnWidth = 44;
// Longer than the server waits for in-flight requests before most unloads.
static const NSTimeInterval kUnloadTimeout = 60;

// Sizes always read in GB (binary, as macOS reports RAM) so values line up.
static NSString *formatBytes(long long bytes) {
    if (bytes <= 0) {
        return @"0 GB";
    }
    double gb = (double)bytes / (double)(1ULL << 30);
    if (gb < 0.05) {
        return @"<0.1 GB";
    }
    return [NSString stringWithFormat:@"%.1f GB", gb];
}

static long long numberValue(NSDictionary *dict, NSString *key) {
    id value = dict[key];
    return [value isKindOfClass:[NSNumber class]] ? [value longLongValue] : 0;
}

// Model colors, indexed by the palette slot the Go side assigns. Must hold
// modelPaletteSize entries. System colors adapt to light and dark appearance.
static NSColor *modelPaletteColor(long long slot) {
    NSArray<NSColor *> *palette = @[
        [NSColor systemBlueColor], [NSColor systemGreenColor], [NSColor systemOrangeColor],
        [NSColor systemPinkColor], [NSColor systemTealColor], [NSColor systemIndigoColor],
        [NSColor systemYellowColor], [NSColor systemBrownColor],
    ];
    if (slot < 0 || slot >= (long long)palette.count) {
        return [NSColor systemGrayColor]; // "Other"
    }
    return palette[slot];
}

// Loaded models use the full color; models only on disk use a pale tint.
// Dark backgrounds need a stronger tint to keep the hue readable.
static NSColor *modelColor(NSDictionary *m, BOOL loaded) {
    NSColor *color = modelPaletteColor([m[@"color"] isKindOfClass:[NSNumber class]] ? [m[@"color"] longLongValue] : -1);
    if (loaded) {
        return color;
    }
    NSAppearanceName match = [[NSAppearance currentDrawingAppearance]
        bestMatchFromAppearancesWithNames:@[ NSAppearanceNameAqua, NSAppearanceNameDarkAqua ]];
    CGFloat alpha = [match isEqualToString:NSAppearanceNameDarkAqua] ? 0.5 : 0.35;
    if ([[NSWorkspace sharedWorkspace] accessibilityDisplayShouldIncreaseContrast]) {
        alpha += 0.25; // Increase Contrast: keep tints clearly distinct
    }
    return [color colorWithAlphaComponent:alpha];
}

// The empty part of a bar.
static NSColor *barTrackColor(void) {
    BOOL increased = [[NSWorkspace sharedWorkspace] accessibilityDisplayShouldIncreaseContrast];
    return [[NSColor labelColor] colorWithAlphaComponent:increased ? 0.2 : 0.08];
}

static NSDictionary *dictValue(NSDictionary *dict, NSString *key) {
    id value = dict[key];
    return [value isKindOfClass:[NSDictionary class]] ? value : @{};
}

static NSDictionary *withTruncation(NSDictionary *attrs, NSLineBreakMode mode) {
    NSMutableParagraphStyle *style = [[[NSMutableParagraphStyle alloc] init] autorelease];
    style.lineBreakMode = mode;
    NSMutableDictionary *result = [[attrs mutableCopy] autorelease];
    result[NSParagraphStyleAttributeName] = style;
    return result;
}

// Exposes a row's drawn eject or delete button to VoiceOver.
@interface RowActionAccessibilityButton : NSAccessibilityElement
@property(copy, nonatomic) void (^press)(void);
@end

@implementation RowActionAccessibilityButton
- (BOOL)accessibilityPerformPress {
    if (self.press) {
        self.press();
    }
    return YES;
}
@end

@interface ResourceUsageView ()
@property(strong, nonatomic) NSDictionary *usage;
// One entry per drawn model row: name, loaded, cloud, row and action rects.
@property(strong, nonatomic) NSMutableArray<NSDictionary *> *rowLayouts;
@property(copy, nonatomic) NSString *hoveredModel;
// Models with an unload in flight, mapped to when it was requested.
@property(strong, nonatomic) NSMutableDictionary<NSString *, NSDate *> *unloading;
@property(strong, nonatomic) NSTrackingArea *trackingArea;
// Width of the value column in the Memory and Disk keys, shared so the labels
// line up across both rows and stay put as values change.
@property(assign, nonatomic) CGFloat keyValueWidth;
@end

@implementation ResourceUsageView

- (instancetype)initWithFrame:(NSRect)frameRect {
    self = [super initWithFrame:NSMakeRect(0, 0, kViewWidth, 60)];
    if (self) {
        [self setAccessibilityRole:NSAccessibilityGroupRole];
        [self setAccessibilityLabel:@"Model resource usage"];
        self.rowLayouts = [NSMutableArray array];
        [[[NSWorkspace sharedWorkspace] notificationCenter] addObserver:self
                                                               selector:@selector(displayOptionsChanged:)
                                                                   name:NSWorkspaceAccessibilityDisplayOptionsDidChangeNotification
                                                                 object:nil];
        self.unloading = [NSMutableDictionary dictionary];
    }
    return self;
}

- (BOOL)isFlipped {
    return YES;
}

- (NSDictionary *)titleAttrs {
    return @{
        NSFontAttributeName : [NSFont systemFontOfSize:12 weight:NSFontWeightSemibold],
        NSForegroundColorAttributeName : [NSColor labelColor],
    };
}

- (NSDictionary *)keyValueAttrs {
    return @{
        NSFontAttributeName : [NSFont monospacedDigitSystemFontOfSize:11.5 weight:NSFontWeightRegular],
        NSForegroundColorAttributeName : [NSColor secondaryLabelColor],
    };
}

- (NSDictionary *)detailAttrs {
    return @{
        NSFontAttributeName : [NSFont systemFontOfSize:11.5],
        NSForegroundColorAttributeName : [NSColor secondaryLabelColor],
    };
}

// Layout and drawing share one pass so height always matches what is drawn.
- (CGFloat)layoutAndDraw:(BOOL)draw {
    CGFloat width = kViewWidth - kInset * 2;
    CGFloat y = 6;

    NSString *error = [self.usage[@"error"] isKindOfClass:[NSString class]] ? self.usage[@"error"] : nil;
    if (error.length == 0 && self.usage[@"memory"] == nil) {
        error = @"Loading…"; // before the first refresh lands
    }
    if (error.length > 0) {
        if (draw) {
            [error drawAtPoint:NSMakePoint(kInset, y) withAttributes:[self detailAttrs]];
        }
        return y + 22;
    }

    // Size the key's value column for three-digit GB values, or wider if a
    // current value needs it.
    CGFloat valueWidth = [formatBytes(999LL << 30) sizeWithAttributes:[self keyValueAttrs]].width;
    for (NSString *key in @[ @"memory", @"disk" ]) {
        NSDictionary *split = dictValue(self.usage, key);
        for (NSString *part in @[ @"models", @"cache" ]) {
            NSString *value = formatBytes(numberValue(split, part));
            valueWidth = MAX(valueWidth, [value sizeWithAttributes:[self keyValueAttrs]].width);
        }
    }
    self.keyValueWidth = ceil(valueWidth);

    id rawModels = self.usage[@"models"];
    NSArray *models = [rawModels isKindOfClass:[NSArray class]] ? rawModels : @[];

    // Memory is drawn against total RAM; Disk against model storage, so each
    // model's share stays visible on large drives.
    y = [self drawSplit:dictValue(self.usage, @"memory") title:@"Memory"
               segments:[self memorySegments:models] useCapacity:YES y:y width:width draw:draw];
    y += 8;
    NSDictionary *disk = dictValue(self.usage, @"disk");
    y = [self drawSplit:disk title:@"Disk"
               segments:[self diskSegments:models cache:numberValue(disk, @"cache")] useCapacity:NO y:y width:width draw:draw];

    if (models.count > 0) {
        y += 8;
        y = [self drawModels:models y:y width:width draw:draw];
    }
    return y + 4;
}

// Loaded models, largest first, then their caches grouped after them, each
// striped in its model's color.
- (NSArray *)memorySegments:(NSArray *)models {
    NSMutableArray *loaded = [NSMutableArray array];
    for (NSDictionary *m in models) {
        if ([m isKindOfClass:[NSDictionary class]] && [m[@"loaded"] boolValue]) {
            [loaded addObject:m];
        }
    }
    [loaded sortUsingComparator:^NSComparisonResult(NSDictionary *a, NSDictionary *b) {
        long long sa = numberValue(a, @"memory_model") + numberValue(a, @"memory_cache");
        long long sb = numberValue(b, @"memory_model") + numberValue(b, @"memory_cache");
        return sa > sb ? NSOrderedAscending : sa < sb ? NSOrderedDescending : NSOrderedSame;
    }];
    NSMutableArray *segments = [NSMutableArray array];
    for (NSDictionary *m in loaded) {
        [segments addObject:@{ @"bytes" : @(numberValue(m, @"memory_model")), @"color" : modelColor(m, YES) }];
    }
    // Caches follow as one group, in the same model order, each in its
    // model's color, tinted.
    for (NSDictionary *m in loaded) {
        [segments addObject:@{
            @"bytes" : @(numberValue(m, @"memory_cache")),
            @"color" : modelColor(m, NO),
            @"stripes" : modelColor(m, YES),
        }];
    }
    return segments;
}

// Local models, largest first: full color when loaded, tinted when not.
// Models without a color share one gray Other segment at the end.
- (NSArray *)diskSegments:(NSArray *)models cache:(long long)cache {
    NSMutableArray *local = [NSMutableArray array];
    long long other = 0;
    BOOL otherLoaded = NO;
    for (NSDictionary *m in models) {
        if (![m isKindOfClass:[NSDictionary class]] || [m[@"cloud"] boolValue]) {
            continue;
        }
        if (numberValue(m, @"color") < 0) {
            other += numberValue(m, @"disk_size");
            otherLoaded = otherLoaded || [m[@"loaded"] boolValue];
        } else {
            [local addObject:m];
        }
    }
    [local sortUsingComparator:^NSComparisonResult(NSDictionary *a, NSDictionary *b) {
        long long sa = numberValue(a, @"disk_size"), sb = numberValue(b, @"disk_size");
        return sa > sb ? NSOrderedAscending : sa < sb ? NSOrderedDescending : NSOrderedSame;
    }];
    NSMutableArray *segments = [NSMutableArray array];
    for (NSDictionary *m in local) {
        [segments addObject:@{ @"bytes" : @(numberValue(m, @"disk_size")),
                               @"color" : modelColor(m, [m[@"loaded"] boolValue]) }];
    }
    [segments addObject:@{ @"bytes" : @(other), @"color" : modelColor(@{}, otherLoaded) }];
    // Disk cache isn't attributed to models yet; draw it neutral.
    [segments addObject:@{ @"bytes" : @(cache), @"color" : [NSColor tertiaryLabelColor] }];
    return segments;
}

// Draws a header with its totals on the same line, then the bar, scaled to
// the resource's capacity when useCapacity is set, else to what is shown.
- (CGFloat)drawSplit:(NSDictionary *)split
               title:(NSString *)title
            segments:(NSArray *)segments
         useCapacity:(BOOL)useCapacity
                   y:(CGFloat)y
               width:(CGFloat)width
                draw:(BOOL)draw {
    long long models = numberValue(split, @"models");
    long long cache = numberValue(split, @"cache");
    long long capacity = numberValue(split, @"capacity");

    if (draw) {
        [title drawAtPoint:NSMakePoint(kInset, y) withAttributes:[self titleAttrs]];

        // Key: "Models" and "Cache" ending at the right edge, each value
        // right-aligned in a column shared with the other bar, so the labels
        // line up between Memory and Disk and stay put as values change.
        NSArray *labels = @[ @"Models", @"Cache" ];
        long long values[2] = {models, cache};
        NSDictionary *labelAttrs = [self detailAttrs];
        NSDictionary *valueAttrs = [self keyValueAttrs];
        CGFloat labelGap = 4, slotGap = 10;
        CGFloat slotWidths[2];
        CGFloat total = slotGap;
        for (NSUInteger i = 0; i < 2; i++) {
            slotWidths[i] = ceil([labels[i] sizeWithAttributes:labelAttrs].width) + labelGap + self.keyValueWidth;
            total += slotWidths[i];
        }
        CGFloat x = kInset + width - total;
        for (NSUInteger i = 0; i < 2; i++) {
            [labels[i] drawAtPoint:NSMakePoint(x, y + 0.5) withAttributes:labelAttrs];
            NSString *value = formatBytes(values[i]);
            CGFloat valueRight = x + slotWidths[i];
            [value drawAtPoint:NSMakePoint(valueRight - [value sizeWithAttributes:valueAttrs].width, y + 0.5)
                withAttributes:valueAttrs];
            x += slotWidths[i] + slotGap;
        }
    }
    y += 19;

    if (draw) {
        [self drawBarAt:y width:width segments:segments scale:MAX(useCapacity ? capacity : 0, models + cache)];
    }
    return y + kBarHeight + 4;
}

// Lists models with their tokens over the last hour and day. Loaded
// models use the label color; the rest are grayed out.
- (CGFloat)drawModels:(NSArray *)models y:(CGFloat)y width:(CGFloat)width draw:(BOOL)draw {
    CGFloat countsX = kInset + width - 2 * kCountColumnWidth;
    if (draw) {
        [@"Tokens" drawAtPoint:NSMakePoint(kInset, y) withAttributes:[self titleAttrs]];
        [self drawCount:@"1h" column:0 x:countsX y:y + 0.5 attrs:[self detailAttrs]];
        [self drawCount:@"24h" column:1 x:countsX y:y + 0.5 attrs:[self detailAttrs]];
    }
    y += 19;

    [self.rowLayouts removeAllObjects];
    NSUInteger shown = MIN(models.count, kMaxModelRows);
    for (NSUInteger i = 0; i < shown; i++) {
        NSDictionary *m = [models[i] isKindOfClass:[NSDictionary class]] ? models[i] : @{};
        NSString *name = [m[@"name"] isKindOfClass:[NSString class]] ? m[@"name"] : @"";
        BOOL loaded = [m[@"loaded"] boolValue];
        BOOL cloud = [m[@"cloud"] boolValue];
        BOOL unloading = loaded && self.unloading[name] != nil;
        NSRect rowRect = NSMakeRect(kInset - 6, y - 1, width + 12, 18);
        NSRect actionRect = NSMakeRect(countsX - 22, y, 16, 16);
        [self.rowLayouts addObject:@{
            @"name" : name,
            @"loaded" : @(loaded),
            @"cloud" : @(cloud),
            @"row" : [NSValue valueWithRect:rowRect],
            @"action" : [NSValue valueWithRect:actionRect],
        }];
        if (draw) {
            // Every local row shows its action at full strength: eject when
            // loaded, delete from disk when not. Hover adds the highlight.
            BOOL hovered = !cloud && !unloading && [name isEqualToString:self.hoveredModel];
            CGFloat nameRight = countsX - 8;
            if (!cloud && !unloading) {
                if (hovered) {
                    [[[NSColor labelColor] colorWithAlphaComponent:0.08] setFill];
                    [[NSBezierPath bezierPathWithRoundedRect:rowRect xRadius:5 yRadius:5] fill];
                }
                [self drawSymbol:loaded ? @"eject.fill" : @"trash"
                     description:loaded ? @"Unload" : @"Delete"
                       pointSize:10
                           color:[NSColor labelColor]
                      centeredIn:actionRect];
                nameRight = NSMinX(actionRect) - 6;
            } else if (unloading) {
                NSString *status = @"Unloading…";
                NSSize statusSize = [status sizeWithAttributes:[self detailAttrs]];
                CGFloat statusX = countsX - 8 - statusSize.width;
                [status drawAtPoint:NSMakePoint(statusX, y + 0.5) withAttributes:[self detailAttrs]];
                nameRight = statusX - 6;
            }
            // Cloud rows are listed only while in recent use, so they read as active.
            BOOL active = (loaded && !unloading) || cloud;
            NSColor *color = active ? [NSColor labelColor] : [NSColor tertiaryLabelColor];
            [self drawSymbol:cloud ? @"cloud" : @"internaldrive"
                 description:cloud ? @"Cloud" : @"Local"
                   pointSize:10
                       color:cloud ? (active ? [NSColor secondaryLabelColor] : [NSColor tertiaryLabelColor])
                                   : modelColor(m, loaded && !unloading)
                  centeredIn:NSMakeRect(kInset, y, 14, 16)];
            NSDictionary *nameAttrs = withTruncation(@{
                NSFontAttributeName : [NSFont systemFontOfSize:12],
                NSForegroundColorAttributeName : color,
            }, NSLineBreakByTruncatingMiddle);
            NSDictionary *countAttrs = @{
                NSFontAttributeName : [NSFont monospacedDigitSystemFontOfSize:12 weight:NSFontWeightRegular],
                NSForegroundColorAttributeName : color,
            };
            CGFloat nameX = kInset + 20;
            [name drawInRect:NSMakeRect(nameX, y, nameRight - nameX, 16) withAttributes:nameAttrs];
            [self drawCount:[self countText:numberValue(m, @"tokens_1h")] column:0 x:countsX y:y attrs:countAttrs];
            [self drawCount:[self countText:numberValue(m, @"tokens_24h")] column:1 x:countsX y:y attrs:countAttrs];
        }
        y += 18;
    }
    if (models.count > shown) {
        if (draw) {
            NSString *more = [NSString stringWithFormat:@"%lu more", (unsigned long)(models.count - shown)];
            [more drawAtPoint:NSMakePoint(kInset, y) withAttributes:[self detailAttrs]];
        }
        y += 16;
    }
    return y;
}

// Short token counts: 950, 12K, 1.4M, 2.1B.
- (NSString *)countText:(long long)count {
    if (count <= 0) {
        return @"–";
    }
    if (count < 1000) {
        return [NSString stringWithFormat:@"%lld", count];
    }
    if (count < 999500) { // larger rounds to 1000K; show 1.0M instead
        double k = count / 1000.0;
        return k < 10 ? [NSString stringWithFormat:@"%.1fK", k] : [NSString stringWithFormat:@"%.0fK", k];
    }
    if (count < 999500000) {
        double m = count / 1000000.0;
        return m < 10 ? [NSString stringWithFormat:@"%.1fM", m] : [NSString stringWithFormat:@"%.0fM", m];
    }
    double b = count / 1000000000.0;
    return b < 10 ? [NSString stringWithFormat:@"%.1fB", b] : [NSString stringWithFormat:@"%.0fB", b];
}

// Right-aligns text within one of the count columns.
- (void)drawCount:(NSString *)text column:(NSUInteger)column x:(CGFloat)x y:(CGFloat)y attrs:(NSDictionary *)attrs {
    CGFloat right = x + (column + 1) * kCountColumnWidth;
    [text drawAtPoint:NSMakePoint(right - [text sizeWithAttributes:attrs].width, y) withAttributes:attrs];
}

// Draws an SF Symbol tinted with color, centered in rect.
- (void)drawSymbol:(NSString *)name
       description:(NSString *)description
         pointSize:(CGFloat)pointSize
             color:(NSColor *)color
        centeredIn:(NSRect)rect {
    NSImage *symbol = [NSImage imageWithSystemSymbolName:name accessibilityDescription:description];
    NSImageSymbolConfiguration *config =
        [NSImageSymbolConfiguration configurationWithPointSize:pointSize weight:NSFontWeightSemibold];
    symbol = [symbol imageWithSymbolConfiguration:config];
    if (symbol == nil) {
        return;
    }
    // Tint by filling the symbol's shape with the color. Resolve dynamic
    // colors now: the image may render later, outside this appearance.
    NSColor *resolved = [NSColor colorWithCGColor:color.CGColor];
    NSImage *tinted = [NSImage imageWithSize:symbol.size flipped:NO drawingHandler:^BOOL(NSRect dst) {
        [symbol drawInRect:dst];
        [resolved set];
        // Source-in replaces the symbol's pixels with the tint, keeping the
        // tint's own alpha; source-atop would leave translucent tints muddy.
        NSRectFillUsingOperation(dst, NSCompositingOperationSourceIn);
        return YES;
    }];
    NSRect target = NSMakeRect(round(NSMidX(rect) - symbol.size.width / 2), round(NSMidY(rect) - symbol.size.height / 2),
                               symbol.size.width, symbol.size.height);
    [tinted drawInRect:target fromRect:NSZeroRect operation:NSCompositingOperationSourceOver fraction:1 respectFlipped:YES hints:nil];
}

#pragma mark - Interaction

- (void)updateTrackingAreas {
    [super updateTrackingAreas];
    if (self.trackingArea != nil) {
        [self removeTrackingArea:self.trackingArea];
    }
    // Menus run their own event loop, so track regardless of key state.
    self.trackingArea = [[[NSTrackingArea alloc]
        initWithRect:NSZeroRect
             options:NSTrackingMouseMoved | NSTrackingMouseEnteredAndExited | NSTrackingActiveAlways |
                     NSTrackingInVisibleRect
               owner:self
            userInfo:nil] autorelease];
    [self addTrackingArea:self.trackingArea];
}

// The local row under point, which has a hover action.
- (NSDictionary *)actionRowAt:(NSPoint)point {
    for (NSDictionary *row in self.rowLayouts) {
        if (![row[@"cloud"] boolValue] && NSPointInRect(point, [row[@"row"] rectValue])) {
            return row;
        }
    }
    return nil;
}

// Uses the synthesized copy setter, which manages memory under MRC.
- (void)updateHover:(NSString *)name {
    if (name == self.hoveredModel || [name isEqualToString:self.hoveredModel]) {
        return;
    }
    self.hoveredModel = name;
    [self setNeedsDisplay:YES];
}

- (void)mouseMoved:(NSEvent *)event {
    NSPoint point = [self convertPoint:event.locationInWindow fromView:nil];
    [self updateHover:[self actionRowAt:point][@"name"]];
}

- (void)mouseEntered:(NSEvent *)event {
    [self mouseMoved:event];
}

- (void)mouseExited:(NSEvent *)event {
    [self updateHover:nil];
}

- (void)resetHover {
    [self updateHover:nil];
}

- (void)unloadFailed:(NSString *)name {
    [self.unloading removeObjectForKey:name];
    [self setNeedsDisplay:YES];
}

// Swallow the press so the menu stays open; act on release.
- (void)mouseDown:(NSEvent *)event {
}

- (void)mouseUp:(NSEvent *)event {
    NSPoint point = [self convertPoint:event.locationInWindow fromView:nil];
    NSDictionary *row = [self actionRowAt:point];
    if (row == nil || !NSPointInRect(point, NSInsetRect([row[@"action"] rectValue], -4, -2))) {
        return;
    }
    if ([row[@"loaded"] boolValue]) {
        [self requestUnload:row[@"name"]];
    } else {
        [self requestDelete:row];
    }
}

- (void)requestDelete:(NSDictionary *)row {
    NSString *name = row[@"name"];
    if (name.length == 0 || [row[@"loaded"] boolValue] || self.unloading[name] != nil) {
        return;
    }
    [self updateHover:nil];
    if (self.deleteHandler) {
        self.deleteHandler(name);
    }
}

- (void)requestUnload:(NSString *)name {
    if (name.length == 0 || self.unloading[name] != nil) {
        return;
    }
    self.unloading[name] = [NSDate date];
    [self updateHover:nil];
    [self setNeedsDisplay:YES];
    if (self.unloadHandler) {
        self.unloadHandler(name);
    }
}

- (NSArray *)accessibilityChildren {
    NSMutableArray *children = [NSMutableArray array];
    for (NSDictionary *row in self.rowLayouts) {
        NSString *name = row[@"name"];
        if ([row[@"cloud"] boolValue] || self.unloading[name] != nil) {
            continue;
        }
        BOOL loaded = [row[@"loaded"] boolValue];
        RowActionAccessibilityButton *button = [[[RowActionAccessibilityButton alloc] init] autorelease];
        [button setAccessibilityRole:NSAccessibilityButtonRole];
        [button setAccessibilityLabel:[NSString stringWithFormat:loaded ? @"Unload %@" : @"Delete %@", name]];
        [button setAccessibilityParent:self];
        [button setAccessibilityFrameInParentSpace:[row[@"action"] rectValue]];
        // The view outlives the buttons it hands to VoiceOver, so the block
        // may hold it and the row directly.
        button.press = ^{
            if (loaded) {
                [self requestUnload:name];
            } else {
                [self requestDelete:row];
            }
        };
        [children addObject:button];
    }
    return children;
}

// Diagonal stripes mark cache, so it doesn't rely on its lighter tint alone
// (which elsewhere means "not loaded").
- (void)drawStripesIn:(NSRect)rect color:(NSColor *)color {
    [NSGraphicsContext saveGraphicsState];
    NSRectClip(rect);
    NSBezierPath *stripes = [NSBezierPath bezierPath];
    stripes.lineWidth = 1.5;
    for (CGFloat sx = NSMinX(rect) - NSHeight(rect); sx < NSMaxX(rect); sx += 4) {
        [stripes moveToPoint:NSMakePoint(sx, NSMaxY(rect))];
        [stripes lineToPoint:NSMakePoint(sx + NSHeight(rect), NSMinY(rect))];
    }
    [color setStroke];
    [stripes stroke];
    [NSGraphicsContext restoreGraphicsState];
}

- (void)drawBarAt:(CGFloat)y width:(CGFloat)width segments:(NSArray<NSDictionary *> *)segments scale:(long long)scale {
    NSRect track = NSMakeRect(kInset, y, width, kBarHeight);
    NSBezierPath *trackPath = [NSBezierPath bezierPathWithRoundedRect:track xRadius:3.5 yRadius:3.5];
    [barTrackColor() setFill];
    [trackPath fill];
    if (scale <= 0) {
        return;
    }

    [NSGraphicsContext saveGraphicsState];
    [trackPath addClip];
    CGFloat x = kInset;
    for (NSDictionary *segment in segments) {
        long long bytes = [segment[@"bytes"] longLongValue];
        if (bytes <= 0) {
            continue;
        }
        // Keep tiny segments visible.
        CGFloat w = MIN(MAX(2, width * (CGFloat)bytes / (CGFloat)scale), kInset + width - x);
        if (w <= 0) {
            break;
        }
        NSRect rect = NSMakeRect(x, y, w, kBarHeight);
        [(NSColor *)segment[@"color"] setFill];
        [NSBezierPath fillRect:rect];
        if ([segment[@"stripes"] isKindOfClass:[NSColor class]]) {
            [self drawStripesIn:rect color:segment[@"stripes"]];
        }
        x += w + kSegmentGap;
    }
    [NSGraphicsContext restoreGraphicsState];
}

- (void)drawRect:(NSRect)dirtyRect {
    [self layoutAndDraw:YES];
}

- (void)dealloc {
    [[[NSWorkspace sharedWorkspace] notificationCenter] removeObserver:self];
#if !__has_feature(objc_arc)
    [super dealloc];
#endif
}

// Increase Contrast changes tint strength and the bar track.
- (void)displayOptionsChanged:(NSNotification *)note {
    [self setNeedsDisplay:YES];
}

// What VoiceOver reads for the section, since the bars use color alone.
- (NSString *)spokenSummary {
    NSString *error = [self.usage[@"error"] isKindOfClass:[NSString class]] ? self.usage[@"error"] : nil;
    if (error.length > 0) {
        return error;
    }
    if (self.usage[@"memory"] == nil) {
        return @"Loading";
    }
    NSDictionary *memory = dictValue(self.usage, @"memory");
    NSDictionary *disk = dictValue(self.usage, @"disk");
    NSMutableArray *parts = [NSMutableArray array];
    [parts addObject:[NSString stringWithFormat:@"Memory: models %@, cache %@, of %@.",
                         formatBytes(numberValue(memory, @"models")), formatBytes(numberValue(memory, @"cache")),
                         formatBytes(numberValue(memory, @"capacity"))]];
    [parts addObject:[NSString stringWithFormat:@"Disk: models %@.", formatBytes(numberValue(disk, @"models"))]];
    NSMutableArray *loaded = [NSMutableArray array];
    id models = self.usage[@"models"];
    if ([models isKindOfClass:[NSArray class]]) {
        for (id m in models) {
            if ([m isKindOfClass:[NSDictionary class]] && [m[@"loaded"] boolValue] && [m[@"name"] isKindOfClass:[NSString class]]) {
                [loaded addObject:[NSString stringWithFormat:@"%@, %@", m[@"name"],
                                      formatBytes(numberValue(m, @"memory_model") + numberValue(m, @"memory_cache"))]];
            }
        }
    }
    [parts addObject:loaded.count > 0 ? [NSString stringWithFormat:@"Loaded: %@.", [loaded componentsJoinedByString:@"; "]]
                                      : @"No models loaded."];
    return [parts componentsJoinedByString:@" "];
}

- (void)viewDidChangeEffectiveAppearance {
    [super viewDidChangeEffectiveAppearance];
    [self setNeedsDisplay:YES]; // tints and resolved colors depend on it
}

- (BOOL)updateWithUsage:(NSDictionary *)usage {
    self.usage = usage;
    // Unloads finish once the model drops out of the loaded set.
    NSMutableSet *stillLoaded = [NSMutableSet set];
    id models = usage[@"models"];
    if ([models isKindOfClass:[NSArray class]]) {
        for (id m in models) {
            if ([m isKindOfClass:[NSDictionary class]] && [m[@"loaded"] boolValue] &&
                [m[@"name"] isKindOfClass:[NSString class]]) {
                [stillLoaded addObject:m[@"name"]];
            }
        }
    }
    // Drop finished unloads, and any still pending after a minute so a stalled
    // one can't hide the eject button for good.
    for (NSString *name in [self.unloading allKeys]) {
        if (![stillLoaded containsObject:name] || -[self.unloading[name] timeIntervalSinceNow] > kUnloadTimeout) {
            [self.unloading removeObjectForKey:name];
        }
    }
    [self setAccessibilityValue:[self spokenSummary]];
    CGFloat height = ceil([self layoutAndDraw:NO]);
    BOOL changed = fabs(height - NSHeight(self.frame)) > 0.5;
    if (changed) {
        [self setFrameSize:NSMakeSize(kViewWidth, height)];
    }
    [self setNeedsDisplay:YES];
    return changed;
}

@end
