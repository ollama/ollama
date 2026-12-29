#import <Cocoa/Cocoa.h>
#include "dlg.h"
#include <string.h>
#include <sys/syslimits.h>

// Import UniformTypeIdentifiers for macOS 11+
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 110000
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#endif

void* NSStr(void* buf, int len) {
	return (void*)[[NSString alloc] initWithBytes:buf length:len encoding:NSUTF8StringEncoding];
}

void checkActivationPolicy() {
	NSApplicationActivationPolicy policy = [NSApp activationPolicy];
	// prohibited NSApp will not show the panel at all.
	// It probably means that this is not run in a GUI app, that would set the policy on its own,
	// but in a terminal app - setting it to accessory will allow dialogs to show
	if (policy == NSApplicationActivationPolicyProhibited) {
		[NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
	}
}

void NSRelease(void* obj) {
	[(NSObject*)obj release];
}

@interface AlertDlg : NSObject {
	AlertDlgParams* params;
	DlgResult result;
}
+ (AlertDlg*)init:(AlertDlgParams*)params;
- (DlgResult)run;
@end

DlgResult alertDlg(AlertDlgParams* params) {
	return [[AlertDlg init:params] run];
}

@implementation AlertDlg
+ (AlertDlg*)init:(AlertDlgParams*)params {
	AlertDlg* d = [AlertDlg alloc];
	d->params = params;
	return d;
}

- (DlgResult)run {
	if(![NSThread isMainThread]) {
		[self performSelectorOnMainThread:@selector(run) withObject:nil waitUntilDone:YES];
		return self->result;
	}
	NSAlert* alert = [[NSAlert alloc] init];
	if(self->params->title != nil) {
		[[alert window] setTitle:[[NSString alloc] initWithUTF8String:self->params->title]];
	}
	[alert setMessageText:[[NSString alloc] initWithUTF8String:self->params->msg]];
	switch (self->params->style) {
	case MSG_YESNO:
		[alert addButtonWithTitle:@"Yes"];
		[alert addButtonWithTitle:@"No"];
		break;
	case MSG_ERROR:
		[alert setIcon:[NSImage imageNamed:NSImageNameCaution]];
		[alert addButtonWithTitle:@"OK"];
		break;
	case MSG_INFO:
		[alert setIcon:[NSImage imageNamed:NSImageNameInfo]];
		[alert addButtonWithTitle:@"OK"];
		break;
	}

	checkActivationPolicy();

	self->result = [alert runModal] == NSAlertFirstButtonReturn ? DLG_OK : DLG_CANCEL;
	return self->result;
}
@end

@interface FileDlg : NSObject {
@public
	FileDlgParams* params;
}
- (NSSavePanel*)panel;
- (DlgResult)selection:(NSSavePanel*)panel response:(NSModalResponse)response;
@end

static NSWindow* dialogParent(void) {
	NSWindow* parent = [NSApp mainWindow];
	if (parent.isVisible) return parent;
	for (NSWindow* window in [NSApp orderedWindows]) {
		if (window.isVisible && window.canBecomeMainWindow && ![window isKindOfClass:[NSPanel class]]) {
			return window;
		}
	}
	return nil;
}

DlgResult fileDlg(FileDlgParams* params) {
	FileDlg* dialog = [[FileDlg alloc] init];
	dialog->params = params;
	__block DlgResult result = DLG_CANCEL;
	if ([NSThread isMainThread]) {
		NSSavePanel* panel = [dialog panel];
		result = [dialog selection:panel response:[panel runModal]];
	} else {
		// The desktop bridge runs on a worker. Only that worker waits for the sheet.
		dispatch_semaphore_t done = dispatch_semaphore_create(0);
		dispatch_async(dispatch_get_main_queue(), ^{
			NSWindow* parent = dialogParent();
			if (!parent || parent.attachedSheet) {
				dispatch_semaphore_signal(done);
				return;
			}
			NSSavePanel* panel = [dialog panel];
			[panel beginSheetModalForWindow:parent completionHandler:^(NSModalResponse response) {
				result = [dialog selection:panel response:response];
				dispatch_semaphore_signal(done);
			}];
		});
		dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
		dispatch_release(done);
	}
	[dialog release];
	return result;
}

@implementation FileDlg
- (NSSavePanel*)panel {
	checkActivationPolicy();
	NSSavePanel* panel;
	if (params->mode == SAVEDLG) {
		panel = [NSSavePanel savePanel];
	} else {
		NSOpenPanel* open = [NSOpenPanel openPanel];
		[open setCanChooseDirectories:params->mode == DIRDLG];
		[open setCanChooseFiles:params->mode != DIRDLG];
		[open setAllowsMultipleSelection:params->allowMultiple != 0];
		panel = open;
	}
	[panel setShowsHiddenFiles:self->params->showHidden ? YES : NO];
	[panel setCanCreateDirectories:YES];
	if(self->params->title != nil) {
		[panel setTitle:[NSString stringWithUTF8String:params->title]];
	}
	// Use modern allowedContentTypes API for better file type support (especially video files)
	if(self->params->numext > 0) {
		NSMutableArray *utTypes = [NSMutableArray arrayWithCapacity:self->params->numext];
		NSString** exts = (NSString**)self->params->exts;
		for(int i = 0; i < self->params->numext; i++) {
			UTType *type = [UTType typeWithFilenameExtension:exts[i]];
			if(type) {
				[utTypes addObject:type];
			}
		}
		if([utTypes count] > 0) {
			[panel setAllowedContentTypes:utTypes];
		}
	}
	if(self->params->relaxext) {
		[panel setAllowsOtherFileTypes:YES];
	}
	if(self->params->startDir) {
		[panel setDirectoryURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:params->startDir] isDirectory:YES]];
	}
	if(self->params->filename != nil) {
		[panel setNameFieldStringValue:[NSString stringWithUTF8String:params->filename]];
	}

	return panel;
}

- (DlgResult)selection:(NSSavePanel*)panel response:(NSModalResponse)response {
	if (response != NSModalResponseOK) return DLG_CANCEL;
	if (params->mode == SAVEDLG) {
		return [[panel URL] getFileSystemRepresentation:params->buf maxLength:params->nbuf] ? DLG_OK : DLG_URLFAIL;
	}

	NSArray* urls = [(NSOpenPanel*)panel URLs];
	if([urls count] == 0) {
		return DLG_CANCEL;
	}
	
	if(self->params->allowMultiple) {
		// For multiple files, we need to return all paths separated by null bytes
		char* bufPtr = self->params->buf;
		int remainingBuf = self->params->nbuf;
		
		// Calculate total required buffer size first
		int totalSize = 0;
		for(NSURL* url in urls) {
			char tempBuf[PATH_MAX];
			if(![url getFileSystemRepresentation:tempBuf maxLength:PATH_MAX]) {
				return DLG_URLFAIL;
			}
			totalSize += strlen(tempBuf) + 1; // +1 for null terminator
		}
		totalSize += 1; // Final null terminator

		if(totalSize > self->params->nbuf) {
			// Not enough buffer space
			return DLG_URLFAIL;
		}

		// Now actually copy the paths (we know we have space)
		bufPtr = self->params->buf;
		for(NSURL* url in urls) {
			char tempBuf[PATH_MAX];
			[url getFileSystemRepresentation:tempBuf maxLength:PATH_MAX];
			int pathLen = strlen(tempBuf);
			strcpy(bufPtr, tempBuf);
			bufPtr += pathLen + 1;
		}
		*bufPtr = '\0'; // Final null terminator
	} else {
		// Single file/directory selection - write path to buffer
		NSURL* url = [urls firstObject];
		if(![url getFileSystemRepresentation:self->params->buf maxLength:self->params->nbuf]) {
			return DLG_URLFAIL;
		}
	}
	
	return DLG_OK;
}

@end
