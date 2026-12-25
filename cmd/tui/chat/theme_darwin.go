//go:build darwin && cgo

package chat

/*
#cgo LDFLAGS: -framework CoreFoundation
#include <CoreFoundation/CoreFoundation.h>

static int dark(void) {
	CFPropertyListRef style = CFPreferencesCopyValue(CFSTR("AppleInterfaceStyle"),
		kCFPreferencesAnyApplication, kCFPreferencesCurrentUser, kCFPreferencesAnyHost);
	if (style) CFRelease(style);
	return style != NULL;
}
*/
import "C"

// systemDark reports whether the Mac is in dark mode.
func systemDark() bool { return C.dark() != 0 }
