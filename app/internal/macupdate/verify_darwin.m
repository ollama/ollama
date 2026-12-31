#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <Security/Security.h>
#include <string.h>
#import "verify_darwin.h"

// NSBundle caches Info.plist. Read the file again in case Finder replaced the app.
char *readBundleVersion(const char *path) {
    @autoreleasepool {
        NSURL *url = [NSURL fileURLWithFileSystemRepresentation:path isDirectory:NO relativeToURL:nil];
        NSDictionary *info = [NSDictionary dictionaryWithContentsOfURL:url error:NULL];
        id version = info[@"CFBundleVersion"];
        return [version isKindOfClass:NSString.class] ? strdup([version UTF8String]) : NULL;
    }
}

// Require a Developer ID Application issued to Ollama. Both the signing
// identifier and the signed Info.plist must name the desktop app.
OSStatus verifyExtractedBundle(const char *path) {
    CFStringRef requirement = CFSTR(
        "anchor apple generic and "
        "certificate 1[field.1.2.840.113635.100.6.2.6] exists and "
        "certificate leaf[field.1.2.840.113635.100.6.1.13] exists and "
        "certificate leaf[subject.OU] = \"3MU9H2V9Y9\" and "
        "info[CFBundleExecutable] = \"Ollama\" and "
        "info[CFBundlePackageType] = \"APPL\" and "
        "((identifier \"com.electron.ollama\" and info[CFBundleIdentifier] = \"com.electron.ollama\") or "
        "(identifier \"com.ollama.ollama\" and info[CFBundleIdentifier] = \"com.ollama.ollama\"))");

    SecRequirementRef expected = NULL;
    OSStatus status = SecRequirementCreateWithString(requirement, kSecCSDefaultFlags, &expected);
    if (status != errSecSuccess)
        return status;

    CFURLRef url = CFURLCreateFromFileSystemRepresentation(NULL, (const UInt8 *)path, strlen(path), true);
    SecStaticCodeRef code = NULL;
    status = SecStaticCodeCreateWithPath(url, kSecCSDefaultFlags, &code);
    CFRelease(url);
    if (status == errSecSuccess) {
        status = SecStaticCodeCheckValidity(code, kSecCSCheckAllArchitectures |
            kSecCSStrictValidate | kSecCSCheckNestedCode, expected);
        CFRelease(code);
    }
    CFRelease(expected);
    return status;
}
