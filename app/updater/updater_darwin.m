#import "updater_darwin.h"
#import <AppKit/AppKit.h>
#import <Cocoa/Cocoa.h>
#import <CoreServices/CoreServices.h>
#import <Security/Security.h>
#import <ServiceManagement/ServiceManagement.h>

void appLogInfo(NSString *msg) {
    NSLog(@"%@", msg);
    goLogInfo([msg UTF8String]);
}

void appLogDebug(NSString *msg) {
    NSLog(@"%@", msg);
    goLogDebug([msg UTF8String]);
}

NSString *SystemWidePath = @"/Applications/Ollama.app";

// TODO - how to detect if the user has admin access?
// Possible APIs to explore:
// - SFAuthorization
// - CSIdentityQueryCreateForCurrentUser + CSIdentityQueryCreateForName(NULL,
// CFSTR("admin"), kCSIdentityQueryStringEquals, kCSIdentityClassGroup,
// CSGetDefaultIdentityAuthority());

// Caller must call AuthorizationFree(authRef, kAuthorizationFlagDestroyRights)
// once finished
// TODO consider a struct response type to capture user cancel scenario from
// other error/failure scenarios
AuthorizationRef getAuthorization(NSString *authorizationPrompt,
                                  NSString *right) {
    appLogInfo([NSString stringWithFormat:@"XXX in getAuthorization"]);
    AuthorizationRef authRef = NULL;
    OSStatus err = AuthorizationCreate(NULL, kAuthorizationEmptyEnvironment,
                                          kAuthorizationFlagDefaults, &authRef);
    if (err != errAuthorizationSuccess) {
        appLogInfo([NSString
            stringWithFormat:
                @"Failed to create authorization reference. Status = %d",
                err]);
        return NULL;
    }
    NSString *bundleIdentifier = [[NSBundle mainBundle] bundleIdentifier];
    NSString *rightNameString =
        [NSString stringWithFormat:@"%@.%@", bundleIdentifier, right];
    const char *rightName = [rightNameString UTF8String];
    appLogInfo([NSString stringWithFormat:@"XXX requesting right %@", rightNameString]);

    OSStatus getRightResult = AuthorizationRightGet(rightName, NULL);
    if (getRightResult == errAuthorizationDenied) {
        // Create or update the right if it doesn't exist
        if (AuthorizationRightSet(
                authRef, rightName,
                (__bridge CFTypeRef _Nonnull)(
                    @(kAuthorizationRuleAuthenticateAsAdmin)),
                (__bridge CFStringRef _Nullable)(authorizationPrompt), NULL,
                NULL) != errAuthorizationSuccess) {
            appLogInfo([NSString
                stringWithFormat:
                    @"Failed to set right for moving to /Applications"]);
            AuthorizationFree(authRef, kAuthorizationFlagDestroyRights);
            return NULL;
        }
    }
    AuthorizationItem rightItem = {
        .name = rightName, .valueLength = 0, .value = NULL, .flags = 0};
    AuthorizationRights rights = {.count = 1, .items = &rightItem};
    AuthorizationFlags flags =
        (AuthorizationFlags)(kAuthorizationFlagExtendRights |
                             kAuthorizationFlagInteractionAllowed);

    err = AuthorizationCopyRights(authRef, &rights, NULL, flags, NULL);
    if (err != errAuthorizationSuccess) {
        if (err == errAuthorizationCanceled) {
            appLogInfo([NSString
                stringWithFormat:@"User cancelled authorization. Status = %d",
                                 err]);
            // TODO bubble up user cancel/reject so we can keep track

        } else {
            appLogInfo([NSString
                stringWithFormat:@"failed to grant authorization. Status = %d",
                                 err]);
        }
        AuthorizationFree(authRef, kAuthorizationFlagDestroyRights);
        return NULL;
    }
    return authRef;
}

AuthorizationRef getAppInstallAuthorization() {
    return getAuthorization(
        @"Ollama needs additional permission to move or update itself as a "
         "system-wide Application",
        @"systemApplication");
}

// Submit a one-time installer only when the user chose Restart to update.
// No daemon plist or persistent authorization is installed.
OSStatus submitUpdateHelper(const char *socketPath) {
    @autoreleasepool {
        AuthorizationItem right = {kSMRightModifySystemDaemons, 0, NULL, 0};
        AuthorizationRights rights = {1, &right};
        const char *prompt = "Ollama needs administrator approval to install this update.";
        AuthorizationItem item = {kAuthorizationEnvironmentPrompt, strlen(prompt), (void *)prompt, 0};
        AuthorizationEnvironment environment = {1, &item};
        AuthorizationRef auth = NULL;
        OSStatus status = AuthorizationCreate(&rights, &environment,
            kAuthorizationFlagInteractionAllowed | kAuthorizationFlagExtendRights, &auth);
        if (status != errAuthorizationSuccess)
            return status;

        // Check the installed bundle, including its nested helper, after the prompt.
        status = verifyExtractedBundle(SystemWidePath.fileSystemRepresentation);
        if (status == errSecSuccess) {
            NSString *label = @"com.ollama.ollama.update";
            NSString *helper = [SystemWidePath stringByAppendingPathComponent:@"Contents/Helpers/OllamaUpdate"];
            NSDictionary *job = @{
                @"Label": label,
                @"ProgramArguments": @[helper, @(socketPath), @(getpid()).stringValue],
                @"RunAtLoad": @YES,
                @"LaunchOnlyOnce": @YES,
                @"EnvironmentVariables": @{@"HOME": @"/var/root"}
            };
            CFErrorRef error = NULL;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            // LaunchOnlyOnce keeps the job registered in launchd until reboot.
            // Remove any prior registration so repeat updates can submit again.
            CFErrorRef removeErr = NULL;
            if (!SMJobRemove(kSMDomainSystemLaunchd, (__bridge CFStringRef)label, auth, true, &removeErr) && removeErr) {
                CFRelease(removeErr);
            }
            if (!SMJobSubmit(kSMDomainSystemLaunchd, (__bridge CFDictionaryRef)job, auth, &error)) {
                status = error ? (OSStatus)CFErrorGetCode(error) : errAuthorizationInternal;
                if (error)
                    CFRelease(error);
            }
#pragma clang diagnostic pop
        }
        AuthorizationFree(auth, kAuthorizationFlagDestroyRights);
        return status;
    }
}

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
