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
OSStatus submitUpdateHelper(const char *socketPath, const char *script, const char *requirement) {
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

        // Stop here if the installed bundle is damaged. The script checks the
        // helper again before running it.
        status = verifySystemBundleForHelper(SystemWidePath.fileSystemRepresentation);
        if (status == errSecSuccess) {
            NSString *label = @"com.ollama.ollama.update";
            NSString *helper = [SystemWidePath stringByAppendingPathComponent:@"Contents/Helpers/OllamaUpdate"];
            NSDictionary *job = @{
                @"Label": label,
                @"ProgramArguments": @[@"/bin/sh", @"-c", @(script), @"OllamaUpdate", helper,
                    @(requirement), @(socketPath), @(getpid()).stringValue],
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
