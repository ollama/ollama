#import <Cocoa/Cocoa.h>

// TODO make these macros so we can extract line numbers from the native code
void appLogInfo(NSString *msg);
void appLogDebug(NSString *msg);
void goLogInfo(const char *msg); 
void goLogDebug(const char *msg); 
OSStatus verifySystemBundleForHelper(const char *path);


AuthorizationRef getAuthorization(NSString *authorizationPrompt,
                                  NSString *right);

AuthorizationRef getAppInstallAuthorization();

OSStatus submitUpdateHelper(const char *socketPath, const char *script, const char *requirement);
