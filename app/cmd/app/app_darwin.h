#import <Cocoa/Cocoa.h>
#import <Security/Security.h>
#import <ServiceManagement/ServiceManagement.h>
#include <stddef.h>
#include <stdint.h>

@interface AppDelegate : NSObject <NSApplicationDelegate>
- (void)applicationDidFinishLaunching:(NSNotification *)aNotification;
@end

void run(bool startHidden);
typedef struct {
    int pid;
    int64_t started_at;
} AppProcessIdentity;
bool otherOllamaProcesses(AppProcessIdentity **processes, size_t *count);
bool askToMoveToApplications(void);
char *stageAppForMove(void);
bool moveToApplicationsWithAuthorization(const char *staged);
bool launchInstalledApp(const char *source, int moveLock);
int createSymlinkWithAuthorization();
int installSymlink(const char *cliPath);
extern void Restart();
// extern void Quit();
void StartUI(const char *path);
void ShowUI();
void StopUI();
void CloseChats();
void StartUpdate();
void darwinStartHiddenTasks();
void darwinShowPendingUpdate();
pid_t launchApp(const char *appPath, const char *pageKey, const char *reopen);
void setUpdateAvailable(bool available);
void showUpdateError(const char *text);
void quit();
SMAppServiceStatus loginItemStatus(void);
char *setLoginItemEnabled(bool enabled);
void removeLegacyLoginItems(void);
void handleConnectURL();
