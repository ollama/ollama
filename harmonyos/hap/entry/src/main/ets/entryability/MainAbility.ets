import { UIAbility, Want, AbilityConstant } from '@kit.AbilityKit';
import { window } from '@kit.ArkUI';
import { hilog } from '@kit.PerformanceAnalysisKit';
import { InferenceAdmission } from '../services/InferenceAdmission';
import { AppRuntime } from '../services/AppRuntime';
import bridge from 'libollamabridge.so';
import { exportAttachmentFixture } from '../services/PickerFixture';
import { TrayService } from '../services/TrayService';
import { fileIo as fs } from '@kit.CoreFileKit';
import { LoginStartupService } from '../services/LoginStartupService';
import { ModelStorageService } from '../services/ModelStorageService';
import { BackgroundNotice } from '../services/BackgroundNotice';
import BuildProfile from 'BuildProfile';
import { ProcessPowerPolicy } from '../services/ProcessPowerPolicy';

export default class MainAbility extends UIAbility {
  private initialWant: Want | undefined = undefined;
  private initialized: boolean = false;
  private handledLaunches: string[] = [];
  private operations: Promise<void> = Promise.resolve();
  private stage: window.WindowStage | undefined = undefined;
  private quitting: boolean = false;
  private hiding: Promise<void> | undefined = undefined;
  private hidden: boolean = false;
  private preparingInference: Promise<void> | undefined = undefined;
  private forceInferenceRestore: boolean = false;

  onCreate(want: Want, launchParam: AbilityConstant.LaunchParam): void {
    ProcessPowerPolicy.request();
    this.initialWant = want;
    AppStorage.setOrCreate('autoStartOllama', want.parameters?.['action'] !== 'stop');
  }
  onForeground(): void {
    if (!this.hiding) this.hidden = false;
    LoginStartupService.refresh(this.context);
    if (AppRuntime.task) ProcessPowerPolicy.request();
  }
  onWindowStageCreate(stage: window.WindowStage): void {
    this.stage = stage;
    InferenceAdmission.install(this.context, () => this.prepareInference());
    stage.getMainWindowSync().on('windowStatusChange', (status: window.WindowStatusType) => {
      if (status !== window.WindowStatusType.MINIMIZE && status !== window.WindowStatusType.UNDEFINED && !this.hiding) {
        this.hidden = false;
      }
      if (status === window.WindowStatusType.MINIMIZE && InferenceAdmission.busy()) {
        this.prepareInference(true).catch((error: Error) => hilog.warn(0, 'InferenceAdmission', '%{public}s', String(error)));
      }
    });
    AppRuntime.initialize(this.context).then(async () => {
      this.initialized = true;
      await stage.loadContent('pages/OfficialIndex');
      TrayService.watch(stage);
      if (BuildProfile.DEBUG) {
        stage.getMainWindowSync().on('windowEvent', (event: window.WindowEventType) => {
          try {
            const file = fs.openSync(this.context.filesDir + '/window-events.jsonl', fs.OpenMode.READ_WRITE | fs.OpenMode.CREATE | fs.OpenMode.APPEND);
            try { fs.writeSync(file.fd, JSON.stringify({ event, time: Date.now() }) + '\n'); }
            finally { fs.closeSync(file); }
          } catch (_) {}
        });
      }
      await TrayService.install(this.context);
      stage.on('windowStageClose', (): boolean => {
        if (this.quitting) return false;
        this.hideToTray('windowStageClose').catch(() => {});
        return true;
      });
      const initial = this.initialWant;
      this.initialWant = undefined;
      if (initial) await this.dispatch(initial);
    }).catch((error: Error) => { hilog.error(0, 'OllamaApp', 'init %{public}s', String(error)); });
  }
  async onPrepareToTerminateAsync(): Promise<boolean> {
    if (this.quitting) return false;
    try { await this.hideToTray('prepareToTerminate'); } catch (_) {}
    return true;
  }
  private async prepareInference(force: boolean = false): Promise<void> {
    if (force) this.forceInferenceRestore = true;
    if (this.preparingInference) return this.preparingInference;
    const operation = (async (): Promise<void> => {
      if (this.quitting || !this.stage || !AppRuntime.task) throw new Error('Inference host unavailable');
      await ProcessPowerPolicy.require();
      if (this.hiding) await this.hiding;
      if (this.hidden || this.forceInferenceRestore) {
        this.forceInferenceRestore = false;
        await TrayService.showPassive(this.stage, this.context);
        this.hidden = false;
        await BackgroundNotice.clear();
        this.recordLifecycle('visible', 'inference');
      }
    })();
    this.preparingInference = operation;
    try { await operation; } finally { this.preparingInference = undefined; }
  }
  private async hideToTray(reason: string): Promise<void> {
    if (this.quitting || this.hidden) return;
    if (InferenceAdmission.busy()) { await this.prepareInference(true); return; }
    if (this.hiding) return this.hiding;
    const operation = (async (): Promise<void> => {
      try {
        if (!TrayService.installed || !AppRuntime.task) throw new Error('托盘或后台任务尚未就绪，窗口暂不关闭');
        await ProcessPowerPolicy.request();
        let hideReason = reason;
        try {
          await this.context.hideAbility();
        } catch (hideErr) {
          hilog.warn(0, 'OllamaTray', 'hideAbility failed: %{public}s', String(hideErr));
          let hid = false;
          if (typeof TrayService.reinstall === 'function') {
            try {
              await TrayService.reinstall(this.context);
              await this.context.hideAbility();
              hid = true;
            } catch (retryErr) {
              hilog.warn(0, 'OllamaTray', 'hideAbility retry failed: %{public}s', String(retryErr));
            }
          }
          if (!hid) {
            if (this.stage) {
              await this.stage.getMainWindowSync().minimize();
              hideReason = reason + ':minimize-fallback';
            } else {
              throw new Error(String(hideErr));
            }
          }
        }
        this.hidden = true;
        this.recordLifecycle('hidden', hideReason);
        // Notification delivery must not block later tray actions.
        BackgroundNotice.publish(this.context);
      } catch (error) {
        this.recordLifecycle('hide-failed', String(error));
        hilog.error(0, 'OllamaTray', 'hide %{public}s', String(error));
        throw new Error(String(error));
      }
    })();
    this.hiding = operation;
    try { await operation; } finally { this.hiding = undefined; }
  }
  private async showWindow(): Promise<void> {
    if (!this.stage) return;
    await TrayService.show(this.stage, this.context);
    this.hidden = false;
    await BackgroundNotice.clear();
    this.recordLifecycle('visible', 'restore');
  }
  private recordLifecycle(state: string, reason: string): void {
    try {
      const file = fs.openSync(this.context.filesDir + '/window-lifecycle.json', fs.OpenMode.READ_WRITE | fs.OpenMode.CREATE | fs.OpenMode.TRUNC);
      try { fs.writeSync(file.fd, JSON.stringify({ state, reason, task: AppRuntime.task, time: Date.now() })); }
      finally { fs.closeSync(file); }
    } catch (_) {}
  }
  onNewWant(want: Want): void {
    if (this.initialized) {
      this.operations = this.operations.then(() => this.dispatch(want)).catch((error: Error) => {
        hilog.error(0, 'OllamaApp', 'action %{public}s', String(error));
      });
    } else { this.initialWant = want; }
  }
  private async dispatch(want: Want): Promise<void> {
    // The system can replay the previous Want when showAbility restores the
    // same instance. A new explicit launcher action always gets a new ID.
    const launch = want.parameters?.['hostLaunchId'];
    if (typeof launch === 'string' && launch.length <= 128) {
      if (this.handledLaunches.includes(launch)) return;
      this.handledLaunches.push(launch);
      if (this.handledLaunches.length > 32) this.handledLaunches.shift();
    }
    const action = want.parameters?.['action'];
    // showAbility may redeliver a parameterless lifecycle Want. Do not let
    // that replay turn a passive restore into an explicit, focusable Open.
    if (action === undefined && AppStorage.get<boolean>('passiveInferenceWindow') === true) return;
    // External debug Wants must not turn a release application into a test
    // command runner or expose fixture/export/permission-audit UI routes.
    // Normal UI calls, public inference APIs and tray actions are unchanged.
    if (!BuildProfile.DEBUG && typeof action === 'string' &&
      (action === 'command' || action === 'export-attachment-fixture' || action.startsWith('storage-') || action.startsWith('diagnostic-'))) {
      hilog.warn(0, 'OllamaApp', 'Diagnostic Want rejected in release');
      return;
    }
    if (typeof action === 'string' && action.startsWith('tray-')) await this.trayAction(action.substring(5));
    else if (action === 'start') await AppRuntime.start();
    else if (action === 'stop') await AppRuntime.stop();
    else if (action === 'diagnostic-power-minimize' && this.stage) {
      if (want.parameters?.['powerMode'] === 2) await ProcessPowerPolicy.release();
      else await ProcessPowerPolicy.request();
      await this.stage.getMainWindowSync().minimize();
      this.recordLifecycle('hidden', 'diagnostic-minimize');
    }
    else if (action === 'diagnostic-power-tray') {
      await this.hideToTray('diagnostic-tray');
      if (want.parameters?.['powerMode'] === 2) await ProcessPowerPolicy.release();
      if (want.parameters?.['recover'] === true) {
        setTimeout(() => { ProcessPowerPolicy.request(); }, 30000);
      }
    }
    else if (action === 'diagnostic-passive-restore') {
      const requestId = want.parameters?.['requestId'];
      if (typeof requestId !== 'string' || requestId.length === 0) return;
      if (AppStorage.get<string>('passiveRestoreRequestId') === requestId) return;
      AppStorage.setOrCreate('passiveRestoreRequestId', requestId);
      AppStorage.setOrCreate('passiveInferenceWindow', true);
      await this.hideToTray('diagnostic-passive-wait');
      setTimeout(() => {
        if (!this.stage || this.quitting) return;
        this.recordLifecycle('restoring', 'diagnostic-passive-timer');
        TrayService.showPassive(this.stage, this.context).then(async () => {
          this.hidden = false;
          await BackgroundNotice.clear();
          this.recordLifecycle('visible', 'diagnostic-passive-restore');
        }).catch((error: Error) => this.recordLifecycle('restore-failed', String(error)));
      }, 30000);
    }
    else if (action === 'diagnostic-power-default') await ProcessPowerPolicy.release();
    else if (action === 'diagnostic-power-request') await ProcessPowerPolicy.request();
    else if (action === 'diagnostic-app-crash') {
      const result = bridge.appDebugCrash(this.context.filesDir);
      hilog.info(0, 'OllamaApp', '%{public}s', result);
    }
    else if (action === 'export-attachment-fixture') await exportAttachmentFixture(this.context);
    // Authorization-first E4 probe. Never accepts a filesystem path in Want,
    // and never changes the active model library from a picker result alone.
    else if (action === 'storage-pick') await ModelStorageService.select(this.context);
    else if (action === 'storage-pick-rw') await ModelStorageService.selectReadWrite(this.context);
    else if (action === 'storage-authorize-selected') await ModelStorageService.authorizeSelected(this.context);
    else if (action === 'storage-audit-ui' && this.stage) {
      // Preserve the authenticated ArkWeb instance; replacing stage content
      // destroyed it and left about:blank on return in the first diagnostic.
      await this.stage.getMainWindowSync().getUIContext().getRouter().pushUrl({ url: 'pages/StorageAudit' });
    }
    else if (action === 'storage-audit-close' && this.stage) {
      AppStorage.setOrCreate('trayDestination', 'settings:' + Date.now().toString());
      this.stage.getMainWindowSync().getUIContext().getRouter().back();
    }
    else if (action === 'command') {
      const argv = want.parameters?.['argv'];
      if (typeof argv !== 'string') throw new Error('argv must be a JSON string array');
      const args = JSON.parse(argv) as string[];
      hilog.info(0, 'OllamaApp', '%{public}s', bridge.command(this.context.filesDir, args, AppRuntime.port));
    }
    else if (this.stage) {
      AppStorage.setOrCreate('trayDestination', 'show:' + Date.now().toString());
      await this.showWindow();
    }
  }
  private async trayAction(code: string): Promise<void> {
    try {
      const file = fs.openSync(this.context.filesDir + '/tray-action.json', fs.OpenMode.READ_WRITE | fs.OpenMode.CREATE | fs.OpenMode.TRUNC);
      try { fs.writeSync(file.fd, JSON.stringify({ code, received: Date.now() })); }
      finally { fs.closeSync(file); }
    } catch (_) {} // Diagnostics must never prevent restore or shutdown.
    if (code === 'show' && this.stage) {
      AppStorage.setOrCreate('trayDestination', 'show:' + Date.now().toString());
      await this.showWindow();
    }
    else if ((code === 'settings' || code === 'logs') && this.stage) {
      AppStorage.setOrCreate('trayDestination', code + ':' + Date.now().toString());
      await this.showWindow();
    }
    else if (code === 'stop') await AppRuntime.stop();
    else if (code === 'quit') {
      if (this.quitting) return;
      this.quitting = true;
      try {
        await this.showWindow();
        await AppRuntime.stop();
        await TrayService.remove(this.context);
        this.recordLifecycle('quit', 'tray');
        await this.context.terminateSelf();
      } catch (error) {
        this.quitting = false;
        this.recordLifecycle('quit-failed', String(error));
        throw new Error(String(error));
      }
    }
  }
}
