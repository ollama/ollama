import { childProcessManager } from '@kit.AbilityKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import bridge from 'libollamabridge.so';
import OllamaProcess from './OllamaProcess';

export class ArkRuntime {
  private static busy: boolean = false;
  private static timer: number = -1;

  static corePort(configured: number): number {
    if (configured !== 11434 || ArkRuntime.timer >= 0) return configured;
    const selected = bridge.arkCorePort();
    if (selected === 0) {
      throw new Error('Ollama 无法使用本机端口 11434 和 12434，请检查端口占用后重试。');
    }
    return selected;
  }

  static async begin(dir: string, port: number, ca: string): Promise<string> {
    const result = bridge.appStart(dir, port, ca);
    if (result.startsWith('error:')) return result;
    await ArkRuntime.launch(dir, port, ca);
    if (ArkRuntime.timer < 0) {
      ArkRuntime.timer = setInterval(() => {
        ArkRuntime.launch(dir, port, ca).catch((error: Error) => {
          hilog.error(0, 'OllamaRuntime', 'child launch error %{public}s', String(error));
        });
      }, 60);
    }
    return result;
  }

  static drain(): void {
    if (ArkRuntime.timer >= 0) clearInterval(ArkRuntime.timer);
    ArkRuntime.timer = -1;
  }

  private static async launch(dir: string, port: number, ca: string): Promise<void> {
    if (ArkRuntime.busy) return;
    const job = bridge.arkNext();
    if (!job) return;
    ArkRuntime.busy = true;
    const fields = job.split(' ');
    let pid = -1;
    try {
      // Keep a static import so the compiler includes the child module.
      if (OllamaProcess && fields.length === 4) {
        pid = await childProcessManager.startArkChildProcess('entry/ets/services/OllamaProcess.ets', {
          entryParams: [fields[0], dir, ca, fields[3], String(port)].join('\n'),
          fds: { 'control': Number(fields[1]), 'channel': Number(fields[2]) }
        });
      }
    } finally {
      let ack = bridge.arkCommit(pid);
      for (let attempt = 0; ack === 'waiting' && attempt < 160; attempt++) {
        await new Promise<void>((resolve) => { setTimeout(resolve, 25); });
        ack = bridge.arkCommit(pid);
      }
      // A returned PID with no handshake is different from a rejected launch.
      if (ack === 'waiting') ack = bridge.arkCommit(-2);
      ArkRuntime.busy = false;
      if (ack !== 'ok') throw new Error(ack);
    }
  }
}
