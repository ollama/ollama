import { ChildProcess, ChildProcessArgs } from '@kit.AbilityKit';
import bridge from 'libollamabridge.so';
import { hilog } from '@kit.PerformanceAnalysisKit';
import process from '@ohos.process';

export default class OllamaProcess extends ChildProcess {
  onStart(args?: ChildProcessArgs): void {
    if (args && args.fds && args.entryParams) {
      const data = args.entryParams.split('\n');
      if (data.length === 5) {
        const result = bridge.arkChild(data[0], data[1], data[2], data[3], Number(data[4]),
          args.fds['control'], args.fds['channel']);
        if (result === 'started') return;
        hilog.error(0, 'OllamaRuntime', 'native launch failed %{public}s', result);
      }
    }
    process.exit(1);
  }
}
