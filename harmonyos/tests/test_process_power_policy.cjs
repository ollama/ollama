// Run with TYPESCRIPT_JS=/path/to/typescript.js node <this-file>.
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const ts = require(process.env.TYPESCRIPT_JS || 'typescript');
const source = path.resolve(__dirname, '../hap/entry/src/main/ets/services/ProcessPowerPolicy.ets');
function load(api) {
    const states = [];
    const warnings = [];
    const code = fs.readFileSync(source, 'utf8').replace(/^import .*;$/gm, '');
    const output = ts.transpileModule(code, {
        compilerOptions: { target: ts.ScriptTarget.ES2018, module: ts.ModuleKind.CommonJS }
    }).outputText;
    const context = { exports: {}, process: { pid: 123 }, backgroundProcessManager: api,
        AppStorage: { setOrCreate: (_, value) => states.push(value), get: () => states.at(-1) },
        hilog: { info: () => {}, warn: (...args) => warnings.push(args) } };
    vm.runInNewContext(output, context);
    return { policy: context.exports.ProcessPowerPolicy, states, warnings };
}
function checkDesktopLogsAndMenu() {
    const ets = path.resolve(__dirname, '../hap/entry/src/main/ets');
    const logs = fs.readFileSync(path.join(ets, 'components/DesktopLogs.ets'), 'utf8');
    // Execute the component's non-UI methods without requiring an ArkUI renderer.
    const methods = logs.slice(logs.indexOf('private tail('), logs.indexOf('  build()'));
    const code = ts.transpileModule(`class Logs { ${methods} }\nnew Logs()`, {
        compilerOptions: { target: ts.ScriptTarget.ES2018 }
    }).outputText;
    const opened = [];
    const closed = [];
    const component = vm.runInNewContext(code, {
        AppRuntime: { context: { filesDir: '/app' } },
        fs: {
            OpenMode: { READ_ONLY: 0 },
            openSync(name) {
                opened.push(name);
                if (name.endsWith('ollama-app.log')) throw Error('missing');
                return { fd: 42 };
            },
            statSync: () => ({ size: 70000 }),
            readSync(fd, buffer, options) {
                assert.strictEqual(options.offset, 70000 - 65536);
                assert.strictEqual(buffer.byteLength, 65536);
                return 0;
            },
            closeSync: file => closed.push(file.fd)
        },
        util: { TextDecoder: class { decodeWithStream() { return 'core output'; } } }
    });
    component.aboutToAppear();
    assert.deepStrictEqual(opened, ['/app/ollama-app.log', '/app/.ollama/logs/server.log']);
    assert.deepStrictEqual(closed, [42]);
    assert.match(component.contents, /Log unavailable: .*missing/);
    assert.match(component.contents, /core output/);
    assert.doesNotMatch(component.contents, /llama-server/);

    const menu = fs.readFileSync(path.join(ets, 'pages/TrayMenu.ets'), 'utf8');
    const entries = [...menu.matchAll(/MenuItem\(\{ content: '([^']+)' \}\)[\s\S]*?this\.open\('([^']+)'\)/g)];
    assert.deepStrictEqual(entries.map(([, label, action]) => [label, action]), [
        ['Open Ollama', 'show'], ['Settings', 'settings'], ['View logs', 'logs'], ['Quit Ollama', 'quit']
    ]);
    assert.doesNotMatch(menu, /\.contentFont\(\s*\{\s*size:\s*18\b/);
}
async function main() {
    checkDesktopLogsAndMenu();
    const calls = [];
    const api = { PowerSaveMode: { EFFICIENCY_MODE: 1, DEFAULT_MODE: 2 },
        setPowerSaveMode: async (pid, mode) => { calls.push([pid, mode]); },
        isPowerSaveMode: async () => false };
    const ready = load(api);
    await Promise.all([ready.policy.request(), ready.policy.release()]);
    assert.deepStrictEqual(calls, [[123, 1], [123, 2]]);
    assert.strictEqual(JSON.parse(ready.states[0]).scope, 'host-process');
    assert.strictEqual(JSON.parse(ready.states[1]).requested, 2);
    await ready.policy.require();
    const nap = load(Object.assign({}, api, { isPowerSaveMode: async () => true }));
    await nap.policy.request();
    assert.strictEqual(nap.warnings.length, 1);
    await assert.rejects(nap.policy.require(), /non-Nap/);
    assert.strictEqual(JSON.parse(nap.states[0]).effectivePowerSave, true);
    let fail = true;
    const rejected = load(Object.assign({}, api, { setPowerSaveMode: async () => {
        if (fail) { fail = false; throw new Error('31800003 user override'); }
    } }));
    await rejected.policy.request();
    assert(rejected.states[0].includes('31800003'));
    await rejected.policy.request();
    assert.strictEqual(JSON.parse(rejected.states[1]).effectivePowerSave, false);
    let releases = 0, taskStops = 0;
    const storage = new Map();
    const runtimeSource = path.resolve(__dirname, '../hap/entry/src/main/ets/services/AppRuntime.ets');
    const runtimeCode = ts.transpileModule(fs.readFileSync(runtimeSource, 'utf8').replace(/^import .*;$/gm, ''), {
        compilerOptions: { target: ts.ScriptTarget.ES2018, module: ts.ModuleKind.CommonJS }
    }).outputText;
    const runtimeContext = { exports: {}, InferenceAdmission: {setAccepting: () => {}},
        ProcessPowerPolicy: { release: async () => { releases++; } },
        AppStorage: { setOrCreate: (key, value) => storage.set(key, value) },
        backgroundTaskManager: { stopBackgroundRunning: async () => { taskStops++; } },
        bridge: { appStop: () => 'stopping', stop: () => 'stopping',
            status: () => 'stopped', appShutdownStatus: () => 'stopped' } };
    vm.runInNewContext(runtimeCode, runtimeContext);
    const runtime = runtimeContext.exports.AppRuntime;
    runtime.task = true;
    runtime.context = { filesDir: '/owned' };
    await runtime.stop();
    assert.strictEqual(taskStops, 1);
    assert.strictEqual(runtime.task, false);
    assert.strictEqual(releases, 0);
    assert.strictEqual(storage.get('serviceStatus'), 'stopped');
    runtimeContext.bridge.appStop = () => 'error: drain failed';
    await assert.rejects(runtime.stop());
    assert.strictEqual(releases, 0);
    const mainSource = path.resolve(__dirname, '../hap/entry/src/main/ets/entryability/MainAbility.ets');
    const mainCode = ts.transpileModule(fs.readFileSync(mainSource, 'utf8').replace(/^import .*;$/gm, ''), {
        compilerOptions: { target: ts.ScriptTarget.ES2018, module: ts.ModuleKind.CommonJS }
    }).outputText;
    const abilityContext = { exports: {}, InferenceAdmission: {busy: () => false}, UIAbility: class { onDestroy() {} },
        ProcessPowerPolicy: { release: () => { releases++; } } };
    vm.runInNewContext(mainCode, abilityContext);
    new abilityContext.exports.default().onDestroy();
    assert.strictEqual(releases, 0);
    const events = [];
    Object.assign(abilityContext, {
        BuildProfile: { DEBUG: true }, AppRuntime: { task: true }, TrayService: { installed: true },
        ProcessPowerPolicy: { request: async () => events.push('request'), release: async () => events.push('release') },
        BackgroundNotice: { prepare: async () => events.push('prepare'), publish: async () => events.push('publish') }
    });
    const tray = new abilityContext.exports.default();
    tray.context = { hideAbility: async () => events.push('hide') };
    tray.recordLifecycle = (state, reason) => events.push(state + ':' + reason);
    await tray.dispatch({ parameters: { action: 'diagnostic-power-tray', powerMode: 1 } });
    assert.deepStrictEqual(events, ['request', 'hide', 'hidden:diagnostic-tray', 'publish']);
    const diagnosticStore = new Map();
    abilityContext.AppStorage = {get: key => diagnosticStore.get(key),
        setOrCreate: (key, value) => diagnosticStore.set(key, value)};
    let deferredRestore;
    abilityContext.setTimeout = callback => { deferredRestore = callback; return 1; };
    abilityContext.BackgroundNotice.clear = async () => {};
    const passive = new abilityContext.exports.default();
    passive.stage = {};
    passive.context = { hideAbility: async () => {} };
    const states = [];
    passive.recordLifecycle = (state, reason) => states.push([state, reason]);
    abilityContext.TrayService.showPassive = async () => {
        // Some restore paths redeliver the current Want. It must not hide again.
        const replayed = new abilityContext.exports.default();
        replayed.recordLifecycle = () => { throw Error('replayed action'); };
        await replayed.dispatch({ parameters: { action: 'diagnostic-passive-restore', requestId: 'test' } });
    };
    await passive.dispatch({ parameters: { action: 'diagnostic-passive-restore', requestId: 'test' } });
    deferredRestore();
    await new Promise(setImmediate);
    assert.strictEqual(states.filter(x => x[0] === 'hidden').length, 1);
    assert.deepStrictEqual(states[states.length - 1], ['visible', 'diagnostic-passive-restore']);
    let requirements = 0, passiveShows = 0, completePower;
    abilityContext.InferenceAdmission.busy = () => true;
    abilityContext.ProcessPowerPolicy.require = async () => { requirements++; };
    abilityContext.TrayService.showPassive = async () => { passiveShows++; };
    const busy = new abilityContext.exports.default();
    busy.stage = {}; busy.context = { hideAbility: async () => { throw Error('hid during active inference'); } };
    busy.recordLifecycle = () => {};
    await busy.hideToTray('user-close');
    assert.strictEqual(passiveShows, 1);
    busy.hidden = true;
    requirements = 0; passiveShows = 0;
    abilityContext.ProcessPowerPolicy.require = () => { requirements++; return new Promise(r => { completePower = r; }); };
    const firstAdmission = busy.prepareInference();
    const secondAdmission = busy.prepareInference(true);
    completePower(); await Promise.all([firstAdmission, secondAdmission]);
    assert.strictEqual(requirements, 1); assert.strictEqual(passiveShows, 1);
    assert.strictEqual(busy.hidden, false);
    abilityContext.InferenceAdmission.busy = () => false;
    abilityContext.BuildProfile.DEBUG = false;
    events.length = 0;
    abilityContext.hilog = { warn: () => {}, error: () => {} };
    await tray.dispatch({ parameters: { action: 'diagnostic-power-tray', powerMode: 2 } });
    assert.deepStrictEqual(events, []);
    // When hideAbility fails with StartOptions check failed (e.g. after sceneboard restart),
    // hideToTray must reinstall tray and fall back to minimize so Close is never dead.
    let reinstalled = 0, minimized = 0;
    abilityContext.TrayService.reinstall = async () => { reinstalled++; };
    const fallbackTray = new abilityContext.exports.default();
    fallbackTray.stage = { getMainWindowSync: () => ({ minimize: async () => { minimized++; } }) };
    fallbackTray.context = { hideAbility: async () => { throw Error('The StartOptions check failed.'); } };
    const fallbackStates = [];
    fallbackTray.recordLifecycle = (state, reason) => fallbackStates.push([state, reason]);
    await fallbackTray.hideToTray('windowStageClose');
    assert.strictEqual(reinstalled, 1);
    assert.strictEqual(minimized, 1);
    assert.strictEqual(fallbackTray.hidden, true);
    assert.deepStrictEqual(fallbackStates[0], ['hidden', 'windowStageClose:minimize-fallback']);
    abilityContext.LoginStartupService = { refresh: () => {} };
    fallbackTray.onForeground();
    assert.strictEqual(fallbackTray.hidden, false);
    let completeStartup, launched = 0, trayInstalls = 0;
    const startup = new Promise(resolve => { completeStartup = resolve; });
    const entrySource = path.resolve(__dirname, '../hap/entry/src/main/ets/entryability/EntryAbility.ets');
    const entryCode = ts.transpileModule(fs.readFileSync(entrySource, 'utf8').replace(/^import .*;$/gm, ''), {
        compilerOptions: { target: ts.ScriptTarget.ES2018, module: ts.ModuleKind.CommonJS }
    }).outputText;
    const entryContext = { exports: {}, UIAbility: class {},
        ProcessPowerPolicy: { request: () => startup }, LoginStartupService: { recordLaunch: () => {} },
        TrayService: { installed: true, install: async () => { trayInstalls++; } },
        contextConstant: { ProcessMode: { ATTACH_TO_STATUS_BAR_ITEM: 1 }, StartupVisibility: { STARTUP_SHOW: 1 } } };
    vm.runInNewContext(entryCode, entryContext);
    const entry = new entryContext.exports.default();
    entry.context = { startAbility: async () => { launched++; }, terminateSelf: async () => {} };
    entry.onCreate({}, {});
    const forwarding = entry.forward();
    await new Promise(setImmediate);
    assert.strictEqual(launched, 0); assert.strictEqual(trayInstalls, 0);
    completeStartup(); await forwarding;
    assert.strictEqual(launched, 1); assert.strictEqual(trayInstalls, 1);
    console.log('PASS: startup power barrier before host launch; lifecycle policy; real tray hide; release diagnostics guard');
}
main().catch(error => { console.error(error); process.exitCode = 1; });
