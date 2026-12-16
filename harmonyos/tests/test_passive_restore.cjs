const assert = require('assert');
const fs = require('fs');
const vm = require('vm');
const ts = require(process.env.TYPESCRIPT_JS || 'typescript');
const code = ts.transpileModule(fs.readFileSync(require('path').join(__dirname,
 '../hap/entry/src/main/ets/services/TrayService.ets'), 'utf8').replace(/^import .*;$/gm, ''),
 {compilerOptions:{target:ts.ScriptTarget.ES2018,module:ts.ModuleKind.CommonJS}}).outputText;
async function run(fail) {
 const calls=[], store=new Map(); let focusable=true;
 const main={getWindowProperties:()=>({focusable}),setWindowFocusable:async v=>{focusable=v;calls.push(['focusable',v]);},
 show:async()=>calls.push(['show'])};
 const ctx={exports:{},hilog:{warn:()=>{}},AppStorage:{get:k=>store.get(k),setOrCreate:(k,v)=>store.set(k,v)},
 window:{WindowStatusType:{UNDEFINED:0,MINIMIZE:1}}};vm.runInNewContext(code,ctx);
 const stage={getMainWindowSync:()=>main};
 const context={showAbility:async()=>{calls.push(['ability']);if(fail)throw Error('show failed');}};
 if(fail) {
  await assert.rejects(ctx.exports.TrayService.showPassive(stage,context),/show failed/);
  assert.strictEqual(focusable,true);assert.strictEqual(store.get('passiveInferenceWindow'),false);
  const tray=ctx.exports.TrayService;
  tray.status=ctx.window.WindowStatusType.MINIMIZE;
  main.restore=async()=>{throw Error('restore failed');};
  await assert.rejects(tray.showPassive(stage,context),/restore failed/);
  assert.strictEqual(focusable,true);assert.strictEqual(store.get('passiveInferenceWindow'),false);
  main.restore=async()=>calls.push(['restore']);
  await tray.showPassive(stage,context);
  assert.deepStrictEqual(calls.slice(-2),[['ability'],['restore']]);
  assert.strictEqual(focusable,false);assert.strictEqual(store.get('passiveInferenceWindow'),true);
 } else {
  await ctx.exports.TrayService.showPassive(stage,context);
  assert.strictEqual(focusable,false);assert.strictEqual(store.get('passiveInferenceWindow'),true);
  // A second passive request must not replace the original true with false.
  await ctx.exports.TrayService.showPassive(stage,context);
  await ctx.exports.TrayService.show(stage,context);
  assert.strictEqual(focusable,true);assert.strictEqual(store.get('passiveInferenceWindow'),false);
  assert.deepStrictEqual(calls.slice(-3),[['focusable',true],['ability'],['show']]);
 }
}
(async()=>{await run(false);await run(true);console.log('PASS: persistent passive focus, repeated restore, explicit user open, failure rollback');})().catch(e=>{console.error(e);process.exitCode=1});
