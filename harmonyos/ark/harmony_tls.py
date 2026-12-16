"""Make an ARM64 c-shared build overlay for the OHOS musl loader.

The Ark process already has threads when it loads the service. Use a
TLSDESC relocation for the goroutine pointer so that the dynamic loader
can allocate a slot for each thread. Keep the installed GOROOT intact.
The assembly depends on the Go load_g/save_g register contract. Reject
unknown runtime inputs, even for releases with a matching version string.
"""
import hashlib
import json
import sys
from pathlib import Path

SOURCES = {
    "tls_arm64.s": "b710ccbed6a02b80cd44a6289fedc6adced85b91ca67fb7893bcfa57a99b4b0e",
    "cgo/gcc_arm64.S": "d57a3bdbc4b2dca74a4a0fa834e1dbb916abc237e9a1f08855f5274bcb884514",
    "cgo/callbacks.go": "133c0935662691a05b8cc9147d6b91ce3ec780d13942a06c322e122836ba6441",
    "rt0_linux_arm64.s": "0a25385a273553caac35617f06e62ae6c33dd9f2cdf579af3be666022137edfc",
    "rt0_android_arm64.s": "683f194afd2b24ab16bfb09863207df2c38a3b3c319ffd5678682b57998d44b9",
}

gopath, out = (Path(arg).resolve() for arg in sys.argv[1:])
rt = gopath / "src/runtime"
for path, digest in SOURCES.items():
    if hashlib.sha256((rt / path).read_bytes()).hexdigest() != digest:
        raise ValueError("Unqualified Go ARM64 runtime source " + path)

out.mkdir(parents=True)
rep = {}


def patch(path, contents):
    f = out / path.name
    f.write_text(contents)
    rep[str(path)] = str(f)


tls = rt/'tls_arm64.s'
asm = rt/'cgo/gcc_arm64.S'
callbacks = rt/'cgo/callbacks.go'
go = callbacks.read_text()
code = tls.read_text()
# x0 and x27 are the scratch registers used by the Go stubs. Preserve x1
# and the link register across the descriptor call. The thread pointer is
# read after the resolver, which returns the per-thread offset in x0.
extra = r"""
.section .tbss,"awT",%nobits
.p2align 3
.type ohos_go_g, %tls_object
.local ohos_go_g
ohos_go_g:
    .zero 8
.size ohos_go_g, 8
.text
"""
for meth, op in [('load','ldr'), ('save','str')]:
    addr = '_cgo_harmony_'+meth+'_g'
    fun = 'x'+addr
    go += f"""
//go:cgo_import_static {fun}
//go:linkname {fun} {fun}
//go:linkname {addr} {addr}
var {fun} byte
var {addr} = &{fun}
"""
    pos=code.index('\tMRS_TPIDR_R0',code.index('TEXT runtime·'+meth+'_g'))
    end=code.index('nocgo:',pos)
    code=code[:pos]+f'\tMOVD\t{addr}(SB), R27\n\tJMP\t(R27)\n\n'+code[end:]
    extra+=f"""
.p2align 2
.global {fun}
.hidden {fun}
.type {fun}, %function
{fun}:
    .cfi_startproc
    hint #34
    stp x1, x30, [sp, #-16]!
    .cfi_def_cfa_offset 16
    .cfi_offset x1,-16
    .cfi_offset x30,-8
    adrp x0, :tlsdesc:ohos_go_g
    ldr x1, [x0, :tlsdesc_lo12:ohos_go_g]
    add x0, x0, :tlsdesc_lo12:ohos_go_g
    .tlsdesccall ohos_go_g
    blr x1
    mrs x27, tpidr_el0
    {op} x28, [x27, x0]
    ldp x1, x30, [sp], #16
    .cfi_def_cfa_offset 0
    .cfi_restore x1
    .cfi_restore x30
    ret
    .cfi_endproc
.size {fun}, .-{fun}
"""
patch(asm,asm.read_text()+extra)
patch(tls,code)
patch(callbacks,go)
# OHOS does not supply argc/argv to ELF constructors. Reuse Go's c-shared
# bootstrap for this ABI, then supply service arguments in each entry point.
stub = rt/'rt0_linux_arm64.s'
source = stub.read_text()
bootstrap = (rt/'rt0_android_arm64.s').read_text()
source = source[:source.index('TEXT _rt0_arm64_linux_lib')]
source += bootstrap[bootstrap.index('TEXT _rt0_arm64_android_lib'):].replace(
    '_rt0_arm64_android', '_rt0_arm64_linux'
).replace('"gojni"', '"ollama"')
patch(stub,source)
(out / "overlay.json").write_text(json.dumps({"Replace": rep}, indent=2))
