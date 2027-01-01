# tools: CPU-only static SASS & Ascend C audit gates for Ascend 950 (`dav-3510`)

**When to read this file:** before spending NPU time after editing an Ascend C / `.asc` / SIMT kernel, to catch silent zero-byte C-API bugs, I-Cache cliff overflows (`32 KiB` AIC / `16 KiB` AIV / `8 KiB` SIMD VF), multi-SKU core hardcoding, KFC Mode-4 flag collisions, and unexpected `bisheng` scheduling regressions.

All tools are single-file Python 3.10+ stdlib CLIs (**zero NPU required**). Exit code `0` = clean / identical, `1` = problem or difference found.

| Question | Tool | Usage |
|---|---|---|
| What is the exact verbatim overload in this machine's CANN headers? | `query_capi.py` | `python3 tools/query_capi.py asc_copy_l0c2ub asc_reduce_max --type bfloat16_t` |
| Are there silent 0-byte API traps, I$ overflows, SIMT RF/wave cliffs, or multi-SKU hardcodes? | `asc950_audit.py` | `python3 tools/asc950_audit.py kernel.sass kernel.cpp --strict` |
| Did my edit change the compiled `elf64-hiipu` SASS schedule or code size? | `sasscmp_ascend.py` | `python3 tools/sasscmp_ascend.py base.sass new.sass` |

## Extracting `elf64-hiipu` disassembly on an Ascend host

```bash
# CANN 9.3+ (disassemble a compiled .so or .o directly):
msobjdump --sass build/libkernel.so > kernel.sass
# or extract device object files from a fat .so (CANN 9.3 emits *.aicore.o):
msobjdump --extract-elf build/libkernel.so && msobjdump --sass *.aicore.o > kernel.sass
```

## Interpreting `sasscmp_ascend.py` verdicts

- `IDENTICAL`: exact instruction match — nothing to re-time if resource usage and launch params are unchanged.
- `RENAME`: register/address renumbering only.
- `OPSEQ`: same opcode order, different immediates/operands.
- `OPMULTI`: same opcode multiset, instruction schedule shifted — re-time on NPU.
- `OPS`: opcode multiset changed; check code-size delta against the `32 KiB` (AIC), `16 KiB` (AIV), and `8 KiB` (SIMD VF) I-Cache cliffs.
