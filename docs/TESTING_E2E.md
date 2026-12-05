# End-to-end testing with the synthetic title

`crates/strata-cli/tests/e2e_synthetic_title.rs` runs a tiny console-style
title through the real `strata-cli` binary in a child process. The title is
generated in the test from bytes (a hand-assembled PE32+), so there is no
binary blob, no third-party code and nothing title-specific: it can be shared
freely.

## Run it

```powershell
cargo test -p strata-cli --test e2e_synthetic_title
cargo test -p strata-cli --test e2e_synthetic_title -- --nocapture   # see SKIPPED notices
```

Windows x86-64 only (the file is compiled out elsewhere). No GPU is needed:
`strata-cli run` only touches Vulkan when the title calls the graphics API,
and the fixture does not. The forced-exit case waits through the guest's
default five-second grace period.

A test prints `SKIPPED <name>: <reason>` and returns when the host refuses to
map unsigned images (Smart App Control / AppLocker). Count SKIPPED lines as
missing coverage.

To try the fixture by hand:

```powershell
$env:STRATA_E2E_DUMP_DIR = "$PWD\target\e2e"
cargo test -p strata-cli --test e2e_synthetic_title dump_fixture -- --ignored
target\debug\strata-cli.exe run target\e2e\synthetic_title.exe --offline --data-root target\e2e\data
```

## What the title does

Linked at base `0x7FFE0000` (always occupied by KUSER_SHARED_DATA) so the OS
must relocate it. It imports:

| Import | Expected resolution |
|---|---|
| `xgameruntime.dll!XSystemGetDeviceType` | Strata HLE (returns 5 or 6) |
| `kernel32.dll!GetCurrentProcessId` | host passthrough |
| `kernel32.dll!ExitProcess` | Strata override (ends the title, not the process) |
| `strata_e2e_missing.dll!StrataE2eNotImplemented` | **unresolved**: bound to a named stub and reported |

It has a TLS directory with one callback that records each notification
reason. The entry point checks everything itself and exits with
`0x80 + failed-check mask` (bit 0 TLS `PROCESS_ATTACH`, 1 relocated pointer,
2 HLE import, 3 host import, 4 stub slot is an address, 5 stub call returned
0), or with the requested code when all checks pass.

## Covered

- Image mapping and relocation (loader base differs from the preferred base;
  a relocated absolute pointer still points at itself).
- Import resolution: HLE / host / unresolved counts in stdout, in the
  `--report` JSON and in the crash log; unresolved import named, never
  silently dropped; `bind-check` lists exactly that import.
- TLS callback runs with `DLL_PROCESS_ATTACH` before the entry point.
- Entry call; exit code propagation for return and for `ExitProcess`
  (0, 7, 42); process shuts down within the timeout (90 s, then killed).
- A title-local DLL rejects `DLL_PROCESS_ATTACH`. The run report names the
  DLL and identifies the `attach` stage before the executable entry runs.
  Its already attached dependency runs `DLL_PROCESS_DETACH`, which the
  test observes through a marker written by the callback. Both modules
  are retired.
- A worker requests exit code zero while the guest main thread keeps
  running. Forced termination produces a failed CLI exit and a failed
  report that preserves the guest's original code.
- Unresolved import called: `--unimplemented zero` returns 0 and the call is
  listed under `called_import_stubs`, with `startup.used_unimplemented_calls`
  set even if the guest exits with code 0. `called_import_sites` records each
  called import's first caller as a module-relative address where available.
  `trap` interrupts execution.
- The run report records load and guest execution duration, the stage for a
  loader or execution error, and whether a frame was queued. A windowed
  guest that exits without calling PresentX reports `no-present-call`.
- Failures, each with an actionable message and the failing stage in the
  crash log (`cannot load ... at the <stage> stage`): empty file, truncated
  headers, truncated section, not an MZ file, bad PE signature, 32-bit
  machine, PE32 optional header, foreign machine (OS loader rejection), and a
  missing path or directory (refused before loading). A TLS directory in
  the PE headers is rejected at the `prepare` stage.

## Not covered (needs a GPU or a window)

D3D12/XG calls, `PresentX`, frame capture and audio. See
`crates/strata-hle/tests/probe.rs` (`--ignored`) and
`crates/strata-cli/tests/display.rs`.

