# XDsp API definitions and repository evidence

This is a research reference for the console audio DSP (`chad.dll`), compiled from the compatibility-layer repositories on 2026-12-04. Definitions below describe the x64 compatibility implementations and their evidence; they are not an independently verified complete SDK specification. Several repositories share ancestry, so agreement between them is not independent confirmation. Names of types and fields below are descriptive.

## Exports and proposed signatures

`HRESULT` is a signed 32-bit result; these shims use the Windows x64 system calling convention. Handles are opaque. The following signatures reflect Strata and XSEmu, and are supported by the similar VIctory-family implementations:

```c
HRESULT XDspConnectWithMaximumStreamLimit(
    void *base_buffer, uint32_t base_buffer_length,
    uint32_t aggregate_ir_seconds, uint32_t max_streams,
    uint32_t max_channels, void **client_out);
HRESULT XDspDisconnect(void *client);
HRESULT XDspActivate(void *client, const XDspActivationParameters *params,
                     const XDspStatus **status_out, void **stream_out);
HRESULT XDspDeactivate(void *stream);
HRESULT XDspSubmitCommand(void *stream, const XDspCommand *command,
                          uint32_t *sequence_out);
```

The Mandy `chad.cpp` shim also defines `XDspConnect(base_buffer, base_buffer_length, aggregate_ir_seconds, client_out)`, although its export table does not register it. ReVIctory's notes name `XDspSubmitCommandWithEnvelope` and describe per-block gains, but do not provide a signature or an implementation. Neither is currently resolved by Strata. Do not infer their ABI from these names.

**Conflicting evidence:** Mandy's separate `chad.cpp` claims five activation arguments, four deactivation arguments, and two submit arguments; its `xapu_chad.cpp` instead uses four, four, and three, respectively. xcl uses four arguments for activation, deactivation, and submit without interpreting most of them. Mandy's call-site notes report an activation wrapper swapping `r8` and `r9` and a submit wrapper swapping `rcx` and `rdx`; wrapper signatures are not necessarily the export signatures. Extra register values do not by themselves establish argument count. Resolve these differences with independent observations before assuming a universal ABI.

## Data layouts

Offsets and sizes below are for the 64-bit implementations. Activation is explicitly packed; its pointer at `+0x14` can be unaligned. Read packed fields without creating aligned references.

### Activation parameters — 28 bytes

| Offset | Size | Field | Meaning |
|---:|---:|---|---|
| 0x00 | 4 | `kind` | Processing type |
| 0x04 | 4 | `options` | Activation flags |
| 0x08 | 4 | `block_frames` | Frames per command |
| 0x0c | 4 | `channels` | Stream channel count |
| 0x10 | 4 | `response_floats` | Impulse response length in floats; ReVIctory says per response channel, including its reduction table |
| 0x14 | 8 | `response` | Guest pointer to response data |

XSEmu identifies processing types 1 = convolution, 2 = forward transform, 3 = inverse transform. It names option bits `0x2` deinterleaved, `0x4` polar, and `0x8` stereo response. Its validation accepts convolution blocks of 512 or 1024 frames with one or two channels and rejects polar convolution; transform blocks of 512, 1024 or 2048 frames require one channel. Deinterleaving and stereo-response flags require two channels. These are implementation validations, not proof that every other configuration is invalid in the native API.

### Command — 32 bytes

| Offset | Size | Field | Meaning |
|---:|---:|---|---|
| 0x00 | 4 | `begin_scale` | Float gain at block start |
| 0x04 | 4 | `end_scale` | Float gain at block end |
| 0x08 | 8 | `input` | Guest input buffer pointer |
| 0x10 | 8 | `output` | Guest output buffer pointer |
| 0x18 | 8 | `block_buffer_multiplier` | Named by XSEmu; Strata treats this field as reserved. Its semantics remain unverified. |

ReVIctory describes the gain at frame `i` as `begin_scale + i * (end_scale - begin_scale) / block_frames`, applied to each channel. The default stereo layout is interleaved; option `0x2` selects planar/deinterleaved samples. The sequence output is optional in Strata and XSEmu.

### Status — 16 bytes

| Offset | Size | XSEmu field | Evidence / caveat |
|---:|---:|---|---|
| 0x00 | 4 | `last_submitted` | Sequence last submitted |
| 0x04 | 4 | `last_processed` | Last completed sequence; also identified by ReVIctory |
| 0x08 | 4 | `first_failed` | XSEmu name; ReVIctory labels this reserved |
| 0x0c | 4 | `result` | HRESULT/result for completion |

XSEmu uses atomic fields and a worker queue; Strata completes synchronously. Status lifetime, visibility, ordering, sequence wraparound, and error reporting need native verification. XSEmu drains pending work before deactivation and rejects disconnect with active streams; Strata currently removes owned streams on disconnect. These are different shim policies, not established native guarantees.

## Impulse-response representation

ReVIctory reports checking the following against an SDK transform tool using known impulses, while its repository notes say the source was rewritten in its own words. XSEmu describes a related implementation. These observations concern convolution, not the unknown transform input/output layouts.

- For block size `P` frames, each frequency block contains `P` complex values in `2P` floats, real and imaginary interleaved. It represents an unnormalized `2P`-point FFT of the previous and current `P`-sample tap partitions, with zeros before the beginning. The Nyquist bin is omitted; the imaginary slot for DC is zero.
- For `S` response partitions, the notes report `S + 2` blocks, with the last one zero. An optional additional reduction/schedule table begins with bit pattern `0xFFFFACE1`; treat it as integer bits rather than rejecting the resulting NaN as a bad sample. Up to 15 pairs of 16-bit cutoff-bin and first-block values follow.
- Stereo response data is stored channel by channel. The documented length is per channel, including the table. Stereo stream layout and stereo response layout are separate options.
- XSEmu computes mono and shared-response stereo convolution for 512- and 1024-frame blocks; it reports unsupported stereo responses and transform modes as silent. ReVIctory has additional fallback modes. Hardware scaling and reduction-table effects are not fully established.

## Results and validation differences

| Value | Name or use in repositories |
|---|---|
| `0x00000000` | `S_OK` |
| `0x80004003` | `E_POINTER` |
| `0x80070057` | `E_INVALIDARG` |
| `0x8007000E` | `E_OUTOFMEMORY` |
| `0x80004001` | `E_NOTIMPL`, used by Strata for unsupported configurations |
| `0x8AC810A0` | XSEmu `QUEUE_FULL` |
| `0x8AC810A4` | XSEmu `NOT_ALL_HANDLES_DEACTIVATED` |
| `0x8004E401`, `0x8004E402` | Mandy labels these maximum clients and aggregate impulse response errors; unverified against native implementation |

Strata requires a non-null base buffer, length from `0x10000` through `0x1f400000`, at most 128 aggregate IR seconds, 1–256 streams, and 1–2 channels. XSEmu uses similar upper bounds but allows zero streams/channels at connection validation. Mandy claims a measured call with zero length and accepts it. Treat these limits and error choices as shim-specific until confirmed. Strata implements kind 1 with options 0, 0x2 (deinterleaved buffers), and 0x8 (per-channel stereo responses), including combinations. The response length is interpreted per response channel. Other processing types and option bits remain unsupported; native behavior and the sample-layout heuristic still need verification.

## Source index

Paths are relative to the parent `compatibility layer` directory:

- `strata/crates/strata-hle/src/xdsp.rs` — current signatures, structures, validation, synchronous execution and export resolver.
- `strata/crates/strata-hle/src/audio.rs` and `dsp.rs` — response analysis and convolution support.
- `XSEmu/core/crates/audio/src/chad.rs` — packed structures, constants, asynchronous queue, lifecycle and convolver.
- `XSEmu/core/crates/audio/src/lib.rs` — export registration.
- `ReVIctory/docs/xbox-api-notes.md` — SDK-based audit, response-tool observations, envelope export mention and layouts.
- `ReVIctory/crates/victory-hle/src/modules/dsp.rs` and `dsp/convolve.rs` — convolution behavior, modes, validation and tests.
- `Darner/crates/darner-hle/src/modules/dsp.rs` and `dsp/convolve.rs` — related implementation and concurrency tests.
- `ICONIC-GDK-NVIDIA`, `foxhound`, `jaxe`, `miranda`, `VIctory-SandBar`, `VIctory-MA`, `victory-lowmem`, `victory-xiaohu`, and `ScarlettPort/engine` contain related DSP/convolution variants; other VIctory-family forks contain DSP shims. Shared structure means they should not be counted as independent sources.
- `mandy/runtime/shims/chad.cpp`, `xapu_chad.cpp`, `mandy/runtime/test/xapu_chad_test.cpp`, and `mandy/docs/audio_hal_exe_calls.md` — alternative shim signatures, test assumptions and call-site observations.
- `xcl/crates/xcl/src/hle/acphal.rs` and `ScarlettPort/runtime/xcl/crates/xcl/src/hle/acphal.rs` — connection and placeholder DSP exports; arguments and behavior are largely uninterpreted.
- `mandy/docs/gdk_public_reference.md` — reports no public GDK reference found for the five imported XDsp symbols.

The repository search covered XDsp text references across the sibling trees, excluding Git metadata and build/dependency directories. It does not establish that no definitions exist in binary files, ignored files, SDK installations, or sources outside these repositories.

## Forward and inverse transform investigation (2026-12-04)

**Status: unresolved; Strata returns `E_NOTIMPL` at activation for process types 2 and 3.** A search of the sibling repositories found no implementation or native test vectors establishing the transform input or output layout. XSEmu explicitly says the layouts are unknown and emits silence for these modes; its transform size/channel checks are shim behavior, not proof of native behavior. ReVIctory's description of the impulse-response FFT covers convolution data and must not be assumed to define the standalone transform ABI. The DirectXMath `XDSP` CPU utility is a separate API and does not establish `chad.dll` layouts.

To implement these modes correctly, obtain an authoritative XDspAudio transform specification or capture independently produced native input/output vectors and establish:

1. Input and output buffer sizes and alignment for each supported frame count; whether operation can be in place and whether the final command field changes buffer sizing or stride.
2. Real versus complex input/output, ordering of bins, complex packing or swizzling, DC and Nyquist representation, and the effect of the polar option.
3. Forward/inverse sign conventions and normalization, and whether the scale ramp is applied before or after each transform.
4. Permitted channel counts and option combinations; error behavior, completion ordering, and buffer lifetime.

Suggested vectors: a unit impulse at several positions, a constant signal, a single-bin sinusoid, and independently formed complex spectra, at every documented block size, with canary bytes surrounding both buffers. Compare native forward and inverse results separately, including non-unit scales and polar mode; round trips alone cannot disambiguate matching errors in both directions. Record the source and conditions of each capture. Until such evidence exists, do not substitute a guessed FFT layout or report silent output as successful execution.

## Xbox XDSP overview supplied by the user

The overview specifies up to eight concurrent connections and 128 aggregate impulse-response seconds across connections; a connection needs a nonzero impulse-response budget to activate convolution. Convolution supports 512- and 1024-frame blocks, mono and stereo audio, deinterleaved stereo, and mono or stereo responses. The overview states that buffers are 16-byte aligned and that the impulse response is in the frequency domain. It also lists 512-, 1024-, and 2048-frame FFT/IFFT and a polar option, but does not define transform buffer packing, scaling, or normalization. Envelope submission is mentioned without its signature or data layout.

Strata enforces the connection count, aggregate budget, and nonzero convolution budget. Hardware alignment requirements and hardware queue timing are not yet modeled. Error codes for exceeding these limits are not specified by the supplied overview; the implementation's errors should not be treated as confirmed native values.

## FFT/IFFT walkthrough supplied by the user

The official walkthrough says FFT and IFFT activation uses one channel, a null impulse-response pointer, and a zero impulse-response length. Option `EnablePolarFormat` selects polar rather than Cartesian output for the forward transform, and polar rather than Cartesian input for the inverse transform. Each submitted input buffer contains exactly `blockFrameCount` data; command buffers must be 16-byte aligned. The walkthrough does not define complex-number packing, output buffer extent, sign convention, or normalization, so it does not by itself establish a safe transform implementation.

The walkthrough states that `XDspDisconnect` returns `XDSP_E_NOT_ALL_HANDLES_DEACTIVATED` until all streams are deactivated. Strata now retains the connection and stream state when disconnect is attempted early. Strata's synchronous command path has no pending results on return; hardware queue-full and pending-results behavior remains unimplemented.
