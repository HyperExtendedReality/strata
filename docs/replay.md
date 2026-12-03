# Deterministic Frame Capture & Replay

Strata can save a title's command trace and final presentation planes for inspection and Vulkan replay. Save captures outside the source tree when running a title with external assets.

```powershell
strata-cli run C:\fixtures\title.exe --capture C:\captures\frame.scap --capture-frame 5 --report C:\captures\run.json
strata-cli replay inspect C:\captures\frame.scap 0x1000
strata-cli replay extract C:\captures\frame.scap output C:\captures\output.rgba
strata-cli replay run C:\captures\frame.scap
strata-cli replay diff C:\captures\before.scap C:\captures\after.scap
```

`--capture` enables desktop presentation and defaults to the first frame. The executable capture includes the ordered RGBA8/BGRA8 input planes and the composited reference image. Replay reconstructs the Vulkan images and reruns the Slang presentation pipeline. The report gives the first differing pixel, maximum byte delta, and wall time and GPU timestamps for each composition pass when supported. `replay run` exits with an error if pixels differ.

Queue history includes every thin command, command-list boundaries, indirect clamp inputs, and presentation events from capture arming through the selected frame. The original command-only `SCAP` format still opens in `inspect` and `diff`. Replay records uploads for independent presentation planes in parallel and executes the final composition pass. Executing the earlier title commands requires pipeline binaries and the contents and lifetimes of the resources those commands reference. The capture currently records the commands' operands and snapshots the selected frame's presentation images.

To reproduce with generated input, run `strata-cli smoke --require-gpu --capture C:\captures\synthetic.scap`. Add `--window` to measure desktop presentation.

The optional guest address reports the last explicit writer and first explicit consumer in the recorded history. Shader memory accesses are opaque to this inspection. Use "output" or a zero-based plane index with the extraction command to export snapshot bytes and print their digest without opening a Vulkan device.

Add `--capture-count 3` to capture three consecutive composited frames starting at `--capture-frame`. With `--capture frame.scap --capture-frame 5`, the series contains `frame.5.scap`, `frame.6.scap`, and `frame.7.scap`. The first file includes history from startup. Subsequent files contain commands since the previous snapshot. Each file can replay its own composition independently, and each uses the existing history and image-size limits. The run reports an error if it exits before completing the series.
