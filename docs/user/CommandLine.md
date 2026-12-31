# User Handbook - Command Line

There are two main applications, an SDL-based app (`eden-cli`) and a Qt based app (`eden`); both accept the same command line arguments.

- `./eden <path>`: Running with a single argument and nothing else, will make the emulator look for the given file and load it, this behavior is similar to `eden-cli`; allows dragging and dropping games into the application.
- `--debug/-d`: Enter debug mode, allow gdb stub at port `1234`
- `--config/-c`: Specify alternate configuration file.
- `--fullscreen/-f`: Use fullscreen.
- `--help/-h`: Display help.
- `--game/-g <path>`: Alternate way to specify what to load; overrides other arguments. However let it be noted that arguments that use `-` will be treated as options/ignored, if your game, for some reason, starts with `-`, in order to safely handle it you may need to specify it as an argument.
- `--multiplayer/-m`: Specify multiplayer options.
- `--program/-p`: Specify the program arguments to pass (optional).
- `--user/-u <number>`: Specify the user index.
- `--version/-v`: Display version and quit.
- `--input-profile/-i <name>`: Specifies input profile name to use (for player #0 only).
- `--null-render/-n`: Forces the usage of the "Null" render backend irrespective of settings.
- `--filter/-x`: Sets the debug log filter irrespective of settings.
- `--singlecore/-s`: Forces single-core regardless of settings.
- `--profile-output/-P <path>`: Opt in to a JSON performance report written when Eden exits normally.

## Performance profiles

Run `eden -g <homebrew.nro> --profile-output <report.json>` to record a profile. The output
directory must already exist. For a cold/warm comparison, use a fresh portable `user` folder and
shader cache for the cold run, then repeat with the same folder and a different report path.
Keep the game, settings, driver, and power state unchanged.

The report's `metrics` contain call counts and accumulated host wall nanoseconds. `jit_compile`
includes `jit_translate`, `jit_optimize`, and `jit_emit`; `jit_run` and `jit_code` include time in
callbacks and compilation reached from generated code. Sums across threads can exceed elapsed
process time and categories must not be added together. `memory_fallback` covers Dynarmic's slow
memory callbacks, not direct fastmem accesses. `kernel_svc` and `hle_ipc` can overlap.
`shader_translate` and `shader_spirv` cover Vulkan guest shader work; `shader_module_driver` and
`pipeline_driver` time the corresponding host driver calls. `queue_submit` and `gpu_wait` time
host calls/waits, not GPU execution. OpenGL and other renderers are not covered by the Vulkan metrics.

`blocks` lists full Dynarmic location descriptors with exact entry counts and compilation costs,
sorted by entries; `guest_pc` is the address alone and `jit_session` separates JIT instances
(including cores and subsequent games). `guest_cycles` is the nominal translated block tick count,
not an instruction count; A32 conditional failures have a separate path not represented by this field.
`ir_ops` is the optimized IR length, and `host_bytes` is emitted code size from the latest
compilation of that descriptor. Counts and sizes indicate frequency and complexity, not time spent
in a block. JIT block metrics are currently available on x86-64 only.
Profile-only per-JIT block counters add overhead, especially on tight loops: use the profile to choose
hot paths, and compare actual performance with profiling disabled. Reports are written only on
normal exit; a process crash can leave an empty file.

Only the Qt frontend supports the following arguments:

- `-qlaunch`: Launch QLaunch.
- `-hlaunch`: Launch homebrew launcher `nx-hbloader`.
    - Requires a copy of Atmosphere to be extracted onto `sdmc`.
    - This is a shorthand for `<eden folder>/sdmc/atmosphere/hbl.nsp`.
- `-setup`: Launch setup applet.

`eden` (provided with `--room`), and `eden-room` supports the following options as well:

- `-n/--room-name`: The name of the room.
- `-d/--room-description`: The room description.
- `-s/--bind-address`: The bind address for the room.
- `-p/--port`: The port used for the room.
- `-m/--max-members`: The maximum number of players for this room.
- `-w/--password`: The password for the room.
- `-g/--preferred-game`: The preferred game for this room.
- `-i/--preferred-game-id`: The preferred game-id for this room.
- `-u/--username`: The username used for announce.
- `-t/--token`: The token used for announce.
- `-a/--web-api-url`: yuzu Web API url.
- `-b/--ban-list-file`: The file for storing the room ban list.
- `-l/--log-file`: The file for storing the room log.
- `-h/--help`: Display this help and exit.
- `-v/--version`: Output version information and exit.
