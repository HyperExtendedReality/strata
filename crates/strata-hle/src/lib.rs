//! Strata High-Level Emulation (PE32+ loader analysis + `kernelx`/`d3d12_xs` bridge).

/// Looks a host export up once and caches it (0 if missing).
macro_rules! host_fn {
    ($dll:literal, $sym:literal) => {{
        static P: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *P.get_or_init(|| crate::loader::host_export($dll, $sym))
    }};
}

mod acp_channel;
pub mod alias;
pub mod alsa_sink;
pub mod audio;
pub mod avx2_emu;
pub mod bink;
pub mod bmi_emu;
pub mod bvh_builder;
pub mod callhook;
pub mod config;
pub mod console_list;
pub mod cores;
pub mod cpu_features;
pub mod cpu_topology;
pub mod crash;
pub mod d3d12_abi;
pub mod d3d12_rt;
pub mod d3d12_types;
pub mod d3d12x;
pub mod dsp;
pub mod dstorage;
pub mod dstorage_store;
pub mod dxc_heap;
pub mod envx;
pub mod files;
pub mod frame_capture;
pub mod gameinput;
pub mod gdk;
pub mod gdk_api;
pub mod gdk_async;
pub mod gdk_misc;
pub mod gdk_save;
pub mod gdk_services;
pub mod gdk_table;
pub mod glass_ssr;
pub mod hid_pad;
pub mod hooks;
pub mod implib;
pub mod indirect_guard;
pub mod input;
pub mod kernelx_compat;
pub mod keyboard_events;
pub mod lazy_io;
pub mod linux_input;
pub mod linux_loader;
pub mod live_stall;
pub mod load_hold;
pub mod loader;
pub mod lua_mods;
pub mod memdiag;
pub mod mfplat;
pub mod minidump;
pub mod native_mouse;
pub mod netoff;
pub mod optimizer;
#[cfg(windows)]
pub mod opus_host;
pub mod os_thunks;
pub mod patch;
pub mod pe;
pub mod pipeline_cache;
mod pipeline_warm;
pub mod profile;
pub mod runtime;
pub mod services;
pub mod sse4a;
pub mod stacks;
pub mod stubs;
#[doc(hidden)]
pub mod testpe;
pub mod threads;
pub mod thunks;
pub mod title;
pub mod title_hooks;
pub mod title_window;
pub mod tls;
pub mod upscaler;
pub mod veh;
pub mod vfs;
pub mod wait_handles;
pub mod watchpoint;
pub mod wgs;
pub mod xapo;
pub mod xasync;
pub mod xcurl;
mod xdsp;
pub mod xg;
pub mod xgameruntime;
pub mod xmem_breakdown;
pub mod xmem_phys;
pub mod xmem_query;
pub mod xmem_reserve;
pub mod xmem_soft;
