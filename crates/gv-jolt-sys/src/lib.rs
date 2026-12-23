#![cfg(feature = "native")]
// Only functions from the local C header are exposed. The safe owner lives in gv-jolt.
include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
