# Building the native integrations

Use a stable Rust host toolchain, Git and a C++17 compiler. Windows needs the MSVC Desktop C++ workload and Windows SDK. On Ubuntu use build-essential; on macOS use Xcode command line tools. Jolt and Recast native builds do not need libclang. Effekseer still uses bindgen, so install clang and libclang-dev on Ubuntu or a libclang installation on macOS when building its native feature. Set LIBCLANG_PATH to the directory containing the shared library if discovery fails.

From the workspace root on a fresh checkout, fetch the source trees once. Skip any that already exist. The build scripts validate the exact HEAD commit. Use clean checkouts, since local source edits can change the build even at the same HEAD.

```sh
git clone --depth 1 --branch v1.6.0 https://github.com/recastnavigation/recastnavigation.git third_party/recastnavigation
git clone --filter=blob:none --sparse --depth 1 --branch v5.6.0 https://github.com/jrouwe/JoltPhysics.git third_party/JoltPhysics
git -C third_party/JoltPhysics sparse-checkout set Jolt
git clone --filter=blob:none --sparse --depth 1 --branch 1808 https://github.com/effekseer/Effekseer.git third_party/Effekseer
git -C third_party/Effekseer sparse-checkout set Dev/Cpp/Effekseer Examples/Resources
```

Alternatively point JOLT_SOURCE_DIR, EFFEKSEER_SOURCE_DIR and RECAST_SOURCE_DIR at absolute Git checkout paths. Effekseer tests read Examples/Resources/CullingSprite.efkefc from the checkout. Keep test data separate from game packaging.

Jolt and Recast build scripts check for the expected checkout layout before invoking Git, then report the path and expected pinned revision when setup is missing or mismatched. The native feature check will stop at this preflight until those source trees are available; the default workspace build does not require them.

The Windows optional libclang fallback for Effekseer was installed using `python -m pip install --target target/clang-sdk libclang==18.1.1`. Cargo clean removes that local fallback. Reinstall it or point LIBCLANG_PATH to another SDK after cleaning. Jolt's native shim uses handwritten Rust declarations and does not use this fallback.

| Library | Revision | License and use |
|---|---|---|
| [JoltPhysics](https://github.com/jrouwe/JoltPhysics/blob/e77f175595e64cb44218cc9d9d56fc365ad0e36a/LICENSE) | e77f175595e64cb44218cc9d9d56fc365ad0e36a | MIT. Retain copyright and permission notice. |
| [Recast](https://github.com/recastnavigation/recastnavigation/blob/6dc1667f580357e8a2154c28b7867bea7e8ad3a7/License.txt) | 6dc1667f580357e8a2154c28b7867bea7e8ad3a7 | zlib. Keep source notice, credit origin and mark source modifications. |
| [Effekseer](https://github.com/effekseer/Effekseer/tree/b5700082b49bc5f919610880dafddc90211a9a4e) | b5700082b49bc5f919610880dafddc90211a9a4e | MIT runtime. Retain copyright and permission notice. Check individual asset rights separately. |
| [Terrain3D](https://github.com/TokisanGames/Terrain3D/blob/main/doc/docs/system_architecture.md) | Design reference | [MIT](https://github.com/TokisanGames/Terrain3D). Region and clipmap concepts. No Godot code linked. |
| [godot_voxel](https://github.com/Zylann/godot_voxel/blob/master/LICENSE.md) | Design reference | MIT. Native Rust chunk data and block extraction use independent code. |

## Verification and limits

- `cargo test --locked -p gv-jolt --features native` checks gravity, a ray, single checkpoint restore and floor contact. `cargo build --locked -p gv-editor --bin gv-studio --features native --release` builds Studio with native navigation and physics. Jolt uses one worker, two layers and box shapes. Creating a body invalidates the checkpoint. Handles are world-local. No guarantee of cross-machine reproducibility.
- `cargo test -p gv-nav --features native` checks connected and disconnected paths. `cargo run -p gv-nav --features native --example bake` combines terrain and block geometry. Use counterclockwise triangles facing up. The bake covers one tile up to 1024 cells per side at 0.2 m. Crowd and TileCache compile but have no Rust interface.
- `cargo test -p gv-effekseer --features native` exercises a trusted effect and custom sprite extraction. `cargo test -p gv-render-wgpu --features effects --test render -- --ignored` submits that batch into the HDR graph. Sprites use radial billboards, world position, X scale and tint. Authored textures, ribbons, models and material graphs are unsupported.
- All shims compile locally with cc. Jolt's fixed C ABI is declared directly in Rust and kept in sync with its local header. Effekseer still generates bindings with bindgen. Recast has three handwritten C declarations. Keep opaque pointers confined to their owners. Upstream parsers and geometry builders expect trusted inputs. Review upstream notices and bundled dependencies before redistribution.

