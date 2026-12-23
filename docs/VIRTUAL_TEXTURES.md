# Sparse terrain material pages

The CPU page cache records feedback, reserves missing pages and resolves
missing pages to resident ancestors. The root is pinned. Pages touched in
the current frame are protected from eviction.

The GPU virtual texture holds RGBA8 physical pages in a texture array and a
dense page table. The included WGSL helper samples the resident ancestor
using its corresponding UV coordinates. The GPU test checks both a loaded
page and a root fallback.

`sample_virtual_lod` blends adjacent virtual levels. `sample_virtual_grad`
accepts normalized UV gradients and derives the level from the virtual texture
resolution. Both levels resolve their own resident ancestors.

`VirtualFeedback` provides GPU counters and asynchronous readback. Include
`virtual_feedback.wgsl` after `virtual_texture.wgsl`, bind the feedback group
at group 1 and call `record_virtual_page` for requested UV and mip values.
Clear before recording, capture after the pass, submit, then call `map` and
poll on subsequent frames. The GPU test exercises fragment writes and readback.
Use a device with fragment writable storage for fragment feedback.
`record_virtual_lod` records both levels when the requested LOD is fractional.

Call `begin_frame`, apply feedback, then `reserve` with the desired load budget.
Supply page bytes to `finish` when ready, or pass `None` to release a failed
request. `stats` reports capacity, resident pages, pending loads and distinct
requests. A load can fail to acquire a slot while current-frame pages are pinned.

The caller supplies page data and integrates the helpers into material shaders.
Successful loads update changed page-table ranges. Guttered pages can be created
with `VirtualTexture::new_with_gutter` and `extract_page_with_gutter`.

Clear the mesh batch and disable indexed materials before calling
`ForwardRenderer::set_virtual_material`. The virtual texture modulates the mesh
base color in forward shading and shadow alpha testing. Use `TerrainBatch::set_virtual_uv`
to map a world region to normalized coordinates. Access the active cache through
`virtual_material_mut` for streaming. Forward mesh fragments record gradient-based
feedback automatically. The renderer clears and captures counters each frame and
polls completed readbacks at the next frame boundary. Reserve requests after a
frame ends, then upload them through `finish_virtual_page`. Feedback requires
fragment writable storage support.
For a synchronous loader, `stream_virtual_pages` reserves and uploads up to a
budget. Returning None releases a request. Invalid page data releases the
remaining reservations and returns an error. Use `finish_virtual_page` for
asynchronous loaders.
