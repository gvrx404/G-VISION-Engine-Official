# Mesh import

Drop a Wavefront OBJ, GLB, glTF, GVM or GVC file onto Studio. Valid files are copied into `assets/meshes` without overwriting existing files. Open **Assets**, search by name and choose **Add** to place a mesh. Pyramid, Tetrahedron and CheckerPanel are bundled examples.

Use ASCII filenames with letters, numbers, underscores or hyphens and a lowercase `.obj`, `.glb`, `.gltf`, `.gvm` or `.gvc` extension. Scenes store a reference to the file in the mesh library.

OBJ supports positions, normals, UV coordinates, positive and negative indices, triangles and planar convex polygons. Missing normals are generated per face. The importer rejects invalid indices, degenerate faces and unsupported polygon shapes.

Static glTF import combines triangle primitives from the selected scene and applies node transforms. It preserves vertex color, base color, metallic and roughness, emissive, normal and occlusion maps, alpha modes, and double-sided state. Each material map keeps its selected UV set and `KHR_texture_transform` values. `KHR_materials_emissive_strength` feeds the HDR emissive value. PNG and JPEG images are supported; glTF sidecar buffers and images are embedded into the Studio library copy. Resource paths support ASCII letters, numbers, spaces, periods, hyphens and underscores. URI-encoded spaces are accepted. Use GLB for more complex paths or larger geometry. Texture sampler wrapping and filtering are retained, with GPU mip generation when requested. Sparse accessors are validated and supported. Static import rejects skinned nodes; use the animation import path for skinned primitives. Morph animation and animated non-joint ancestors remain unsupported.

Opaque and mask materials render in the opaque pass. Mask alpha also controls shadow casting. Blend materials render in back-to-front section order with depth writes disabled; intersecting transparent sections may sort imperfectly because ordering is per section. Environment lighting and reflections are available through the renderer's environment setup.

Use `gv-cook --mesh-cook` to create a versioned, checksummed `.gvm` asset, and `--mesh-reimport` to republish only when the source fingerprint changes or the cooked asset fails verification. Studio loads cooked meshes directly. The format has bounded counts, texture dimensions and file size.

The GPU renderer draws imported indexed triangles with lighting and shadows. Studio selection uses the mesh bounding box. With the native feature enabled, Play mode cooks imported meshes as static Jolt colliders. Cubes remain dynamic.

Select an object and use the Inspector's **Material** controls to edit its color and emission. Mesh objects can also override metallic and roughness factors; the metallic-roughness texture still multiplies those factors per pixel. These values are saved per object in GVSC12 scenes, alongside sun, point and spot light settings. Older scene versions remain readable. Material graphs and shared material assets remain pending.

## World Editor cells

Choose **Assets → New terrain** or drop a `.gvc` file saved in World Editor. Select a placed terrain cell and choose **Edit terrain** in the Inspector. The brush panel supports elevation, grass and stone paint, holes and blocks. Draft strokes have their own undo and redo.

**Save and apply** creates a new terrain asset and assigns it to the object. Save the scene to keep this reference. Studio scene undo can restore the previous asset assignment. Both terrain assets remain available in **Assets**.

In native Play mode, terrain supplies the static collision surface in place of the default floor. Choose the grid coordinates under **Route endpoints**, then **Bake route preview** to draw a route across the selected cell.
