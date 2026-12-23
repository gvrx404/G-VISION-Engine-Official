# Mesh import

Drop a Wavefront OBJ, GLB or glTF file onto Studio. Valid files are copied into `assets/meshes` without overwriting existing files. Open **Assets**, search by name and choose **Add** to place a mesh. Pyramid, Tetrahedron and CheckerPanel are bundled examples.

Use ASCII filenames with letters, numbers, underscores or hyphens and a lowercase `.obj`, `.glb` or `.gltf` extension. Scenes store a reference to the file in the mesh library.

OBJ supports positions, normals, UV coordinates, positive and negative indices, triangles and planar convex polygons. Missing normals are generated per face. The importer rejects invalid indices, degenerate faces and unsupported polygon shapes.

glTF import combines static triangle primitives from the default scene into one mesh. It applies node transforms and reads positions, normals, the first UV set, vertex RGB, material base color and embedded PNG or JPEG base-color textures. When you drop a glTF file, Studio bundles geometry buffers and PNG or JPEG base-color images from its folder and subfolders into the library copy. Resource paths support ASCII letters, numbers, spaces, periods, hyphens and underscores. URI-encoded spaces are accepted. Use GLB for more complex paths or larger geometry. Base-color textures follow the asset sampler’s wrapping and filtering settings. When the sampler requests it, Studio generates mipmaps on the GPU in linear color space. glTF `MASK` alpha uses the base-color texture, material factor and vertex alpha. Transparent texels are cut from the viewport and sun shadow map. `doubleSided` materials show back faces with flipped normals and cast two-sided shadows. glTF metallic and roughness factors use a direct-light GGX response, and metallic-roughness textures multiply those factors per texel. glTF emissive factors add authored linear light, and emissive textures scale that light per texel. Normal maps use their selected UV set and scale factor; occlusion maps use their selected UV set and strength on ambient lighting. Environment reflections remain pending. Alpha blending, skinning, morph targets and sparse accessors remain pending.

The GPU renderer draws imported indexed triangles with lighting and shadows. Studio selection uses the mesh bounding box. With the native feature enabled, Play mode cooks imported meshes as static Jolt colliders. Cubes remain dynamic.

Select an object and use the Inspector's **Material** controls to edit its color and emission. Mesh objects can also override metallic and roughness factors; the metallic-roughness texture still multiplies those factors per pixel. These values are saved per object in GVSC12 scenes, alongside sun, point and spot light settings. Older scene versions remain readable. Material graphs and shared material assets remain pending.

## World Editor cells

Choose **Assets → New terrain** or drop a `.gvc` file saved in World Editor. Select a placed terrain cell and choose **Edit terrain** in the Inspector. The brush panel supports elevation, grass and stone paint, holes and blocks. Draft strokes have their own undo and redo.

**Save and apply** creates a new terrain asset and assigns it to the object. Save the scene to keep this reference. Studio scene undo can restore the previous asset assignment. Both terrain assets remain available in **Assets**.

In native Play mode, terrain supplies the static collision surface in place of the default floor. Choose the grid coordinates under **Route endpoints**, then **Bake route preview** to draw a route across the selected cell.
