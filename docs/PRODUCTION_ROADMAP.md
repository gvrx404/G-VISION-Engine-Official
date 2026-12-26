# G-VISION subsystem inventory

See the [production plan](ENGINE_INTEGRATION.md) for the active release sequence. This detailed inventory is separate from the public integration score.
Prototype milestones are tracked separately in [the milestone manifest](../tools/progress/milestones.json).
Statuses are reviewed manually in [backlog.txt](../tools/progress/backlog.txt). A checked box requires implementation and verification.

## Animation / Characters

- [ ] Character rig profiles
- [ ] Character retarget preview
- [ ] Character motion matching database
- [ ] Motion matching feature extraction
- [ ] Motion matching search
- [ ] Motion matching debug view
- [ ] Character locomotion states
- [ ] Character acceleration model
- [ ] Character turn in place
- [ ] Character slope alignment
- [ ] Character footstep events
- [ ] Character hand placement
- [ ] Character aim offsets
- [ ] Character ragdoll activation
- [ ] Character ragdoll recovery
- [ ] Character collision animation sync
- [ ] Character facial blend shapes
- [ ] Character facial animation tracks
- [ ] Character pose libraries
- [ ] Character animation budgeting
- [ ] Character animation replication
- [ ] Character animation replay tests
- [ ] Character crowd animation tests
- [ ] Character animation benchmarks

## Animation / Runtime

- [ ] Animation clip format
- [ ] Keyframe interpolation
- [ ] Quaternion interpolation
- [ ] Clip event tracks
- [ ] Clip playback controls
- [ ] Blend tree evaluation
- [ ] Blend space sampling
- [ ] State machine transitions
- [ ] Transition interruption
- [ ] Animation layer masks
- [ ] Additive animation
- [ ] Root motion extraction
- [ ] Root motion application
- [ ] Animation montage sequencing
- [ ] Foot planting constraints
- [ ] Two bone IK
- [ ] Look at constraints
- [ ] Pose driven correctives
- [ ] Animation graph debugging
- [ ] Animation timeline editing
- [ ] Clip compression
- [ ] Animation tick budgeting
- [ ] Animation replay tests
- [ ] Animation asset cooking
- [ ] Animation streaming

## Animation / Skeletons

- [ ] Skeleton asset schema
- [ ] Joint hierarchy validation
- [ ] Bind pose import
- [ ] Inverse bind matrices
- [ ] Joint naming rules
- [ ] Skeleton retarget maps
- [ ] Pose buffer allocation
- [ ] Local pose evaluation
- [ ] World pose evaluation
- [ ] Dual quaternion skinning
- [ ] Linear blend skinning
- [ ] Skinning bounds updates
- [ ] Joint attachment sockets
- [ ] Skeleton debug drawing
- [ ] Bone limit diagnostics
- [ ] Skeleton LOD reduction
- [ ] Joint transform compression
- [ ] Pose cache invalidation
- [ ] Skeleton asset versioning
- [ ] Skeleton import tests
- [ ] Skinning GPU tests
- [ ] Skeleton memory profiling
- [ ] Skeleton preview editor
- [ ] Skeleton hot reload
- [ ] Skeleton compatibility reports

## Assets / Import pipeline

- [ ] Asset identity registry
- [x] Fallible asset registry staging
- [ ] Asset source metadata
- [ ] Importer plugin interface
- [x] Static GLB and embedded glTF import
- [x] glTF external buffer import
- [x] Fallible glTF dependency path staging
- [x] Fallible bounded glTF source reads
- [x] Fallible skinned primitive listing
- [x] Fallible motion database frame staging
- [ ] glTF animation import
- [ ] Texture format import (in progress)
- [x] External glTF base-color image packaging
- [ ] Audio source import
- [ ] Material source import (in progress)
- [ ] Skeleton source import
- [x] Bounded dependency manifest serialization
- [ ] Import dependency graph
- [x] Import settings persistence
- [x] Deterministic import hashes
- [x] Fallible deterministic sidecar fingerprint staging
- [ ] Incremental reimport (in progress)
- [ ] Import job cancellation
- [ ] Import diagnostics (in progress)
- [ ] Import preview thumbnails
- [ ] Asset rename tracking
- [ ] Asset move tracking
- [ ] Broken reference detection
- [ ] Import artifact cache
- [ ] Import version migration
- [ ] External source validation
- [ ] Import regression fixtures
- [ ] Import performance tests
- [ ] Import batch processing
- [x] Versioned static mesh cooking
- [x] Exact checked cooked mesh size preflight
- [x] Checksummed cooked mesh verification
- [x] Cooked mesh loading in Studio
- [x] Deterministic and fallible incremental static mesh publication ledger

## Assets / Runtime

- [ ] Asset handle generations
- [x] Async asset requests
- [x] Asset request cancellation
- [ ] Asset dependency loading (in progress)
- [x] Fallible async dependency batch staging
- [ ] Asset reference counting
- [ ] Asset unload scheduling
- [ ] Asset memory budgets (in progress)
- [x] Fallible cache batch and LRU eviction staging
- [x] Single-allocation dependency root acquisition
- [x] Fallible staged asset change scans
- [x] Asset cache LRU eviction and budget trim benchmark
- [x] Budget-aware hot reload admission
- [x] Asset priority queues
- [x] Pack index validation
- [x] Pack compression
- [ ] Pack encryption integration
- [ ] Pack incremental updates
- [ ] Asset version negotiation
- [ ] Asset hot reload
- [ ] Hot reload dependency propagation (in progress)
- [ ] Asset reload rollback (in progress)
- [ ] Missing asset fallback
- [ ] Asset load diagnostics
- [ ] Asset IO profiling
- [x] Asset cache eviction
- [ ] Asset platform variants
- [ ] Asset lifetime tests
- [x] Pack corruption tests
- [x] Asset streaming tests
- [x] Asset load benchmarks

## Assets / Virtual textures

- [ ] Virtual texture asset format
- [ ] Virtual texture page indexing
- [ ] Virtual texture page tables
- [ ] Virtual texture feedback
- [ ] Virtual texture tile requests
- [ ] Virtual texture tile decoding
- [ ] Virtual texture tile upload
- [ ] Virtual texture physical cache
- [ ] Virtual texture eviction
- [ ] Virtual texture mip fallback
- [ ] Virtual texture border filtering
- [ ] Virtual texture anisotropy handling
- [ ] Virtual texture streaming budgets
- [ ] Virtual texture request priority
- [ ] Virtual texture preload hints
- [ ] Virtual texture scene integration
- [ ] Virtual texture editor preview
- [ ] Virtual texture asset cooking
- [ ] Virtual texture cache persistence
- [ ] Virtual texture residency metrics
- [ ] Virtual texture debug overlays
- [ ] Virtual texture corruption tests
- [ ] Virtual texture visual tests
- [ ] Virtual texture performance tests

## Audio / Runtime

- [ ] Audio device initialization
- [ ] Device hot swap
- [ ] Audio sample decoding
- [ ] Streaming audio buffers
- [ ] Voice allocation
- [ ] Voice priority rules
- [ ] Voice virtualization
- [ ] Spatial audio panning
- [ ] Distance attenuation
- [ ] Doppler processing
- [ ] Audio bus graph
- [ ] Bus gain automation
- [ ] Audio effects chain
- [ ] Low pass filtering
- [ ] Reverb zones
- [ ] Occlusion query integration
- [ ] Audio event scheduling
- [ ] Audio event assets
- [ ] Music transition controls
- [ ] Dialogue playback
- [ ] Audio latency metrics
- [ ] Audio underrun recovery
- [ ] Audio scene integration
- [ ] Audio runtime tests
- [ ] Audio performance benchmarks

## Effects / Cinematics

- [ ] Sequence asset format
- [ ] Sequence timeline editor
- [ ] Camera track evaluation
- [ ] Camera cuts
- [ ] Camera easing curves
- [ ] Transform tracks
- [ ] Animation tracks
- [ ] Audio cue tracks
- [ ] Event tracks
- [ ] Visibility tracks
- [ ] Material parameter tracks
- [ ] Sequence nesting
- [ ] Sequence bindings
- [ ] Sequence preview playback
- [ ] Sequence scrubbing
- [ ] Frame accurate stepping
- [ ] Sequence looping
- [ ] Sequence pause controls
- [ ] Camera shake presets
- [ ] Camera rail tools
- [ ] Depth of field tracks
- [ ] Sequence render capture
- [ ] Sequence asset validation
- [ ] Sequence playback tests
- [ ] Sequence packaging

## Effects / Particles

- [ ] Particle emitter assets
- [ ] Particle spawn shapes
- [ ] Particle lifetime curves
- [ ] Particle color curves
- [ ] Particle size curves
- [ ] Particle velocity curves
- [ ] Particle force fields
- [ ] Particle collision events
- [ ] Particle ribbon rendering
- [ ] Particle mesh rendering
- [ ] Particle texture atlases
- [ ] Particle material support
- [ ] GPU particle simulation
- [ ] Particle bounds updates
- [ ] Particle visibility culling
- [ ] Particle LOD controls
- [ ] Particle pooling
- [ ] Particle event callbacks
- [ ] Effect timeline editing
- [ ] Effect preview controls
- [ ] Effect asset import
- [ ] Effect hot reload
- [ ] Particle deterministic tests
- [ ] Particle overdraw profiling
- [ ] Particle performance budgets

## Gameplay / AI

- [ ] Behavior tree schema
- [ ] Behavior tree editor
- [ ] Behavior tree runtime
- [ ] Blackboard storage
- [ ] Blackboard type checking
- [ ] AI perception events
- [ ] Vision cone queries
- [ ] Hearing event queries
- [ ] Perception memory expiry
- [ ] Utility scoring
- [ ] Decision scheduling
- [ ] AI state debugging
- [ ] Squad membership
- [ ] Squad target sharing
- [ ] Tactical position queries
- [ ] Cover point generation
- [ ] Cover scoring
- [ ] Patrol route editing
- [ ] Threat evaluation
- [ ] AI animation integration
- [ ] AI navigation integration
- [ ] AI update budgets
- [ ] AI replay diagnostics
- [ ] AI behavior tests
- [ ] AI population benchmarks

## Gameplay / Camera

- [ ] Camera component schema
- [ ] Camera priority selection (in progress)
- [ ] Camera blend curves (in progress)
- [ ] Camera orbit controller (in progress)
- [ ] Camera first person controller
- [ ] Camera third person controller
- [ ] Camera obstruction queries (in progress)
- [ ] Camera collision smoothing (in progress)
- [ ] Camera lag controls (in progress)
- [ ] Camera look constraints
- [ ] Camera focus targets
- [ ] Camera tracking rails (in progress)
- [ ] Camera shake events (in progress)
- [ ] Camera shake attenuation (in progress)
- [ ] Camera field of view animation
- [ ] Camera projection modes (in progress)
- [ ] Camera viewport scaling
- [ ] Camera split screen layout
- [ ] Camera spectator mode
- [ ] Camera cinematic handoff
- [ ] Camera replay integration
- [ ] Camera editor preview
- [ ] Camera accessibility settings
- [ ] Camera controller tests

## Gameplay / Entity framework

- [ ] Entity generation identifiers
- [ ] Component lifecycle hooks
- [ ] Deferred entity commands
- [ ] Entity parent relationships
- [ ] Transform propagation
- [ ] Entity prefab schema
- [ ] Prefab overrides
- [ ] Prefab nesting
- [ ] Prefab reference validation
- [ ] Component reflection
- [ ] Component serialization
- [ ] Entity tags
- [ ] Entity query filters
- [ ] System scheduling dependencies
- [ ] System access validation
- [ ] Parallel system execution
- [ ] Entity change detection
- [ ] Entity event queues
- [ ] Runtime entity spawning
- [ ] Entity pooling
- [ ] Entity persistence
- [ ] Scene entity migration
- [ ] Entity inspection tools
- [ ] ECS benchmarks
- [ ] ECS compatibility tests

## Gameplay / Interaction

- [ ] Input action definitions
- [ ] Input mapping contexts
- [ ] Keyboard binding UI
- [ ] Gamepad input support
- [ ] Gamepad vibration
- [ ] Device disconnect handling
- [ ] Input rebinding
- [ ] Input recording
- [ ] Input replay
- [ ] Interaction query system
- [ ] Interaction prompt data
- [ ] Inventory item definitions
- [ ] Inventory stack rules
- [ ] Inventory transactions
- [ ] Equipment slots
- [ ] Ability cooldowns
- [ ] Ability resource costs
- [ ] Ability cancellation
- [ ] Gameplay event routing
- [ ] Gameplay tags
- [ ] Quest state storage
- [ ] Dialogue choice state
- [ ] Gameplay save schema
- [ ] Save migration tests
- [ ] Gameplay scripting hooks

## Localization / Content

- [ ] Locale identifier schema
- [ ] Translation string tables
- [ ] String extraction tool
- [ ] Translation import
- [ ] Translation export
- [ ] Plural rules
- [ ] Gender variants
- [ ] Number formatting
- [ ] Date formatting
- [ ] Right to left layout
- [ ] Font fallback chains
- [ ] Unicode normalization
- [ ] Language switching
- [ ] Localized audio selection
- [ ] Localized texture selection
- [ ] Missing translation reporting
- [ ] Text overflow detection
- [ ] Pseudolocalization
- [ ] Translation context metadata
- [ ] Translation version tracking
- [ ] Locale asset streaming
- [ ] Locale save settings
- [ ] Localization build checks
- [ ] Localization UI tests
- [ ] Localization documentation

## Networking / Replication

- [ ] Replicated component schema
- [ ] Network entity identifiers
- [ ] Spawn replication
- [ ] Despawn replication
- [ ] Property change tracking
- [ ] Delta snapshots
- [ ] Snapshot compression
- [ ] Relevancy filtering
- [ ] Interest management
- [ ] Replication priorities
- [ ] Bandwidth budgets
- [ ] Client interpolation
- [ ] Client prediction
- [ ] Server reconciliation
- [ ] Rollback history
- [ ] Rollback reconciliation
- [ ] Ownership transfer
- [ ] Remote event validation
- [ ] Replicated prefab resolution
- [ ] Late join snapshots
- [ ] World state resync
- [ ] Replication diagnostics
- [ ] Multiplayer replay capture
- [ ] Replication loss tests
- [ ] Replication scale tests

## Networking / Transport

- [ ] Connection handshake
- [ ] Session authentication
- [ ] Packet sequence numbers
- [ ] Packet acknowledgement windows
- [ ] Reliable message channels
- [ ] Unreliable message channels
- [ ] Packet fragmentation
- [ ] Packet reassembly limits
- [ ] Congestion adaptation
- [ ] Connection timeouts
- [ ] Heartbeat scheduling
- [ ] Packet size negotiation
- [ ] Transport encryption integration
- [ ] Replay attack protection
- [ ] Rate limiting
- [ ] Connection abuse controls
- [ ] Network clock synchronization
- [ ] Latency estimation
- [ ] Packet loss simulation
- [ ] Jitter simulation
- [ ] Transport metrics
- [ ] Transport fuzz tests
- [ ] Disconnect recovery
- [ ] Transport platform tests
- [ ] Transport load benchmarks

## Performance / Jobs

- [ ] Worker pool sizing
- [ ] Job dependency handles
- [ ] Job cancellation
- [ ] Job priorities
- [ ] Work stealing
- [ ] Job local arenas
- [ ] Job completion callbacks
- [ ] Main thread dispatch
- [ ] Blocking IO isolation
- [ ] Job deadline tracking
- [ ] Job exception reporting
- [ ] Job queue saturation tests
- [ ] Job shutdown draining
- [ ] Job lifetime validation
- [ ] Job tracing
- [ ] Parallel mesh cooking
- [ ] Parallel terrain rebuild
- [ ] Parallel navigation baking
- [ ] Parallel asset decoding
- [ ] Job deterministic tests
- [ ] Job contention benchmarks
- [ ] Worker affinity experiments
- [ ] Job memory budgeting
- [ ] Job starvation detection
- [ ] Job API documentation

## Performance / Memory

- [ ] Allocator interface contracts
- [ ] Frame allocator implementation
- [ ] Linear allocator reset
- [ ] Pool allocator implementation
- [ ] Memory arena ownership
- [ ] Memory category tagging
- [ ] Memory peak tracking
- [ ] Memory budget enforcement
- [ ] Memory budget alerts
- [ ] Memory fragmentation metrics
- [ ] Memory allocation sampling
- [ ] Memory allocation call stacks
- [ ] Memory leak detection tests
- [ ] Memory lifetime visualization
- [ ] GPU allocation accounting
- [x] Frame-graph attachment pool byte telemetry
- [x] Format-derived frame attachment budget estimates
- [ ] Audio allocation accounting
- [ ] Streaming allocation accounting
- [ ] Physics allocation accounting
- [ ] Memory snapshot export
- [ ] Memory snapshot comparison tests
- [ ] Memory pressure callbacks
- [ ] Memory low budget profiles
- [ ] Memory stress fixtures
- [ ] Memory regression thresholds

## Performance / Profiling

- [ ] CPU frame markers
- [ ] CPU sampling integration
- [ ] Thread timeline view
- [ ] GPU timeline view
- [ ] Allocation tracking
- [ ] Memory snapshot capture
- [ ] Memory snapshot comparison
- [ ] Asset load timeline
- [ ] IO throughput metrics
- [ ] Render draw statistics
- [ ] Render triangle statistics
- [ ] Physics step timing
- [ ] Navigation bake timing
- [ ] Network bandwidth metrics
- [ ] ECS system timing
- [ ] Job queue depth metrics
- [ ] Frame pacing analysis
- [ ] Hitch detection
- [ ] Performance capture export
- [ ] Capture import tooling
- [ ] Benchmark harness
- [ ] Benchmark baseline storage
- [ ] Regression thresholds
- [ ] Hardware benchmark profiles
- [ ] Performance report generation

## Platform / Accessibility

- [ ] Text size settings
- [ ] UI contrast settings
- [ ] Color vision presets
- [ ] Color independent markers
- [ ] Screen reader integration
- [ ] Focus indicator styling
- [ ] Input hold alternatives
- [ ] Input toggle alternatives
- [ ] Input sensitivity settings
- [ ] Camera motion reduction
- [ ] Camera shake controls
- [ ] Flash intensity controls
- [ ] Subtitle size settings
- [ ] Subtitle background settings
- [ ] Subtitle speaker labels
- [ ] Audio visual indicators
- [ ] Controller remapping accessibility
- [ ] One handed input presets
- [ ] Timing adjustment options
- [ ] Difficulty configuration
- [ ] Accessibility settings persistence
- [ ] Accessibility UI tests
- [ ] Accessibility playtest checklist
- [ ] Accessibility documentation

## Platform / Input and windowing

- [ ] Window mode switching
- [ ] Multi window lifecycle
- [ ] DPI scaling
- [ ] Display enumeration
- [ ] Monitor selection
- [ ] Refresh rate selection
- [ ] Cursor confinement
- [ ] Raw mouse input
- [ ] Keyboard layout mapping
- [ ] Clipboard integration
- [ ] File dialog integration
- [ ] Drag drop files
- [ ] Gamepad hotplug
- [ ] Gamepad device mapping
- [ ] Touch input mapping
- [ ] Window focus handling
- [ ] Suspend resume handling
- [ ] Platform clock precision
- [ ] Platform filesystem paths
- [ ] User settings paths
- [ ] Platform clipboard tests
- [ ] Window resize tests
- [ ] Input latency tests
- [ ] Platform startup diagnostics
- [ ] Platform compatibility matrix

## Platform / Runtime services

- [ ] Application lifecycle events
- [ ] Runtime configuration schema
- [ ] Configuration overrides
- [ ] Console variable registry
- [ ] Console command registration
- [ ] Log severity filters
- [ ] Structured log fields
- [ ] Log file rotation
- [ ] Runtime crash reports
- [ ] Crash dump collection
- [ ] Symbol file management
- [ ] Runtime feature flags
- [ ] Environment diagnostics
- [ ] CPU capability detection
- [ ] Thread affinity options
- [ ] Memory allocator hooks
- [ ] Memory allocation tags
- [ ] Memory leak reporting
- [ ] Time source abstraction
- [ ] Deterministic clock tests
- [ ] Runtime service discovery
- [ ] Service shutdown ordering
- [ ] Runtime startup profiling
- [ ] Runtime integration tests
- [ ] Runtime error taxonomy

## Production / Collaboration

- [ ] Project workspace metadata
- [ ] Scene change sets
- [ ] Object change identifiers
- [ ] Change set serialization
- [ ] Change set validation
- [ ] Collaborative session lifecycle
- [ ] Collaborative participant presence
- [ ] Collaborative selection sharing
- [ ] Collaborative camera sharing
- [ ] Collaborative object locks
- [ ] Collaborative lock expiry
- [ ] Collaborative conflict detection
- [ ] Collaborative conflict resolution
- [ ] Collaborative undo semantics
- [ ] Collaborative asset revisions
- [ ] Collaborative scene revisions
- [ ] Collaborative reconnect flow
- [ ] Collaborative offline edits
- [ ] Collaborative permission model
- [ ] Collaborative audit history
- [ ] Collaborative session replay
- [ ] Collaborative integration tests
- [ ] Collaborative latency tests
- [ ] Collaborative recovery tests

## Production / Packaging

- [ ] Game project descriptor (in progress)
- [ ] Project creation template (in progress)
- [ ] Project settings editor
- [ ] Build target definitions
- [ ] Debug build packaging
- [ ] Release build packaging (in progress)
- [ ] Asset bundle packaging
- [ ] Platform asset cooking
- [ ] Build dependency tracking
- [ ] Incremental build cache
- [x] Build manifest generation
- [ ] Build version stamping
- [ ] Executable icon embedding
- [ ] Runtime config packaging
- [ ] Packaging failure diagnostics
- [x] Package verification
- [ ] Installation layout validation
- [ ] Portable distribution testing (in progress)
- [ ] Dedicated server packaging
- [ ] Patch package creation
- [ ] Patch rollback testing
- [ ] Release artifact signing
- [x] Release checksums
- [ ] Release notes generation
- [ ] Release smoke tests (in progress)

## Production / Plugins

- [ ] Plugin manifest format
- [ ] Plugin version constraints
- [ ] Plugin dependency resolution
- [ ] Plugin load lifecycle
- [ ] Plugin unload lifecycle
- [ ] Plugin service registration
- [ ] Plugin asset types
- [ ] Plugin editor extensions
- [ ] Plugin runtime extensions
- [ ] Plugin build features
- [ ] Plugin configuration
- [ ] Plugin discovery paths
- [ ] Plugin compatibility checks
- [ ] Plugin error isolation
- [ ] Plugin diagnostics
- [ ] Plugin template project
- [ ] Plugin sample renderer
- [ ] Plugin sample gameplay
- [ ] Plugin sample importer
- [ ] Plugin dependency tests
- [ ] Plugin startup benchmarks
- [ ] Plugin packaging
- [ ] Plugin enable settings
- [ ] Plugin API stability tests
- [ ] Plugin development guide

## Production / Quality

- [ ] Unit test inventory (in progress)
- [ ] Integration test inventory (in progress)
- [ ] GPU image regression suite
- [ ] Deterministic simulation suite (in progress)
- [ ] Scene loading regression suite
- [ ] Asset corruption fixtures
- [ ] Import fuzz testing
- [ ] Serialization fuzz testing
- [ ] Network parser fuzz testing
- [ ] Memory sanitizer builds
- [ ] Address sanitizer builds
- [ ] Undefined behavior sanitizer builds
- [ ] Thread sanitizer evaluation
- [ ] Long running soak tests
- [ ] Resource leak tests
- [x] Platform CI matrix
- [ ] Native dependency CI
- [x] Headless CI mode
- [ ] GPU hardware CI
- [ ] Test result aggregation
- [ ] Test coverage reporting
- [ ] Regression triage process
- [ ] Release acceptance checklist
- [ ] Known issues register
- [ ] Quality gate documentation

## Production / Shipping

- [ ] Project sample scene
- [ ] Sample asset provenance
- [ ] Sample gameplay objective
- [ ] Sample performance baseline
- [ ] Sample save support
- [ ] Sample menu flow
- [ ] Sample controller support
- [ ] Sample audio mix
- [ ] Sample lighting pass
- [ ] Sample accessibility options
- [ ] Sample localization pass
- [ ] Sample crash diagnostics
- [ ] Sample build automation
- [ ] Sample installation test
- [ ] Sample first run test
- [ ] Sample clean machine test
- [ ] Sample low memory test
- [ ] Sample shader warmup
- [ ] Sample loading screen
- [ ] Sample quality presets
- [ ] Sample release checklist
- [ ] Sample known issues
- [ ] Sample playtest report
- [ ] Sample release archive
- [ ] Sample post release review

## Production / Tooling and docs

- [ ] Public API documentation
- [ ] Engine architecture guide (in progress)
- [ ] Getting started tutorial
- [ ] Scene editing tutorial
- [ ] Asset import tutorial
- [ ] Gameplay programming tutorial
- [ ] Networking tutorial
- [ ] Plugin authoring guide
- [ ] Build troubleshooting guide
- [ ] Platform setup guide
- [ ] Engine glossary
- [ ] Example project catalog
- [ ] API compatibility policy
- [ ] Deprecation policy
- [ ] Migration guide
- [ ] Release changelog
- [x] Contribution guide updates
- [ ] Code review checklist
- [ ] Issue templates
- [ ] Feature request template
- [ ] Bug report template
- [ ] Roadmap ownership
- [ ] Dependency license inventory
- [ ] Third party notices
- [x] Security reporting policy

## Rendering / Frame graph

- [ ] Graph resource declarations
- [ ] Pass dependency validation
- [ ] Cycle detection
- [ ] Topological scheduling
- [ ] Resource barrier planning
- [ ] Pass culling
- [ ] Transient texture pooling
- [ ] Attachment load store selection
- [ ] Async compute capability checks
- [ ] Graph debug visualization
- [ ] Pass execution timing
- [ ] Imported texture ownership
- [ ] External buffer lifetime rules
- [ ] Graph recompilation triggers
- [ ] Dynamic resolution graph tests
- [ ] Subresource dependency tracking
- [ ] Mip level hazard validation
- [ ] Layered texture hazards
- [ ] Graph serialization for debugging
- [ ] Render pass merging
- [ ] Queue ownership tracking
- [ ] Frame graph unit tests
- [ ] Graph stress benchmark
- [ ] Graph error reporting
- [ ] Graph extension API

## Rendering / GPU infrastructure

- [x] Adapter capability discovery
- [ ] Device loss recovery
- [ ] Swapchain recreation
- [ ] GPU timestamp queries (Studio opaque-to-tonemap and water-pass display) (in progress)
- [ ] GPU memory budgeting (renderer cap guards screen targets, mesh-buffer replacement, GPU culling, water, sky panoramas/atmosphere, environment, reflection-probe, indexed/virtual-material, streamed mesh texture, and clustered-light/cascade/point-shadow replacement and frame foliage admission; remaining cache paths need coverage) (in progress)
- [ ] Resource lifetime tracking
- [ ] Transient resource aliasing
- [ ] Upload ring buffers
- [ ] Readback scheduling (in progress)
- [x] Asynchronous Studio viewport readback
- [ ] Pipeline cache persistence
- [ ] Shader module caching
- [ ] GPU validation labels
- [ ] Bind group caching
- [ ] Indirect draw buffers
- [ ] Multi draw submission
- [ ] GPU feature fallback tests
- [ ] HDR display negotiation
- [ ] Presentation latency controls
- [ ] Render resolution scaling
- [ ] GPU crash diagnostics
- [ ] Resource residency telemetry
- [ ] Frame capture markers
- [ ] GPU memory leak tests
- [ ] Multi adapter capability report
- [ ] Headless render backend
- [x] Direct GPU texture sharing

## Rendering / Geometry

- [x] Indexed mesh buffers
- [ ] Vertex layout registry
- [x] glTF material base color and vertex RGB
- [ ] Mesh section rendering
- [ ] Tangent generation
- [ ] Mesh normal validation
- [ ] Mesh bounds generation
- [ ] Frustum culling (in progress)
- [x] Streamed mesh camera range culling
- [x] Bounded background streamed mesh decoding
- [x] Budget completed streamed mesh decode staging bytes
- [x] Budget streamed mesh geometry and mip-aware texture residency per sync
- [x] Budgeted streamed mesh GPU uploads
- [x] Cooperative source and cooked mesh decode and validation cancellation
- [x] Preallocated streamed scene batch buffers
- [x] Revision-gated unchanged partition scene sync
- [x] Revision-gated unchanged terrain scene sync
- [x] Streamed mesh CPU cache memory telemetry
- [x] Budgeted decoded mesh CPU cache residency
- [x] Streamed mesh cache eviction telemetry
- [x] Streamed mesh geometry GPU buffer byte telemetry
- [x] Track cached streamed mesh GPU texture residency
- [x] LRU budget for cached streamed GPU texture residency
- [x] Benchmark configuration and reporting for streamed texture cache budget
- [x] Bound and reuse streamed scene instance scratch allocation
- [x] Avoid streamed scene active asset name copies
- [x] Track retained streamed asset-name cache memory
- [x] Batch LRU victim selection for scene CPU caches
- [x] LRU eviction counters for all scene CPU caches
- [x] Aggregate partition scene CPU memory snapshot
- [x] Opaque mesh section frustum culling
- [x] Sun shadow mesh section frustum culling
- [x] Rotated box instance camera culling
- [x] Sun shadow box instance culling
- [x] Studio box visibility counters
- [x] Reuse box culling results for unchanged transforms
- [x] Cache static sun shadow maps
- [x] Cache mesh section visibility masks
- [x] Studio mesh visibility counters
- [ ] Hierarchical depth occlusion
- [ ] GPU visibility buffers
- [ ] Mesh LOD selection
- [ ] LOD transition dithering
- [ ] Meshlet construction
- [ ] Meshlet visibility tests
- [ ] Skinned vertex buffers
- [ ] Morph target buffers
- [ ] Instanced mesh picking
- [ ] Negative scale winding
- [x] glTF double-sided geometry in color and shadow passes
- [ ] Large index buffer support
- [ ] Mesh compression
- [ ] Streaming mesh sections
- [ ] Procedural mesh updates
- [ ] Geometry batching benchmarks
- [ ] Geometry debug overlays
- [x] Mesh import validation
- [x] Linear-time cooked texture deduplication and validation

## Rendering / Lighting

- [ ] Directional light controls (in progress)
- [ ] Point light support (in progress)
- [x] Single unshadowed point light
- [ ] Spot light support (in progress)
- [x] Single unshadowed spot light
- [x] Renderer ambient intensity control
- [x] Studio ambient intensity editing and persistence
- [x] Sun shadow bias editing and persistence
- [x] Sun shadow filter radius editing and persistence
- [ ] Area light approximation
- [ ] Clustered light assignment (in progress)
- [ ] Light culling validation (in progress)
- [ ] Cascaded shadow maps (in progress)
- [ ] Shadow cascade blending (in progress)
- [ ] Shadow bias controls
- [ ] Soft shadow filtering
- [ ] Local light shadows
- [ ] Shadow atlas allocation (in progress)
- [ ] Shadow cache invalidation
- [ ] Contact shadow approximation
- [ ] Environment map import
- [ ] Diffuse irradiance convolution
- [ ] Specular environment filtering
- [ ] Image based lighting
- [ ] Reflection probe volumes
- [ ] Probe blending
- [ ] Exposure adaptation (in progress)
- [x] Manual exposure compensation
- [x] Filmic Reinhard and linear tone mapping
- [x] Studio tone mapping selection
- [x] Studio exposure editing and persistence
- [ ] Light unit calibration
- [ ] Light baking workflow
- [ ] Lighting debug views
- [ ] Lighting performance tests

## Rendering / Materials

- [ ] Physically based surface model (in progress)
- [x] glTF metallic and roughness factors
- [x] Embedded glTF base-color textures
- [x] Fallible glTF texture cache growth
- [x] GPU base-color mipmap generation
- [x] Metallic roughness textures
- [x] Normal map decoding
- [x] Ambient occlusion inputs
- [x] Emissive material inputs
- [x] glTF emissive factor
- [ ] Material parameter blocks
- [ ] Material instance editing (in progress)
- [x] Per-object metallic roughness override
- [ ] Shader permutation keys
- [ ] Material graph schema
- [ ] Material graph validation
- [ ] Material graph compilation
- [ ] Texture coordinate transforms
- [ ] Triplanar sampling
- [ ] Layered surface blending
- [ ] Clear coat shading
- [ ] Subsurface shading
- [ ] Transmission shading
- [ ] Anisotropic shading
- [ ] Decal material projection
- [x] glTF alpha mask materials in color and shadow passes
- [ ] Transparent material sorting
- [ ] Material preview spheres
- [ ] Material asset migration
- [ ] Material compile diagnostics
- [ ] Material regression images

## Rendering / Post processing

- [ ] Linear color pipeline tests
- [ ] Filmic tone mapping controls
- [ ] Color grading LUT import
- [ ] White balance controls
- [ ] Bloom downsampling
- [ ] Bloom compositing
- [ ] Temporal anti aliasing
- [ ] Motion vector generation
- [ ] History rejection masks
- [ ] Camera jitter sequence
- [ ] Spatial upscaling
- [ ] Temporal upscaling integration
- [ ] Depth of field
- [ ] Motion blur
- [ ] Ambient occlusion
- [ ] Screen space reflections
- [ ] Screen space fog
- [ ] Volumetric fog integration
- [ ] Chromatic aberration controls
- [ ] Film grain controls
- [ ] Lens vignette controls
- [ ] Post effect ordering
- [ ] Exposure histogram
- [ ] Image comparison tests
- [ ] Post processing presets

## Rendering / Temporal systems

- [ ] Temporal sample history
- [ ] History disocclusion masks
- [ ] Velocity dilation
- [ ] Reactive material masks
- [ ] Camera cut detection
- [ ] History resolution changes
- [ ] Temporal reconstruction quality tests
- [ ] Dynamic resolution controller
- [ ] Upscaler interface
- [ ] Upscaler fallback rendering
- [ ] Temporal transparency handling
- [ ] Temporal particle stability
- [ ] Temporal foliage stability
- [ ] Temporal shadow stability
- [ ] Temporal debug overlays
- [ ] Temporal ghosting tests
- [ ] Temporal edge stability tests
- [ ] History memory budgets
- [ ] Frame interpolation evaluation
- [ ] Temporal exposure consistency
- [ ] Temporal motion blur integration
- [ ] Temporal capture sequences
- [ ] Temporal performance baselines
- [ ] Temporal settings presets

## Scripting / Runtime

- [ ] Script language evaluation
- [ ] Script module format
- [ ] Script asset importer
- [ ] Script host API
- [ ] Script entity bindings
- [ ] Script component bindings
- [ ] Script lifecycle callbacks
- [ ] Script event bindings
- [ ] Script time API
- [ ] Script input API
- [ ] Script math bindings
- [ ] Script type conversion
- [ ] Script error messages
- [ ] Script stack traces
- [ ] Script debugger protocol
- [ ] Script breakpoint support
- [ ] Script hot reload
- [ ] Script state migration
- [ ] Script execution budgets
- [ ] Script sandbox boundaries
- [ ] Script permission model
- [ ] Script test fixtures
- [ ] Script performance benchmarks
- [ ] Script packaging
- [ ] Script API reference

## Simulation / Destruction

- [ ] Destructible asset schema
- [ ] Fracture authoring workflow
- [ ] Fracture geometry validation
- [ ] Fracture chunk identifiers
- [ ] Fracture bond data
- [ ] Fracture strength settings
- [ ] Fracture damage events
- [ ] Fracture runtime updates
- [ ] Fracture collision rebuilds
- [ ] Fracture debris pooling
- [ ] Fracture debris lifetime
- [ ] Fracture material assignment
- [ ] Fracture streaming support
- [ ] Fracture save state
- [ ] Fracture network events
- [ ] Fracture replay records
- [ ] Fracture sound events
- [ ] Fracture particle events
- [ ] Fracture debug visualization
- [ ] Fracture physics budgets
- [ ] Fracture editor preview
- [ ] Fracture asset cooking
- [ ] Fracture integration tests
- [ ] Fracture performance tests

## Simulation / Navigation

- [ ] Multi tile navigation
- [ ] Tile cache updates
- [ ] Dynamic obstacle handling
- [ ] Navigation area costs
- [ ] Off mesh links
- [ ] Agent radius profiles
- [ ] Agent height profiles
- [ ] Path corridor following
- [ ] Local avoidance
- [ ] Crowd simulation
- [ ] Navigation query filters
- [ ] Navigation editor volumes
- [ ] Navigation debug drawing
- [ ] Background nav baking
- [ ] Incremental nav rebaking
- [ ] Nav tile serialization
- [ ] Nav asset versioning
- [ ] Navigation streaming
- [ ] Path query cancellation
- [ ] Path query budgets
- [ ] Navigation failure diagnostics
- [ ] Navigation deterministic tests
- [ ] Navigation crowd benchmarks
- [ ] Navigation terrain integration
- [ ] Navigation play mode tests

## Simulation / Physics

- [ ] Sphere collider support
- [ ] Capsule collider support
- [ ] Convex hull colliders
- [x] Triangle mesh colliders
- [x] Stream decoded mesh positions directly into collision mesh construction
- [ ] Compound colliders
- [ ] Collider asset cooking
- [ ] Collision layer editor
- [ ] Collision event dispatch
- [ ] Trigger volumes
- [ ] Raycast filtering
- [ ] Shape sweep queries
- [ ] Overlap queries
- [ ] Character controller
- [ ] Rigid body constraints
- [ ] Joint break thresholds
- [ ] Physics material assets
- [ ] Friction combine rules (in progress)
- [ ] Continuous collision detection (in progress)
- [ ] Sleeping body telemetry
- [ ] Physics debug drawing
- [ ] Physics substep configuration
- [ ] Physics snapshot serialization (in progress)
- [ ] Physics replay tests (in progress)
- [ ] Physics scene streaming
- [ ] Physics performance budgets

## Studio / Content tools

- [x] Asset browser indexing
- [x] Material property inspector
- [x] Object material persistence
- [ ] Asset thumbnail rendering
- [ ] Asset search filters (in progress)
- [ ] Asset dependency viewer
- [ ] Material editor canvas
- [ ] Material node inspector
- [ ] Mesh preview viewport
- [ ] Animation timeline panel
- [ ] Skeleton editing panel
- [x] Terrain brush panel
- [ ] Navigation bake panel (in progress)
- [x] Terrain navigation preview in Studio
- [x] Editable Studio route endpoints
- [ ] Physics property panel (in progress)
- [ ] Audio audition panel
- [ ] Particle effect preview
- [ ] Shader error panel
- [ ] Build output panel
- [ ] Console command history
- [x] Studio camera framing for selected objects
- [ ] Scene play camera
- [ ] Play mode input capture
- [ ] Play mode debug overlays
- [ ] Workspace layout persistence
- [ ] Keyboard shortcut editor
- [ ] Plugin tool registration
- [ ] Studio accessibility review
- [ ] Studio workflow tests (in progress)

## Studio / Scene editing

- [x] Persistent object identifiers
- [x] Scene hierarchy tree
- [x] Parent child transforms
- [x] Rotation gizmo
- [ ] Quaternion inspector
- [x] Multi object selection
- [ ] Group transforms (in progress)
- [x] Selection rectangle
- [ ] Selection filters
- [ ] World local transform modes
- [x] Grid snapping
- [x] Angle snapping
- [ ] Surface snapping
- [ ] Pivot editing
- [ ] Scene prefab instancing
- [ ] Scene layer visibility
- [ ] Object locking
- [ ] Duplicate hierarchy
- [ ] Undo transaction grouping
- [ ] Undo history panel
- [ ] Scene diff view
- [ ] Autosave recovery
- [ ] Scene tab management
- [ ] Scene validation panel
- [x] Bounded and fallible scene document parsing
- [x] Single-buffer scene document serialization
- [x] Validate opened project scene presence and size
- [ ] Scene editing tests
- [x] Prune inactive decoded mesh and collision cache entries
- [x] Shrink oversized Studio scene scratch buffers after reductions
- [x] Show Studio scene assembly scratch capacity in viewport resources
- [x] Show decoded mesh and collision cache capacities in viewport resources
- [x] Show Studio viewport color-target allocation estimate
- [x] Show retained Studio material texture allocation estimate
- [x] Show active Studio mesh GPU buffer capacities
- [x] Reuse retained CPU position snapshots across mesh uploads
- [x] Show Studio shadow depth texture memory estimate
- [x] Show Studio tracked CPU and GPU resource subtotals
- [x] Validate decoded Studio mesh payloads before caching

## UI / Game interface

- [ ] Widget tree schema
- [ ] Widget layout engine
- [ ] Anchored layout
- [ ] Flex layout
- [ ] Text shaping
- [ ] Font asset import
- [ ] Text localization
- [ ] Texture widgets
- [ ] Button widgets
- [ ] Slider widgets
- [ ] Scroll containers
- [ ] Focus navigation
- [ ] Gamepad UI navigation
- [ ] UI pointer routing
- [ ] UI event bubbling
- [ ] UI animation tracks
- [ ] UI style assets
- [ ] UI scaling rules
- [ ] Safe area support
- [ ] Accessibility semantics
- [ ] UI render batching
- [ ] UI editor preview
- [ ] UI state binding
- [ ] UI performance tests
- [ ] UI integration tests

## World / Procedural geometry

- [ ] Voxel chunk serialization
- [ ] Voxel palette management
- [ ] Voxel edit transactions
- [ ] Chunk neighbor sampling
- [ ] Chunk boundary remeshing
- [ ] Greedy face merging
- [ ] Ambient occlusion baking
- [ ] Voxel material atlas
- [ ] Chunk mesh caching
- [ ] Chunk collision generation
- [ ] Chunk job cancellation
- [ ] Sparse volume storage
- [ ] Signed distance fields
- [ ] Isosurface extraction
- [ ] Surface transition stitching
- [ ] Procedural seed contracts
- [ ] Noise node library
- [ ] Graph based generation
- [ ] Generation dependency tracking
- [ ] Generation preview controls
- [ ] Deterministic generation tests
- [ ] Runtime generation budgets
- [ ] Procedural asset baking
- [ ] Procedural failure reporting
- [ ] Procedural version migration

## World / Streaming

- [x] World partition schema
- [x] Terrain world coordinate region lookup
- [x] Cell coordinate indexing
- [x] Cell dependency manifests
- [x] Distance based cell request prioritization
- [x] Terrain load ticket reservations and stale completion rejection
- [x] Camera driven prefetch
- [x] Cell unload hysteresis
- [ ] Streaming memory budgets (in progress)
- [x] Async IO cancellation
- [x] Async IO error recovery
- [ ] Background asset decoding
- [x] Streamed collision activation
- [x] Streamed navigation activation
- [x] Streamed entity spawning
- [x] Entity identity across cells
- [x] Cell transition testing
- [x] World origin rebasing
- [x] Large coordinate precision
- [x] Streaming latency metrics
- [x] Streaming stall detection
- [x] Batched retired-payload bookkeeping for world stream unloads
- [x] Bounded world background change staging
- [ ] Streaming debug map (in progress)
- [ ] Cell version migration
- [ ] Streaming save coordination
- [ ] Streaming replay consistency
- [ ] Streaming stress scenes
- [ ] Streaming platform budgets

## World / Terrain

- [ ] Terrain region persistence (in progress)
- [x] Heightfield import
- [x] Heightfield export
- [x] Brush falloff presets
- [x] Brush strength controls
- [x] Sculpt smoothing
- [x] Flatten brush
- [x] Erosion simulation
- [x] Terrain layer painting
- [x] Material weight normalization
- [x] Terrain hole editing
- [ ] Terrain collision generation (in progress)
- [x] World Editor cell import in Studio
- [x] Terrain chunk bounds
- [x] Terrain LOD selection
- [ ] Clipmap update scheduling (in progress)
- [x] Terrain seam stitching
- [ ] Terrain streaming requests (in progress)
- [x] Terrain edit dirty regions
- [ ] Background terrain rebuilds (in progress)
- [x] Terrain undo transactions
- [x] Terrain tile compression
- [x] Terrain water masks
- [x] Terrain preview lighting
- [x] Terrain memory benchmarks
- [x] CPU terrain generation and extraction benchmark
- [x] Matched workload benchmark comparison
- [x] Terrain export validation

## World / Vegetation

- [ ] Vegetation species assets
- [ ] Vegetation placement brushes (in progress)
- [ ] Vegetation density maps (in progress)
- [x] Vegetation procedural scattering
- [ ] Vegetation exclusion volumes (in progress)
- [x] Vegetation slope rules
- [x] Vegetation biome rules
- [x] Vegetation seed persistence
- [ ] Vegetation instance batching
- [ ] Vegetation LOD models
- [ ] Vegetation billboard atlases
- [ ] Vegetation wind animation
- [ ] Vegetation seasonal variants
- [ ] Vegetation interaction masks
- [ ] Vegetation collision proxies (in progress)
- [x] Vegetation navigation masks
- [ ] Vegetation streaming cells
- [ ] Vegetation shadow policy
- [ ] Vegetation material presets
- [ ] Vegetation density budgets
- [ ] Vegetation edit transactions
- [ ] Vegetation preview rendering
- [ ] Vegetation visual tests
- [ ] Vegetation performance tests

## World / Water

- [ ] Water surface mesh
- [ ] Water body authoring
- [ ] Ocean wave spectrum
- [x] Wave animation clock
- [ ] River spline surfaces (in progress)
- [ ] River flow maps (in progress)
- [ ] Lake boundary editing (in progress)
- [x] Water depth sampling
- [x] Shoreline distance fields
- [x] Shoreline foam masks
- [ ] Water refraction
- [ ] Water reflection
- [ ] Underwater rendering (in progress)
- [ ] Underwater fog (in progress)
- [ ] Water buoyancy queries (in progress)
- [ ] Water collision volumes (in progress)
- [ ] Water material controls (in progress)
- [ ] Water LOD transitions (in progress)
- [ ] Water streaming cells
- [ ] Water ripple events (in progress)
- [ ] Water caustics evaluation (in progress)
- [ ] Water preview tools
- [ ] Water visual tests
- [ ] Water performance tests
