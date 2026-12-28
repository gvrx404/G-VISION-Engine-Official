#include "jolt_shim.h"
#include <Jolt/Jolt.h>
#include <Jolt/RegisterTypes.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Core/JobSystemSingleThreaded.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/StateRecorderImpl.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <memory>
#include <limits>
#include <vector>
#include <unordered_map>

using namespace JPH;

namespace {
struct Runtime {
    Runtime(){
        RegisterDefaultAllocator();
        Factory::sInstance=new Factory();
        RegisterTypes();
    }
    ~Runtime(){
        UnregisterTypes();
        delete Factory::sInstance;
        Factory::sInstance=nullptr;
    }
};

void ensure_runtime() {
    static Runtime runtime;
}

struct CookedMesh {
    RefConst<Shape> shape;
};

struct Layers final: BroadPhaseLayerInterface,ObjectLayerPairFilter,ObjectVsBroadPhaseLayerFilter {
    uint GetNumBroadPhaseLayers() const override {return 2;}
    BroadPhaseLayer GetBroadPhaseLayer(ObjectLayer l) const override {return BroadPhaseLayer(uint8(l));}
    bool ShouldCollide(ObjectLayer a,ObjectLayer b) const override {return a || b;}
    bool ShouldCollide(ObjectLayer a,BroadPhaseLayer b) const override {return a || b==BroadPhaseLayer(1);}
};

struct World {
    Layers layers;
    TempAllocatorImpl temp{16*1024*1024};
    JobSystemSingleThreaded jobs{2048};
    PhysicsSystem sim;
    struct Entry { BodyID id; int handle; };
    std::vector<Entry> bodies;
    std::vector<size_t> free_slots;
    std::unordered_map<int,size_t> handles;
    std::vector<int> body_slots;
    const unsigned int capacity;
    int next_handle=0;
    std::unique_ptr<StateRecorderImpl> checkpoint;
    explicit World(unsigned int limit): body_slots(limit,-1), capacity(limit) {
        sim.Init(limit,0,limit*2,limit,layers,layers,layers);
        bodies.reserve(limit);
        free_slots.reserve(limit);
        handles.reserve(limit);
    }
    ~World(){
        auto& api=sim.GetBodyInterface();
        for(auto entry:bodies)if(!entry.id.IsInvalid()){api.RemoveBody(entry.id); api.DestroyBody(entry.id);}
    }
    Entry* lookup(int handle){
        const auto it=handles.find(handle);
        return it==handles.end() ? nullptr : &bodies[it->second];
    }
    bool available() const {
        if(next_handle==std::numeric_limits<int>::max())return false;
        return bodies.size()<capacity || !free_slots.empty();
    }
    int insert(BodyID id){
        const int handle=next_handle++;
        size_t slot;
        if(free_slots.empty()) {
            slot=bodies.size();
            bodies.push_back({id,handle});
        } else {
            slot=free_slots.back();
            free_slots.pop_back();
            bodies[slot]={id,handle};
        }
        handles.emplace(handle,slot);
        body_slots[id.GetIndex()]=static_cast<int>(slot);
        return handle;
    }
    void release(int handle,Entry& entry){
        const size_t slot=handles.at(handle);
        body_slots[entry.id.GetIndex()]=-1;
        handles.erase(handle);
        entry={BodyID(),-1};
        free_slots.push_back(slot);
    }
    int handle_for(BodyID id) const {
        if(id.IsInvalid() || id.GetIndex()>=body_slots.size()) return -1;
        const int slot=body_slots[id.GetIndex()];
        return slot>=0 && bodies[slot].id==id ? bodies[slot].handle : -1;
    }
};

Vec3 vec(const float* v){return Vec3(v[0],v[1],v[2]);}
}

void* gv_world() try {
    return gv_world_capacity(4096);
} catch (...){return nullptr;}
void* gv_world_capacity(unsigned int capacity) try {
    if(capacity<16 || capacity>65536 || (capacity & (capacity-1))!=0) return nullptr;
    ensure_runtime();
    return new World(capacity);
} catch (...){return nullptr;}
unsigned int gv_body_count(void* w) { return static_cast<unsigned int>(static_cast<World*>(w)->handles.size()); }
unsigned int gv_body_capacity(void* w) { return static_cast<World*>(w)->capacity; }
void gv_drop(void* w){delete static_cast<World*>(w);}
int gv_remove(void* w,int handle) try {
    auto& p=*static_cast<World*>(w);
    auto* entry=p.lookup(handle);
    if(!entry)return 0;
    auto& api=p.sim.GetBodyInterface();
    api.RemoveBody(entry->id);
    api.DestroyBody(entry->id);
    p.release(handle,*entry);
    p.checkpoint.reset();
    return 1;
} catch (...){return 0;}
int gv_box(void* w,const float* center,const float* half_size,int dynamic) try {
    const float identity[4]={0,0,0,1};
    return gv_box_rot(w,center,half_size,identity,dynamic);
} catch (...){return -1;}
void* gv_cook_mesh(const float* vertices,unsigned int vertex_count,const unsigned int* indices,unsigned int index_count) try {
    if(!vertices || !indices || vertex_count<3 || vertex_count>2000000 ||
        index_count<3 || index_count>6000000 || index_count%3!=0) return nullptr;
    ensure_runtime();
    VertexList verts;
    verts.reserve(vertex_count);
    for(unsigned int i=0;i<vertex_count;i++)
        verts.emplace_back(vertices[i*3],vertices[i*3+1],vertices[i*3+2]);
    IndexedTriangleList triangles;
    triangles.reserve(index_count/3);
    for(unsigned int i=0;i<index_count;i+=3) {
        if(indices[i]>=vertex_count || indices[i+1]>=vertex_count || indices[i+2]>=vertex_count) return nullptr;
        triangles.emplace_back(indices[i],indices[i+1],indices[i+2],0);
    }
    MeshShapeSettings settings(std::move(verts),std::move(triangles));
    auto result=settings.Create();
    if(result.HasError()) return nullptr;
    return new CookedMesh{result.Get()};
} catch (...){return nullptr;}
void gv_drop_mesh(void* mesh) { delete static_cast<CookedMesh*>(mesh); }
int gv_add_cooked_mesh(void* w,const float* center,const float* rotation,const void* mesh) try {
    if(!w || !mesh || !center || !rotation) return -1;
    auto& p=*static_cast<World*>(w);
    if(!p.available()) return -1;
    const auto& shape=static_cast<const CookedMesh*>(mesh)->shape;
    BodyCreationSettings body(shape,vec(center),Quat(rotation[0],rotation[1],rotation[2],rotation[3]),EMotionType::Static,0);
    const auto id=p.sim.GetBodyInterface().CreateAndAddBody(body,EActivation::DontActivate);
    if(id.IsInvalid()) return -1;
    p.checkpoint.reset();
    return p.insert(id);
} catch (...){return -1;}
int gv_box_rot(void* w,const float* center,const float* half_size,const float* rotation,int dynamic) try {
    auto& p=*static_cast<World*>(w);
    if(!p.available()) return -1;
    BodyCreationSettings settings(new BoxShape(vec(half_size),0.01f),vec(center),Quat(rotation[0],rotation[1],rotation[2],rotation[3]),
        dynamic?EMotionType::Dynamic:EMotionType::Static,dynamic?1:0);
    const auto id=p.sim.GetBodyInterface().CreateAndAddBody(settings,dynamic?EActivation::Activate:EActivation::DontActivate);
    if(id.IsInvalid()) return -1;
    p.checkpoint.reset();
    return p.insert(id);
} catch (...){return -1;}
int gv_kinematic_box(void* w,const float* center,const float* half_size,const float* rotation) try {
    if(!w || !center || !half_size || !rotation) return -1;
    auto& p=*static_cast<World*>(w);
    if(!p.available()) return -1;
    BodyCreationSettings settings(new BoxShape(vec(half_size),0.01f),vec(center),
        Quat(rotation[0],rotation[1],rotation[2],rotation[3]),EMotionType::Kinematic,1);
    auto id=p.sim.GetBodyInterface().CreateAndAddBody(settings,EActivation::Activate);
    if(id.IsInvalid()) return -1;
    p.checkpoint.reset();
    return p.insert(id);
} catch (...){return -1;}
int gv_move_kinematic(void* w,int handle,const float* center,const float* rotation,float dt) try {
    if(!w || !center || !rotation || !(dt > 0)) return 0;
    auto& p=*static_cast<World*>(w);
    auto* entry=p.lookup(handle);
    if(!entry) return 0;
    auto& api=p.sim.GetBodyInterface();
    if(api.GetMotionType(entry->id)!=EMotionType::Kinematic) return 0;
    api.MoveKinematic(entry->id,RVec3(vec(center)),Quat(rotation[0],rotation[1],rotation[2],rotation[3]),dt);
    return 1;
} catch (...){return 0;}
int gv_rotation(void* w,int i,float* out) try {
    auto& p=*static_cast<World*>(w);
    auto* entry=p.lookup(i);
    if(!entry) return 0;
    const auto q=p.sim.GetBodyInterface().GetRotation(entry->id);
    out[0]=q.GetX();out[1]=q.GetY();out[2]=q.GetZ();out[3]=q.GetW();
    return 1;
} catch (...){return 0;}
int gv_static_mesh(void* w,const float* center,const float* rotation,const float* vertices,
    unsigned int vertex_count,const unsigned int* indices,unsigned int index_count) try {
    auto& p=*static_cast<World*>(w);
    if(!p.available() || vertex_count<3 || vertex_count>2000000 ||
        index_count<3 || index_count>6000000 || index_count%3!=0) return -1;
    VertexList verts;
    verts.reserve(vertex_count);
    for(unsigned int i=0;i<vertex_count;i++)
        verts.emplace_back(vertices[i*3],vertices[i*3+1],vertices[i*3+2]);
    IndexedTriangleList triangles;
    triangles.reserve(index_count/3);
    for(unsigned int i=0;i<index_count;i+=3) {
        if(indices[i]>=vertex_count || indices[i+1]>=vertex_count || indices[i+2]>=vertex_count) return -1;
        triangles.emplace_back(indices[i],indices[i+1],indices[i+2],0);
    }
    MeshShapeSettings settings(std::move(verts),std::move(triangles));
    auto shape=settings.Create();
    if(shape.HasError()) return -1;
    BodyCreationSettings body(shape.Get(),vec(center),Quat(rotation[0],rotation[1],rotation[2],rotation[3]),EMotionType::Static,0);
    const auto id=p.sim.GetBodyInterface().CreateAndAddBody(body,EActivation::DontActivate);
    if(id.IsInvalid()) return -1;
    p.checkpoint.reset();
    return p.insert(id);
} catch (...){return -1;}
int gv_position(void* w,int i,float* out) try {
    auto& p=*static_cast<World*>(w);
    auto* entry=p.lookup(i);
    if(!entry) return 0;
    const auto pos=p.sim.GetBodyInterface().GetPosition(entry->id);
    out[0]=pos.GetX();out[1]=pos.GetY();out[2]=pos.GetZ();
    return 1;
} catch (...){return 0;}
int gv_velocities(void* w,int handle,float* linear,float* angular) try {
    if(!w || !linear || !angular) return 0;
    auto& p=*static_cast<World*>(w);
    auto* entry=p.lookup(handle);
    if(!entry) return 0;
    auto& api=p.sim.GetBodyInterface();
    if(api.GetMotionType(entry->id)!=EMotionType::Dynamic) return 0;
    Vec3 v,a;
    api.GetLinearAndAngularVelocity(entry->id,v,a);
    linear[0]=v.GetX();linear[1]=v.GetY();linear[2]=v.GetZ();
    angular[0]=a.GetX();angular[1]=a.GetY();angular[2]=a.GetZ();
    return 1;
} catch (...){return 0;}
int gv_force_torque(void* w,int handle,const float* force,const float* torque) try {
    if(!w || !force || !torque) return 0;
    auto& p=*static_cast<World*>(w);
    auto* entry=p.lookup(handle);
    if(!entry) return 0;
    auto& api=p.sim.GetBodyInterface();
    if(api.GetMotionType(entry->id)!=EMotionType::Dynamic) return 0;
    api.AddForceAndTorque(entry->id,vec(force),vec(torque));
    return 1;
} catch (...){return 0;}
int gv_set_velocity(void* w,int handle,const float* velocity) try {
    if(!w || !velocity) return 0;
    auto& p=*static_cast<World*>(w);
    auto* entry=p.lookup(handle);
    if(!entry) return 0;
    auto& api=p.sim.GetBodyInterface();
    if(api.GetMotionType(entry->id)!=EMotionType::Dynamic) return 0;
    api.SetLinearVelocity(entry->id,vec(velocity));
    api.ActivateBody(entry->id);
    return 1;
} catch (...){return 0;}
int gv_step(void* w,float dt) try {
    auto& p=*static_cast<World*>(w);
    return p.sim.Update(dt,1,&p.temp,&p.jobs)==EPhysicsUpdateError::None;
} catch (...){return 0;}
int gv_save(void* w) try {
    auto& p=*static_cast<World*>(w);
    auto checkpoint=std::make_unique<StateRecorderImpl>();
    p.sim.SaveState(*checkpoint);
    p.checkpoint=std::move(checkpoint);
    return 1;
} catch (...){return 0;}
int gv_restore(void* w) try {
    auto& p=*static_cast<World*>(w);
    if(!p.checkpoint) return 0;
    p.checkpoint->Rewind();
    return p.sim.RestoreState(*p.checkpoint);
} catch (...){return 0;}
int gv_ray(void* w,const float* origin,const float* delta,float* fraction) try {
    auto& p=*static_cast<World*>(w);
    RayCastResult result;
    if(!p.sim.GetNarrowPhaseQuery().CastRay(RRayCast(vec(origin),vec(delta)),result)) return -1;
    *fraction=result.mFraction;
    return p.handle_for(result.mBodyID);
} catch (...){return -1;}
int gv_sweep_capsule(void* w,const float* origin,const float* delta,float radius,float half_height,int ignored_handle,int ignored_second,float* fraction,float* normal) try {
    if(!w || !origin || !delta || !fraction || !(radius > 0) || !(half_height >= 0)) return -2;
    auto& p=*static_cast<World*>(w);
    RefConst<Shape> shape;
    if(half_height == 0) shape=new SphereShape(radius);
    else shape=new CapsuleShape(half_height,radius);
    RShapeCast cast(shape.GetPtr(),Vec3::sReplicate(1.0f),RMat44::sTranslation(RVec3(vec(origin))),vec(delta));
    ShapeCastSettings settings;
    settings.mReturnDeepestPoint=true;
    ClosestHitCollisionCollector<CastShapeCollector> collector;
    IgnoreMultipleBodiesFilter filter;
    for(int handle : {ignored_handle,ignored_second}) {
        if(handle < -1) return -2;
        if(handle >= 0) {
            auto* entry=p.lookup(handle);
            if(!entry) return -3;
            filter.IgnoreBody(entry->id);
        }
    }
    p.sim.GetNarrowPhaseQuery().CastShape(cast,settings,RVec3::sZero(),collector,{}, {},filter);
    if(!collector.HadHit()) return -1;
    *fraction=collector.mHit.mFraction;
    if(normal) {
        Vec3 n=(-collector.mHit.mPenetrationAxis).NormalizedOr(Vec3::sZero());
        normal[0]=n.GetX(); normal[1]=n.GetY(); normal[2]=n.GetZ();
    }
    int handle=p.handle_for(collector.mHit.mBodyID2);
    return handle >= 0 ? handle : -2;
} catch (...){return -2;}
int gv_overlap_capsule(void* w,const float* origin,float radius,float half_height,int ignored_handle,float* depth,float* normal) try {
    if(!w || !origin || !depth || !normal || !(radius > 0) || !(half_height >= 0)) return -2;
    auto& p=*static_cast<World*>(w);
    RefConst<Shape> shape;
    if(half_height == 0) shape=new SphereShape(radius);
    else shape=new CapsuleShape(half_height,radius);
    CollideShapeSettings settings;
    ClosestHitCollisionCollector<CollideShapeCollector> collector;
    auto transform=RMat44::sTranslation(RVec3(vec(origin)));
    if(ignored_handle < -1) return -2;
    if(ignored_handle >= 0) {
        auto* entry=p.lookup(ignored_handle);
        if(!entry) return -3;
        IgnoreSingleBodyFilter filter(entry->id);
        p.sim.GetNarrowPhaseQuery().CollideShape(shape.GetPtr(),Vec3::sOne(),transform,settings,RVec3::sZero(),collector,{}, {},filter);
    } else {
        p.sim.GetNarrowPhaseQuery().CollideShape(shape.GetPtr(),Vec3::sOne(),transform,settings,RVec3::sZero(),collector);
    }
    if(!collector.HadHit() || collector.mHit.mPenetrationDepth <= 0) return -1;
    *depth=collector.mHit.mPenetrationDepth;
    Vec3 n=(-collector.mHit.mPenetrationAxis).NormalizedOr(Vec3::sZero());
    normal[0]=n.GetX(); normal[1]=n.GetY(); normal[2]=n.GetZ();
    int handle=p.handle_for(collector.mHit.mBodyID2);
    return handle >= 0 ? handle : -2;
} catch (...){return -2;}

