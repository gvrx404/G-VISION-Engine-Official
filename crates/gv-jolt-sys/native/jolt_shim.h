#pragma once
#ifdef __cplusplus
extern "C" {
#endif
void* gv_world(void);
void* gv_world_capacity(unsigned int capacity);
unsigned int gv_body_count(void* world);
unsigned int gv_body_capacity(void* world);
void gv_drop(void* world);
int gv_remove(void* world,int handle);
int gv_box(void* world, const float* center,const float* half_size,int dynamic);
int gv_box_rot(void* world,const float* center,const float* half_size,const float* rotation,int dynamic);
int gv_kinematic_box(void* world,const float* center,const float* half_size,const float* rotation);
int gv_move_kinematic(void* world,int handle,const float* center,const float* rotation,float dt);
int gv_rotation(void* world,int index,float* rotation);
int gv_static_mesh(void* world,const float* center,const float* rotation,const float* vertices,
    unsigned int vertex_count,const unsigned int* indices,unsigned int index_count);
void* gv_cook_mesh(const float* vertices,unsigned int vertex_count,const unsigned int* indices,unsigned int index_count);
void gv_drop_mesh(void* mesh);
int gv_add_cooked_mesh(void* world,const float* center,const float* rotation,const void* mesh);
int gv_position(void* world,int index,float* position);
int gv_velocities(void* world,int handle,float* linear,float* angular);
int gv_force_torque(void* world,int handle,const float* force,const float* torque);
int gv_set_velocity(void* world,int handle,const float* velocity);
int gv_step(void* world,float dt);
int gv_save(void* world);
int gv_restore(void* world);
int gv_ray(void* world,const float* origin,const float* delta,float* fraction);
int gv_sweep_capsule(void* world,const float* origin,const float* delta,float radius,float half_height,int ignored_handle,int ignored_second,float* fraction,float* normal);
int gv_overlap_capsule(void* world,const float* origin,float radius,float half_height,int ignored_handle,float* depth,float* normal);
#ifdef __cplusplus
}
#endif

