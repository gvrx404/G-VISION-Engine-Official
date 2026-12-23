#pragma once
#ifdef __cplusplus
extern "C" {
#endif
typedef struct GvNav GvNav;
GvNav* gv_bake(const float* xyz, int count, const int* indices, int triangles, float radius);
int gv_path(GvNav* nav, const float* start, const float* goal, float* out, int capacity);
void gv_free(GvNav* nav);
#ifdef __cplusplus
}
#endif

