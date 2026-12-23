#include "recast_shim.h"
#include <Recast.h>
#include <DetourNavMeshBuilder.h>
#include <DetourNavMeshQuery.h>
#include <DetourAlloc.h>
#include <cmath>
#include <memory>
#include <vector>

struct GvNav {
    dtNavMesh mesh;
    dtNavMeshQuery query;
};

GvNav* gv_bake(const float* xyz, int count, const int* indices, int triangles, float radius) try {
    rcContext ctx(false);
    constexpr float cs = 0.2f, ch = 0.1f;
    constexpr int height = 18, climb = 4;
    float lo[3], hi[3];
    rcCalcBounds(xyz, count, lo, hi);
    lo[1] -= 0.5f;
    hi[1] += 2.0f;
    int w, h;
    rcCalcGridSize(lo, hi, cs, &w, &h);
    if (w < 2 || h < 2 || w > 1024 || h > 1024 || hi[1]-lo[1] > 500) return nullptr;
    rcHeightfield field;
    if (!rcCreateHeightfield(&ctx, field, w, h, lo, hi, cs, ch)) return nullptr;
    std::vector<unsigned char> areas(triangles);
    rcMarkWalkableTriangles(&ctx, 45, xyz, count, indices, triangles, areas.data());
    if (!rcRasterizeTriangles(&ctx, xyz, count, indices, areas.data(), triangles, field, climb)) return nullptr;
    rcFilterLedgeSpans(&ctx, height, climb, field);
    rcFilterWalkableLowHeightSpans(&ctx, height, field);
    rcCompactHeightfield compact;
    if (!rcBuildCompactHeightfield(&ctx, height, climb, field, compact) || !compact.spanCount) return nullptr;
    if (!rcErodeWalkableArea(&ctx, int(std::ceil(radius/cs)), compact)) return nullptr;
    if (!rcBuildRegionsMonotone(&ctx, compact, 0, 4, 16)) return nullptr;
    rcContourSet contours;
    rcPolyMesh poly;
    if (!rcBuildContours(&ctx, compact, 1.0f, 32, contours) ||
        !rcBuildPolyMesh(&ctx, contours, 6, poly) || !poly.npolys || poly.nverts >= 65535) return nullptr;
    for (int i=0; i<poly.npolys; ++i) poly.flags[i]=1;
    dtNavMeshCreateParams p{};
    p.verts=poly.verts;
    p.vertCount=poly.nverts;
    p.polys=poly.polys;
    p.polyCount=poly.npolys;
    p.polyFlags=poly.flags;
    p.polyAreas=poly.areas;
    p.nvp=poly.nvp;
    p.cs=cs;
    p.ch=ch;
    p.walkableHeight=height*ch;
    p.walkableRadius=radius;
    p.walkableClimb=climb*ch;
    rcVcopy(p.bmin,poly.bmin);
    rcVcopy(p.bmax,poly.bmax);
    auto nav=std::make_unique<GvNav>();
    unsigned char* bytes=nullptr;
    int len=0;
    if (!dtCreateNavMeshData(&p,&bytes,&len)) return nullptr;
    if (dtStatusFailed(nav->mesh.init(bytes,len,DT_TILE_FREE_DATA))) {
        dtFree(bytes);
        return nullptr;
    }
    if (dtStatusFailed(nav->query.init(&nav->mesh,2048))) return nullptr;
    return nav.release();
} catch (...) { return nullptr; }

int gv_path(GvNav* nav,const float* start,const float* goal,float* out,int capacity) try {
    dtQueryFilter filter;
    const float extent[]={0.6f,2.f,0.6f};
    dtPolyRef a=0,b=0,corridor[256];
    float from[3],to[3];
    auto& q=nav->query;
    if (dtStatusFailed(q.findNearestPoly(start,extent,&filter,&a,from)) || !a ||
        dtStatusFailed(q.findNearestPoly(goal,extent,&filter,&b,to)) || !b) return 0;
    int n=0, points=0;
    auto status=q.findPath(a,b,from,to,&filter,corridor,&n,256);
    if (dtStatusFailed(status)) return -3;
    if (status & DT_BUFFER_TOO_SMALL) return -1;
    if (status & DT_OUT_OF_NODES) return -3;
    if (!n || corridor[n-1]!=b) return 0;
    status=q.findStraightPath(from,to,corridor,n,out,nullptr,nullptr,&points,capacity);
    if (dtStatusFailed(status)) return -3;
    if (status & DT_BUFFER_TOO_SMALL) return -1;
    return points;
} catch (...) { return -3; }

void gv_free(GvNav* nav) { delete nav; }

