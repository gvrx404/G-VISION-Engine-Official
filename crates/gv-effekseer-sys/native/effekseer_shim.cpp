#include "effekseer_shim.h"
#include <Effekseer.h>
#include <Effekseer/Renderer/Effekseer.SpriteRenderer.h>
#include <array>
#include <vector>
#include <algorithm>

namespace {
struct Sprites final: Effekseer::SpriteRenderer {
    std::vector<std::array<float,8>> batch;
    void Rendering(const NodeParameter&, const InstanceParameter& particle, void*) override {
        if(batch.size()>=4096)return;
        auto p=particle.SRTMatrix43.GetTranslation();
        auto scale=particle.SRTMatrix43.GetScale();
        auto c=particle.AllColor;
        batch.push_back({p.GetX(),p.GetY(),p.GetZ(),scale.GetX(),c.R/255.f,c.G/255.f,c.B/255.f,c.A/255.f});
    }
};
struct Fx {
    Effekseer::ManagerRef manager=Effekseer::Manager::Create(4096);
    Effekseer::EffectRef asset;
    Effekseer::RefPtr<Sprites> sprites=Effekseer::MakeRefPtr<Sprites>();
    Fx(){
        sprites->batch.reserve(4096);
        manager->SetSpriteRenderer(sprites);
    }
};
}

void* gv_fx_create() try {return new Fx();} catch (...){return nullptr;}
void gv_fx_destroy(void* f){delete static_cast<Fx*>(f);}
int gv_fx_load(void* f,const unsigned char* data,int len) try {
    auto& fx=*static_cast<Fx*>(f);
    auto next=Effekseer::Effect::Create(fx.manager,data,len);
    if(!next)return 0;
    fx.asset=next;
    return 1;
} catch (...){return 0;}
int gv_fx_play(void* f,float x,float y,float z) try {
    auto& fx=*static_cast<Fx*>(f);
    if(!fx.asset)return -1;
    return fx.manager->Play(fx.asset,x,y,z);
} catch (...){return -1;}
int gv_fx_move(void* f,int h,float x,float y,float z) try {
    auto& m=static_cast<Fx*>(f)->manager;
    if(!m->Exists(h))return 0;
    m->SetLocation(h,x,y,z);
    return 1;
} catch (...){return 0;}
int gv_fx_param(void* f,int h,int index,float value) try {
    auto& m=static_cast<Fx*>(f)->manager;
    if(!m->Exists(h) || index<0 || index>=4)return 0;
    m->SetDynamicInput(h,index,value);
    return 1;
} catch (...){return 0;}
int gv_fx_stop(void* f,int h) try{
    auto& m=static_cast<Fx*>(f)->manager;
    if(!m->Exists(h))return 0;
    m->StopEffect(h);
    return 1;
} catch (...){return 0;}
int gv_fx_draw(void* f,float frames,float* output,int capacity) try {
    auto& fx=*static_cast<Fx*>(f);
    fx.sprites->batch.clear();
    fx.manager->Update(frames);
    fx.manager->Draw();
    int count=0;
    for(auto& sprite:fx.sprites->batch){
        if(count>=capacity)break;
        std::copy(sprite.begin(),sprite.end(),output+8*count++);
    }
    return count;
} catch (...){return -1;}

