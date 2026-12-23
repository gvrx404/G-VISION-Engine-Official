#pragma once
#ifdef __cplusplus
extern "C" {
#endif
void* gv_fx_create(void);
void gv_fx_destroy(void* fx);
int gv_fx_load(void* fx,const unsigned char* data,int len);
int gv_fx_play(void* fx,float x,float y,float z);
int gv_fx_move(void* fx,int handle,float x,float y,float z);
int gv_fx_param(void* fx,int handle,int index,float value);
int gv_fx_stop(void* fx,int handle);
int gv_fx_draw(void* fx,float frames,float* output,int capacity);
#ifdef __cplusplus
}
#endif

