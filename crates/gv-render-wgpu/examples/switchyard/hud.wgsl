@group(0) @binding(0) var atlas:texture_2d<f32>;
@group(0) @binding(1) var linear_sampler:sampler;

struct UiVertex{
    @builtin(position) pos:vec4f,
    @location(0) uv:vec2f,
    @location(1) color:vec4f,
}
@vertex fn vs(@location(0) pos:vec2f,@location(1) uv:vec2f,@location(2) tint:vec4f)->UiVertex{
    return UiVertex(vec4f(pos,0.,1.),uv,tint);
}
@fragment fn fs(v:UiVertex)->@location(0) vec4f{
    let c=textureSample(atlas,linear_sampler,v.uv)*v.color;
    let rgb=clamp(c.rgb/max(c.a,0.001),vec3f(0.),vec3f(1.));
    return vec4f(pow(rgb,vec3f(2.2))*c.a,c.a);
}
