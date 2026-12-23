struct Frame {
    vp:mat4x4f,
    eye:vec4f,
    right:vec4f,
    up:vec4f,
    projection:vec4f,
}
@group(0) @binding(0) var<uniform> frame:Frame;
@group(1) @binding(0) var depth:texture_depth_2d;
struct Particle {
    @builtin(position) clip:vec4f,
    @location(0) uv:vec2f,
    @location(1) tint:vec4f,
}

@vertex fn vs(@builtin(vertex_index) id:u32,@location(0) data:vec4f,@location(1) tint:vec4f)->Particle{
    let uv=array(vec2f(-1,-1),vec2f(1,-1),vec2f(1,1),vec2f(-1,-1),vec2f(1,1),vec2f(-1,1))[id];
    var offset=(frame.right.xyz*uv.x+frame.up.xyz*uv.y)*abs(data.w)*0.5;
    if data.w < 0. {
        offset = (frame.right.xyz * (uv.x * 0.035 + uv.y * 0.15) + frame.up.xyz * uv.y) * abs(data.w) * 0.5;
    }
    return Particle(frame.vp*vec4f(data.xyz+offset,1.),uv,tint);
}

fn distance_from_eye(z:f32)->f32{
    let p=frame.projection;
    return (p.y-z*p.w)/(p.x-z*p.z);
}

@fragment fn fs(p:Particle)->@location(0) vec4f{
    let opaque=textureLoad(depth,vec2i(p.clip.xy),0);
    let fade=clamp((distance_from_eye(opaque)-distance_from_eye(p.clip.z))*5.,0.,1.);
    let radial=1.-smoothstep(0.05,1.,length(p.uv));
    return vec4f(p.tint.rgb*2.,p.tint.a*fade*radial);
}
