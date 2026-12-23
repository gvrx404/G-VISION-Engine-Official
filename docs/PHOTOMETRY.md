# Photometric lighting

The mesh forward path supports RGB approximations of photometric lights.
Use meters for world distances. `set_sun_light_lux` accepts directional
illuminance in lux. `PointLight::from_lumens` accepts isotropic luminous flux.
`SpotLight::from_lumens` accepts flux within a smooth cosine-space cone.
Colors are linear RGB chromaticities normalized to unit Rec. 709 luminance.

The conversion uses 683 lumens per watt as a reference efficacy. This is a
three-channel approximation of spectral photometry. Point and spot lights
use inverse-square attenuation beyond the near-distance clamp and fade near
their configured range. The renderer limits each RGB radiant magnitude to
1000. Values outside the limit return an error.

`set_camera_ev100` converts photographic EV100 to the renderer's log2
exposure using a reflected-light calibration constant of 1.2. Manual exposure
and automatic exposure can be combined with the camera setting.

## Example

Run the lighting quality example with `GV_QUALITY_PHOTOMETRIC=1` and an
output directory. It uses a 100,000 lux directional light, a 1,200 lumen point
light, a 2,000 lumen spot and EV100 15.

```powershell
$env:GV_QUALITY_PHOTOMETRIC = '1'
cargo run --locked --release -p gv-render-wgpu --example lighting_quality -- target/photometric
Remove-Item Env:GV_QUALITY_PHOTOMETRIC
```

## Limits and verification

The box and procedural sky paths retain their existing artistic lighting.
The physical conversion is calibrated for the mesh PBR path. The GPU readback
test checks point-light inverse-square falloff at two distances. CPU tests
check unit conversion, color normalization and spot solid angle.
