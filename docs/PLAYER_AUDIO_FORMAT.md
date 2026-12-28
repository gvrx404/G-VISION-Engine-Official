# Player footstep audio

Build Player with the `audio` feature to enable spatial footstep playback. Add `assets/footsteps.gvsteps` to a project with one sound ID and project-relative WAVE path per line:

```text
soft_step assets/audio/soil.wav
stone_step assets/audio/rock.wav
wet_step assets/audio/mud.wav
splash assets/audio/water.wav
```

IDs may be omitted to leave those surfaces silent. Paths must stay inside the project and contain no whitespace. The map is limited to 4 KiB; each WAVE is limited to 32 MiB and two million decoded frames. A missing map leaves Player silent. Invalid mappings are reported without blocking Play. The events use the controlled character as the sound emitter and the Play camera as the listener.
