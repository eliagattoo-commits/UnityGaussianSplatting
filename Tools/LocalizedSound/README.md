# Localized sound for photo memories

Things in a memory's photo that make sound (a river, the sea, birds in the trees,
people chatting, a town below...) play 3D audio from where they are in the
Gaussian splat. Move closer and they get louder; move away and they get quieter and
slightly muffled.

## How it works

```
memory.ply (SHARP splat)
   │  sound_map_builder.py
   │   1. rebuild the photo from the splat (SHARP stores the camera intrinsics)
   │   2. find sound sources in the photo
   │        --detect : OWLv2 open-vocabulary detector ("a river", "a bird", ...)
   │        default  : hand-drawn boxes in manual_boxes.json
   │   3. lift each 2D box into 3D using the gaussians you can see in that box
   ▼
StreamingAssets/SoundMaps/<memory>.sounds.json
   │  LocalizedSoundController (on MLSharp_Reconstruction)
   ▼
looping 3D AudioSources at the detected points, children of the splat
```

* **Point sources** (bird, monkey, person, lamp) get one emitter, on the nearest
  depth layer inside the box, so it lands on the object, not on the wall behind it.
* **Region sources** (sea, river, forest, wind over mountains) take the main depth
  layer of the box (people in front of the sea are ignored) and get 1 to 4 emitters
  spread across it.
* Very distant things (horizon, mountains: 30 to 120 units in the splat) are pulled
  in along their viewing direction with a soft curve (`--knee 4 --max-distance 10`).
  They stay audible and still come from the right direction. `photoDistance` in the
  JSON keeps the real value.

## Adding a new memory

1. Put the `.ply` in `Assets/StreamingAssets` as usual.
2. Either run the detector (first run downloads the model, about 600 MB):
   ```
   pip install torch transformers pillow numpy scipy
   python3 Tools/LocalizedSound/sound_map_builder.py --detect --only NEW.ply --preview
   ```
   or add boxes to `manual_boxes.json` (normalised `[x0, y0, x1, y1]`, 0 to 1, on
   the photo) and run it without `--detect`.
3. Check `Tools/LocalizedSound/previews/NEW.jpg`: boxes plus red dots where the
   sounds will be.

Prompt list, thresholds and categories are at the top of `sound_map_builder.py`.

## Sounds

`Assets/Resources/LocalizedSounds/<label>.wav` are **synthesised placeholder
loops** (`synth_ambience.py`, royalty-free): water_stream, sea_waves, birds, bird,
wind, cicadas, people_chatter, city_ambience, traffic, plastic_rustle, lamp_hum,
power_hum, fire.

To use real recordings, either replace the WAV with the same name, or add them in
**LocalizedSoundController → Clip Overrides** (label + one or more clips; one is
picked per emitter). `monkey` and `dog` have no placeholder, so they are skipped
with a console warning until you add a clip.

## Tuning (Inspector, LocalizedSoundController)

| Setting | Effect |
|---|---|
| Master Volume | overall level of localized sounds |
| Point / Region Min Distance | full volume inside this radius, then logarithmic falloff |
| Region Spread | how wide sea/river/forest sounds feel |
| Distance Low Pass | far sounds lose their high frequencies (air absorption) |
| Draw Gizmos | yellow spheres + labels on every emitter in the Scene view |

Volumes follow the memory's materialisation and distance forgetting
(`MemoryOpacityController.EffectiveVisibility`), and the sounds switch when the palm
menu or photo recognition changes the memory.
