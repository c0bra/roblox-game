# Crownless Idol

[Animated GLB](../crownless_idol.glb) · [Editable Blender scene](../crownless_idol.blend) · [Rendered views](../crownless_idol_views.jpg) · [Gameplay-distance playback](../crownless_idol_preview.mp4) · [Hit reaction review](../crownless_idol_hit.mp4) · [Death close view](../crownless_idol_death.mp4)

The idol stands 6.04 m tall, spans 4.55 m across the open hands, and measures 1.75 m from fingertips to rear shoulder. Height is an authoring choice. Both soles meet the ground at zero. Blender and Sculta use Z up with the jaw facing −Y. The GLB uses Y up and faces +Z.

## Reference and construction

The four 1024 × 1024 plates are in [the reference folder](../../../assets/3d_gen/crownless-idol). The mouth identifies the front, the back exposes the spine, and the asymmetric shoulder fault identifies the two profiles. It appears on the viewer’s left from the front and the viewer’s right from behind. The model preserves the stepped lintels, diagonal break above the mouth, two inclined neck supports and open basalt ring. Finger depth, unseen surfaces inside the stone joints, and the underside of the feet were inferred. [Labeled reference sheet](../crownless_idol_references.jpg)

The Sculta source builds the ring from seven fractured stones with recessed basalt at their seams. The amethyst runs through a gap in the idol’s right shoulder. The two arm pairs sit at different depths so all four hands can move. Closed solids were checked for positive volume and two incident faces per welded edge. Cleanup removed 1,120 triangles buried within the same rubble piece. The legs and torso have closed diagonal fracture faces that become visible as the stone separates. Cross-joint overlaps support the full authored range. [Sculta recipe](../crownless_idol.sculta) · [Solids baseline](../crownless_idol_solids.glb) · [Blockout](../crownless_idol_blockout.png)

The 1024 px atlas blends the plates by surface direction and visibility. The bake samples clean stone, basalt, bronze or amethyst patches where a view is occluded. A padded lossless atlas is editable separately. The GLB embeds a 411,726-byte sRGB JPEG shared by all four materials. [Atlas PNG](../crownless_idol_albedo.png) · [Bake recipe](paint.py)

## Encounter playback

| State | Clip | Mode | Visible action |
| --- | --- | --- | --- |
| Idle | `Idle` | Loop, 3.00 s | The chest opens and the four palms lift slightly. Feet stay planted. |
| Attack | `IdolsEdict` | Once, 2.167 s | The upper palms rise beside the ring, the lower arms open, then the upper pair drive down and forward. |
| Hit | `HitReact_01` | Once, 1.083 s | The crown whips sideways, the four arms flare at different angles, and the idol catches its weight with a wide left step. Both knees bend before it recovers its stance. |
| Hit | `HitReact_02` | Once, 0.75 s | Both feet brace as the idol sinks 0.52 m, turns toward the fractured right shoulder, and draws its left arms across the fault and ribs. |
| Defeat | `Death` | Once and clamp, 3.75 s | The violet shoulder gives way, both legs crack, the torso drops, and the seven crown stones tumble into the rubble. |

Idol’s Edict commits at 0.875 s (frame 21), impacts at 1.125 s (frame 27), and begins recovery at 1.417 s (frame 34). Offsets run from clip start at 24 fps. The rig also carries the offsets as glTF extras. Damage and cover evaluation belong to the encounter controller. The preview uses a 40° vertical field of view with foreground cover.

The Arena playback controller alternates `HitReact_01` and `HitReact_02` on eligible contacts in numeric order. It gives each reaction a 0.30 s window before another ordinary hit or an opening can replace it. The reaction can finish during idle. Attack telegraphs, impacts and defeat take priority. The shipped Demon encounter uses its legacy `HitReact` fallback.

The 11-joint BoneDry rig carries 34 rigid stone pieces. Each piece inherits its anatomical joint during combat. During defeat the feet stay planted while the other 32 pieces release in sequence. Convex collision bodies provide their falls and landings. Blender bakes these transforms into the GLB. Sixteen additional skinning bones let the legs flex across the joints during a hit. Their normalized weights stay within each stone fragment so the same pieces can fall independently during defeat. The right foot braces while the left lifts 0.30 m and lands 0.66 m outward and 0.31 m back at frame 9. The catch holds through frame 15. The pelvis drops 0.57 m, and the foot returns to its starting contact at frame 24. The anatomical motion ranges in degrees are below. Negative shoulder angles open either arm away from the body. [BoneDry recipe](../crownless_idol_rig.bd) · [MJCF binding and actions](bind.py) · [Stone collapse bake](collapse.py) · [Hit poses and leg solve](hit_reaction.py)

| Pivot | Range used |
| --- | --- |
| Foundation pitch / lateral lean / twist | −8 to +9 / −16 to +23 / −27 to +23 |
| Waist / neck | −27 to +32 / −18 to +17 |
| Upper shoulder / elbow hinges | −61 to +24 / −37 to +46 |
| Lower shoulder / elbow hinges | −63 to +6 / −32 to +3.2 |

## Asset costs and verification

| Stage | GLB bytes | Stored meshes | Mesh instances | Drawn triangles |
| --- | ---: | ---: | ---: | ---: |
| Sculta solids | 330,816 | 75 | 89 | 10,654 |
| Cleaned | 333,052 | 83 | 88 | 9,534 |
| Textured | 831,060 | 1 | 1 | 9,534 |
| Skinned and animated | 1,317,128 | 1 | 1 | 9,534 |

The final mesh has four material primitives, 11,182 exported vertices after UV and normal splits, and a single skin. Each primitive carries UVs, joint indices and weights. The model fits the Arena’s 3.5 MB boss transfer budget.

A fresh Blender scene reimports the GLB and plays each zero-based clip. Across 263 sampled frames, 177 source surface points per frame matched the exported mesh within 0.004 mm. Checks cover idle seam pose and velocity, support-foot contact, swing-foot lift and replant, closed fracture seams through knee flexion, parent–child mesh contact at the tested extremes, switches from attack to catch step to shoulder guard to defeat, and each exported rubble piece matching its baked collision motion on every frame. The final pile measures 6.42 × 3.56 m and stands 1.49 m tall. The last eight frames hold the settled pile. Switching back to idle restores the standing idol. The reel and view sheet use the reimported GLB. [Playback checks](review.py)

## Rebuild

Run from the repository root with Sculta 0.4.6 installed in `.sculta`, Blender 5.2, BoneDry 0.2.0, FFmpeg, and Python with NumPy, SciPy and Pillow. Set `BONEDRY_BIN` and `BLENDER_BIN` if the executables are outside PATH. On macOS the script also recognizes the standard Blender application path.

```sh
python3 .sculta/models/crownless_idol_source/rebuild.py
```

The command uses the saved Sculta and BoneDry recipes. It rebuilds the model, atlas, packed Blender scene and previews. Set `IDOL_STAGE` to a scratch directory to retain intermediate GLBs, per-frame renders, the MJCF, and an isolated shaded and wireframe arm comparison. To regenerate the two recipes after editing their tracing landmarks, run `python3 .sculta/models/crownless_idol_source/forms.py` first.
