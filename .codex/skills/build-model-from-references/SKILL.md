---
name: build-model-from-references
description: Build or revise a low-poly game model from reference images using Sculta and Blender. Use for a reference-textured GLB, including BoneDry rigging and encounter-specific animation when the asset needs to move.
---

# Build a model from references

Start with the requested asset and its reference folder. Deliver a self-contained GLB, editable sources, and a preview of the exported asset at player-camera distance. For a static prop, finish after texturing and export review. For a boss, carry the model through rigging and playback review in the same pass. Run commands from the repository root.

## Read the references and plan the moving parts

Make a labeled contact sheet. Determine each view from landmarks such as eyes, seams, or feet. In the beetle set, the image labeled “right” supplied frontal abdomen detail while “left” showed the flank. Record the source paths, dimensions in meters, front and up axes, ground contacts, and any details inferred from missing views. Use geometry for features that affect the silhouette or move independently. Reserve grooves, paint, and mottling for the texture. For Arena assets, check the camera and asset budgets. [Beetle PNGs](../../../assets/3d_gen/beetles) · [Art direction](../../../ART_DIRECTION.md) · [Arena production contract](../../../roblox/web/DESIGN.md#9-arena-v2-production-contract)

Choose the motion set **before placing joints or trimming faces**. Honor the requested clips and any names the runtime already consumes. Otherwise derive the signature attack from the boss's anatomy, arena, and what the player can see over cover. A hanging bell might need a suspension pivot for a sweeping attack. Consider a looping `Idle`, a quick `HitReact`, and a settling `Death` only where the encounter uses those states. A boss that retreats might need an exit instead. Record a visible action and playback mode for each chosen state. [Example state mapping](../../../roblox/web/DESIGN.md#selected-boss-and-animation-semantics)

## Build the Sculta solids

Check `.sculta/node_modules/.bin/sculta --version`. This project pins Sculta 0.4.6. If the local installation is missing, restore it from the project lockfile with `npm ci --prefix .sculta --ignore-scripts`. Save the meter-scale recipe in `.sculta/models/<slug>.sculta`. Give parts stable names and reuse source meshes for repeated shapes. With Sculta MCP, evaluate the saved source with `strict: true` and export with `scene: true`. Its project-relative export directory is `.sculta/models/`. For the CLI, set `slug` to the asset's file stem and run:

```sh
model_dir=.sculta/models
.sculta/node_modules/.bin/sculta eval --strict --scene \
  --out "$model_dir/${slug}_solids.glb" --render "$model_dir/${slug}_blockout.png" \
  "$model_dir/$slug.sculta"
```

- Block out the silhouette at gameplay distance. Use coarse profiles, adding rings where they change the outline or support deformation. Shape flush armor directly into the shell cross-section. A separate plate needs a visible edge and enough thickness to stay clear of its host.
- Check mirrored bounds and winding. Sculta's `mirror(x)` can include both sides. To create just the counterpart to an existing part, use `L_part = R_part | scale(-1,1,1)` and check the exported normals.
- Inspect the bounds, part count, watertightness, and non-manifold edges of the closed solids. Orbit both flanks and the underside under grazing light. Compare shaded and wireframe views of an isolated part and count its triangles. Flat panels can show triangulation diagonals, while a small rounded joint can account for most of a leg's cost. Keep this export as the cleanup baseline.

## Trim hidden faces and preserve mesh sharing

1. Drop wholly buried parts within a rigid assembly. Compute all face-removal masks in world space against the **original closed hosts**, before editing meshes. Remove only triangles wholly enclosed by a host throughout the intended motion. Keep boundary-crossing and touching triangles.
2. At a rotating spherical joint, a triangle inside the joint's inscribed sphere stays covered when rotated about its center. Elsewhere, keep enough overlap for the intended bend. Pose each chain at rest and at both extremes, carrying its descendants with it. Check the assembled export for open sockets, gaps, and exposed interiors. A trimmed part can be open where another part covers it.
3. Preserve surviving winding, corner normals, material assignments, and UVs. Cache the trimmed mesh by **source mesh identity and exact removed-face set** so identical results share geometry across transforms. When merging different sources, also compare positions, normals, indices, UVs, and materials. Keep distinct variants where artwork or deformation data differs. [Beetle exporter and pose checks](../../../.sculta/models/export_beetle.py)

Measure GLB bytes, stored meshes, mesh instances, and triangles drawn in the default scene at the solids, cleanup, texture, and animation stages. The bundled inspector accepts one or more triangle-list GLBs. If cleanup increases file size, compare mesh reuse, position and normal counts, index storage, and JSON size. After painting, also check UV splits and embedded image bytes.

```sh
node .codex/skills/build-model-from-references/scripts/inspect-glb.mjs \
  "$model_dir/${slug}_solids.glb" "$model_dir/$slug.glb"
```

## Texture the cleaned mesh

Unwrap distinct meshes into a padded atlas and share UVs where repeated parts use the same artwork. Start at the project's 1024 px texture budget and compare detail at gameplay distance before increasing it. Match reference patches by anatomy and material. Crop out backgrounds, neighboring limbs, and cast shadows. Align patterns along limb axes, place facial markings against identifiable landmarks, and blend flank and rear samples across the shell. Check mirrored markings from both sides.

Bake to the atlas using the surface position at each UV texel to sample the selected reference patch. Extend edge colors into island padding. Preserve the lossless atlas and its mapping or bake recipe. Set base color to sRGB, tune metallic and roughness under viewer lighting, and subdue painted highlights that look fixed as the model rotates. Embed a compressed runtime image that preserves any required transparency. [Worked atlas](../../../.sculta/models/crystal_beetle_albedo.png) · [Textured front and side views](../../../.sculta/models/crystal_beetle_low_skinned_views.jpg)

## Rig a moving model with BoneDry

Place the body root, parent chains, joint anchors, axes, and limits against the finished model in its meter-scale, Z-up authoring coordinates. Choose hinges or multi-axis joints from the motion plan. Save the rig as a `.bd` recipe. BoneDry proxy shapes locate the links during rigging. Keep the textured mesh as the visible asset. The beetle used BoneDry v0.2.0. When acquiring that release, verify the archive for the host architecture against the published checksums. [BoneDry release](https://github.com/wrong-nebula/bonedry/releases/tag/v0.2.0) · [Beetle rig recipe](../../../.sculta/models/crystal_beetle_rig.bd)

```sh
rig_stage=$(mktemp -d)
"${BONEDRY_BIN:-bonedry}" eval --strict --deny-warnings \
  --out "$rig_stage/rig.mjcf" "$model_dir/${slug}_rig.bd"
```

Adapt the Blender binding script to the new anatomy. Read parent transforms, local anchors, axes, limits, and angle units from the MJCF. Accumulate transforms into armature space and test a positive bend on both mirrored sides. Preserve rest transforms and the packed atlas. Bind rigid pieces to one bone at weight 1.0 and use normalized blend weights for flexible regions. Check that every deforming vertex has weights. [Beetle binding script](../../../.sculta/models/rig_crystal_beetle.py)

Run the adapted bridge with Blender 5.2 using `blender -b --factory-startup --python-exit-code 1 -P "$binding_script"`. Flex each chain, check contacts in both directions, then compare the rest pose with the textured baseline. Reimport a test GLB to verify the rig moves the mesh and the texture follows. If a simulated loop drifts, key motion against the validated pivots. Keep diagnostic clips in the working file.

## Animate for the encounter

Give each chosen state a named action. For a loop, match pose and velocity across the seam and check planted-foot drift in world space. For a hit, make recoil readable and settle into a transition pose. For a terminal defeat, land the body, settle its weight, and tell the runtime to play once and clamp at the final pose.

Keep fixed windup, strike, and recovery in one attack clip. Split out a hold only when gameplay needs to wait a variable number of beats. Stage the anticipation in the upper silhouette if cover hides the feet. Record commit, impact, and recovery offsets from clip start in seconds and, when relevant, authored beats. Animate body-attached cues in the GLB. The engine owns traveling effects, damage, arena hazards, and cover checks. Create separate VFX assets only when requested. [Boss attack lifecycle](../../../BOSS_ENCOUNTERS.md#9-boss-attack-lifecycle)

Put skeleton actions and matching attachment or shape-key actions on identically named NLA tracks across their owners. Key cues back to their dormant state on transitions and bake constrained motion. Export the rig, visible mesh, and attached cues into one GLB with independently selectable, zero-based clips. Exclude preview scenery, proxies, and diagnostic actions.

## Review and deliver the exported GLB

- Open it in a fresh scene or the target viewer. Check scale, orientation, ground contact, embedded images, UVs on all textured primitives, grazing-light shading, seams, and the underside. Use **View → Frame Selected** to frame a small object in Blender. Save a framed editable scene with its textures packed.
- Read back skin joint counts, joint and weight attributes, clip names, and durations. Play every exported clip individually. Scrub the authored contacts and recoveries, interrupt charged attacks, loop cyclic clips, and inspect terminal poses. Compare attachment and morph motion to the source at those frames. A named clip can survive export with a flattened cue track.
- Deliver the GLB, editable model and texture sources, rig recipe and binding steps where applicable, and the rebuild command or recipe. Show front and side renders and a labeled gameplay-distance playback preview for each clip, with representative cover where relevant. Report scale, inferred details, asset costs, tested joint ranges, and state-to-clip mapping with playback modes and attack offsets. Use the same camera and lighting for before/after revisions.

The crystal beetle is a worked example. Its static export kept 3,580 scene triangles while restoring sharing cut its GLB from 155,480 to 145,340 bytes. Its combat export used 19 bones and three attached crown spikes. Its own clip set was `Idle`, `Stomp`, `HitReact`, and `Death`. Its stomp committed at 1.75 s, landed at 2.21 s, and entered recovery at 2.58 s. [Sculta source](../../../.sculta/models/crystal_beetle_low.sculta) · [Combat GLB](../../../.sculta/models/crystal_beetle_combat.glb) · [Editable actions](../../../.sculta/models/crystal_beetle_combat.blend) · [Exported clip preview](../../../.sculta/models/crystal_beetle_combat_preview.mp4)
