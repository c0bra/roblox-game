---
name: build-model-from-references
description: Build or revise a low-poly game model from reference images using Sculta and Blender. Use for a reference-textured GLB, including BoneDry rigging and encounter-specific animation when the asset needs to move.
---

# Build a model from references

Start with the requested asset and its reference folder. Deliver a self-contained GLB, editable sources, and a preview of the exported asset at player-camera distance. For a static prop, finish after texturing and export review. For a boss, carry the model through rigging and playback review in the same pass. Run commands from the repository root.

## Read the references and plan the moving parts

Make a labeled contact sheet. Determine each view from landmarks such as eyes, seams, or feet. In the beetle set, the image labeled “right” supplied frontal abdomen detail while “left” showed the flank. Record the source paths, dimensions in meters, front and up axes, ground contacts, and any details inferred from missing views. Use geometry for features that affect the silhouette or move independently. Reserve grooves, paint, and mottling for the texture. For Arena assets, check the camera and asset budgets. [Beetle PNGs](../../../assets/3d_gen/beetles) · [Art direction](../../../ART_DIRECTION.md) · [Arena production contract](../../../roblox/web/DESIGN.md#9-arena-v2-production-contract)

Choose the motion set **before placing joints or trimming faces**. Honor the requested clips and any names the runtime already consumes. Otherwise derive the signature attack from the boss's anatomy, arena, and what the player can see over cover. A hanging bell might need a suspension pivot for a sweeping attack. Consider a looping `Idle`, a quick `HitReact_01`, and a settling `Death` only where the encounter uses those states. A boss that retreats might need an exit instead. Record a visible action and playback mode for each chosen state. [Example state mapping](../../../roblox/web/DESIGN.md#selected-boss-and-animation-semantics)

### Name animation clips

Use PascalCase for a gameplay action. A unique action keeps its name, such as `Idle`, `Death`, or `IdolsEdict`. Give interchangeable takes of the same action a numbered suffix starting at `_01`, padded to at least two digits. Name the first ordinary hit `HitReact_01` even when it ships alone. Add `HitReact_02` for the second take and keep existing numbers stable when adding more.

Both takes map to the same gameplay event, `hit`. Put pose descriptions such as “catch step” and “shoulder guard” in the clip notes and preview captions. Use a descriptive family such as `HitReact_Front_01` only when gameplay explicitly selects for that condition. Arena cycles ordinary numbered hits in numeric order and accepts bare `HitReact` as a fallback for older models.

Match the case and suffix across the Blender rig action, NLA track, exported GLB clip, and state-to-clip mapping. Use the same NLA track name for accompanying attachments and shape keys. Verify the names in the reimported GLB and trigger consecutive hits to check selection and wraparound.

## Choose the delivery paths

For a new or revised Arena V2 model, use its existing asset ID or choose a lowercase, hyphenated ID such as `crownless-idol`. Store the following files under `roblox/assets/arena_v2/`. [Arena asset workspace](../../../roblox/assets/arena_v2/README.md)

| Path under the workspace | Contents |
| --- | --- |
| `source/<asset-id>/` | Editable Blender file, Sculta and BoneDry recipes, rebuild scripts and instructions, and applicable license evidence |
| `texture/<asset-id>/` | Editable texture sources and lossless atlas |
| `preview/<asset-id>/` | Selected stills, contact sheets, and motion previews |
| `output/<asset-id>.glb` | Finished self-contained GLB |
| `manifests/<asset-id>.json` | Origin, redistribution permissions, source and preview paths, export path and SHA-256, and any gameplay-to-clip mapping |

Use the [asset manifest template](../../../roblox/assets/arena_v2/manifests/asset-origin.template.json) and record the actual rights for the asset and its references. Follow the workspace rules for restricted sources. Link existing reference images from the rebuild instructions. For assets outside Arena V2, follow the owning project's source and export layout.

## Build the Sculta solids

Check `.sculta/node_modules/.bin/sculta --version`. This project pins Sculta 0.4.6. If the local installation is missing, restore it from the project lockfile with `npm ci --prefix .sculta --ignore-scripts`. Save the meter-scale recipe in the asset’s source folder. Give parts stable names and reuse source meshes for repeated shapes. With Sculta MCP, evaluate the saved source with `strict: true` and export with `scene: true`. Its default export directory, `.sculta/models/`, is a staging area for reproducible solids, blockouts, and trial exports. For the CLI, set `slug` to the Arena asset ID and run the following from the repository root. Adapt the source and delivery paths for other projects.

```sh
arena_dir=roblox/assets/arena_v2
source_dir="$arena_dir/source/$slug"
final_glb="$arena_dir/output/$slug.glb"
stage_dir=".sculta/models/$slug"
mkdir -p "$stage_dir"
.sculta/node_modules/.bin/sculta eval --strict --scene \
  --out "$stage_dir/${slug}_solids.glb" --render "$stage_dir/${slug}_blockout.png" \
  "$source_dir/$slug.sculta"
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
  "$stage_dir/${slug}_solids.glb" "$final_glb"
```

## Texture the cleaned mesh

Unwrap distinct meshes into a padded atlas and share UVs where repeated parts use the same artwork. Start at the project's 1024 px texture budget and compare detail at gameplay distance before increasing it. Match reference patches by anatomy and material. Crop out backgrounds, neighboring limbs, and cast shadows. Align patterns along limb axes, place facial markings against identifiable landmarks, and blend flank and rear samples across the shell. Check mirrored markings from both sides.

Bake to the atlas using the surface position at each UV texel to sample the selected reference patch. Extend edge colors into island padding. Preserve the lossless atlas and its mapping or bake recipe. Set base color to sRGB, tune metallic and roughness under viewer lighting, and subdue painted highlights that look fixed as the model rotates. Embed a compressed runtime image that preserves any required transparency. [Worked atlas](../../../.sculta/models/crystal_beetle_albedo.png) · [Textured front and side views](../../../.sculta/models/crystal_beetle_low_skinned_views.jpg)

## Rig a moving model with BoneDry

Place the body root, parent chains, joint anchors, axes, and limits against the finished model in its meter-scale, Z-up authoring coordinates. Choose hinges or multi-axis joints from the motion plan. Save the rig as a `.bd` recipe. BoneDry proxy shapes locate the links during rigging. Keep the textured mesh as the visible asset. The beetle used BoneDry v0.2.0. When acquiring that release, verify the archive for the host architecture against the published checksums. [BoneDry release](https://github.com/wrong-nebula/bonedry/releases/tag/v0.2.0) · [Beetle rig recipe](../../../.sculta/models/crystal_beetle_rig.bd)

```sh
rig_stage=$(mktemp -d)
"${BONEDRY_BIN:-bonedry}" eval --strict --deny-warnings \
  --out "$rig_stage/rig.mjcf" "$source_dir/${slug}_rig.bd"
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

### Complete Arena delivery

Export the finished GLB directly to `output/<asset-id>.glb`, or move the reviewed export there if the tool writes to staging. When revising a model that lives in `.sculta/models/`, move its maintained files to the paths above and update rebuild scripts, Blender file references, and documentation together. Run the rebuild from the documented source path using a fresh staging directory, inspect the delivered GLB, and record its SHA-256 in the manifest. Keep reproducible solids and trial exports in staging.

When integrating the asset into the browser and the manifest permits browser delivery, copy the finished GLB to `roblox/web/public/assets/arena/models/<asset-id>.glb`. Verify that its SHA-256 matches the delivered file and that the runtime loads it. At handoff, link the canonical files and use `git ls-files -- <paths>` and `git status --short --untracked-files=all -- <paths>` to distinguish tracked deliverables from new files that still need adding. Check any missing path with `git check-ignore -v -- <path>`.

The crystal beetle is a legacy worked example. Its static export kept 3,580 scene triangles while restoring sharing cut its GLB from 155,480 to 145,340 bytes. Its combat export used 19 bones and three attached crown spikes. Its legacy clip set was `Idle`, `Stomp`, `HitReact`, and `Death`. Its stomp committed at 1.75 s, landed at 2.21 s, and entered recovery at 2.58 s. [Sculta source](../../../.sculta/models/crystal_beetle_low.sculta) · [Combat GLB](../../../.sculta/models/crystal_beetle_combat.glb) · [Editable actions](../../../.sculta/models/crystal_beetle_combat.blend) · [Exported clip preview](../../../.sculta/models/crystal_beetle_combat_preview.mp4)
