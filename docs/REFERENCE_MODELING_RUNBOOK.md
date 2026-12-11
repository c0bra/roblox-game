# Modeling a game asset from reference images

Use this runbook to take a folder of reference images through Sculta and Blender to a textured, self-contained GLB in one request. The artist's first review should be of the exported model. Iterate locally on silhouette, intersections, topology and texture until the checks below pass.

## The one-shot prompt

> Follow `docs/REFERENCE_MODELING_RUNBOOK.md`. Build **<asset name>** from **<reference folder>** as a low-poly game model. Use the images for its shape and painted surface detail. Choose sensible scale and budgets for its role, and state your assumptions. Deliver the textured GLB, editable sources, and renders of the actual export from the front and side. Report triangles, mesh sharing, file size, and any limitations.

The asset name and folder are enough to start. Add a target height, gameplay camera, transfer budget, rig or animation requirement when it matters. By default, deliver a static model with separately named moving parts and tested joint clearances. For an Arena asset, use the scoped [production contract](../roblox/web/DESIGN.md#9-arena-v2-production-contract) and [art direction](../ART_DIRECTION.md).

## 1. Read the images before choosing the primitives

Make a labeled contact sheet of every reference. Identify the actual viewpoints from landmarks such as eyes, feet, seams or handles. Pick a primary silhouette and decide which image describes each disputed region. In the [beetle references](../assets/3d_gen/beetles), the image labeled “right” supplied frontal abdomen detail, while “left” showed the broad side armor.

Write down the intended dimensions in meters, the front and up axes, the ground contact points, the major masses, and the joints that move relative to one another. Mark which features need geometry: a hole through the silhouette, a crystal crown, or a bendable knee. Put surface-only details such as grooves, mottling, and paint into the texture budget. Keep the source image paths and note which features you inferred where a view was missing.

## 2. Build and inspect the complete Sculta scene

Run from the repository root. This checkout uses Sculta 0.4.6 and Blender 5.2. Check `.sculta/node_modules/.bin/sculta --version` first. If dependencies are missing and the local lockfile is present, restore the pinned CLI with `npm ci --prefix .sculta --ignore-scripts`.

Save the modeling recipe as `.sculta/models/<slug>.sculta` before relying on MCP session state. For the current project install, the Sculta MCP server resolves relative exports inside `.sculta/models/`. Use strict evaluation, set meters explicitly, and give each exported part a stable name. Group parts by function. Use a shared source mesh for repeated shapes when their geometry, UVs and materials can match.

- Block out the silhouette at gameplay distance. Use coarse revolved profiles for limbs and joints. Each extra profile ring should contribute a visible change in shape or support a bend.
- For a feature integral to a shell, shape the cross-section or cut a plane into the shell itself. If a separate plate is intentional, give it a continuous visible border and thickness. Orbit under a bright grazing light to catch a plate repeatedly disappearing beneath its host.
- Check left and right bounds on a mirrored pair. Sculta's `mirror(x)` can include both sides in the result. When the right part already exists and you need only its counterpart, use `L_part = R_part | scale(-1,1,1)` and verify the winding.

With MCP, evaluate the saved source with `strict: true` and export with `scene: true`. The equivalent CLI command below runs from the repo root. Set `slug` to the new asset's file stem. The solids export is also the baseline for measuring cleanup.

```sh
slug=crystal_beetle_low
model_dir=.sculta/models
.sculta/node_modules/.bin/sculta eval --strict --scene \
  --out "$model_dir/${slug}_solids.glb" \
  --render "$model_dir/${slug}_blockout.png" \
  "$model_dir/$slug.sculta"
```

Check the reported bounds, part count, watertightness, and non-manifold edges. Inspect the whole model from front, rear, both sides, and underneath. Capture a shaded close-up and wireframe of the most complex small part. Count that part's triangles independently: on the beetle, the smooth knee and foot cost much more than the prominent shin panels. Wireframe also shows diagonal edges across flat panels and rear-facing geometry.

## 3. Remove hidden geometry and keep the joints covered

Work from the closed Sculta solids. Keep a baseline export and use an asset-specific Blender export pass for the game mesh. The [beetle exporter](../.sculta/models/export_beetle.py) is a local worked example. Its part names, rigid groups and joint lookup are specific to the beetle.

1. Remove a whole part from the source when it sits entirely inside a fixed neighbor. A fully enclosed belly band cost the beetle 72 triangles and contributed nothing to its silhouette.
2. Trim faces in world space against the **original, closed** host meshes. Compute all removal masks before editing any mesh. Within a rigid group, delete a triangle when it lies wholly inside a host and does not cross or touch the boundary. Preserve partially exposed triangles. A face hidden by the neutral pose alone may become visible during motion.
3. Preserve joint overlap across the intended range. For a spherical joint centered on its pivot, a convex triangle whose vertices all lie inside the joint's inscribed sphere stays covered as it rotates about that pivot. For other joints, retain the overlap and test the actual motion. Preserve corner normals, winding, UVs if present, and material assignments on surviving faces.
4. Test all appendages at rest and at both extremes. Rotate each limb chain about its anatomical pivots, carrying the foot with the lower leg. Inspect the sockets and verify contact between neighboring pieces. The beetle test used hips at ±25°, knees at ±55°, and ankles at ±30°. Choose the new asset's range from its motion brief. Pose tests demonstrate clearance; a delivered rig or clip requires separate verification.

Watertightness applies to the source solids. A trimmed runtime part may have an opening entirely covered by a neighbor; inspect the assembled export in motion for visible holes.

## 4. Preserve mesh sharing and measure the GLB

Cache each trimmed result by **source mesh identity and exact removed-face set**. Instances with that same key can reuse the resulting mesh while keeping independent transforms. Equal triangle counts alone do not establish that two meshes match. If comparing different source meshes, compare positions, corner normals, UVs, indices and materials before merging. Unique painted UVs may justify a new mesh variant.

Record GLB bytes, stored meshes, mesh instances and scene triangles after cleanup and again after texturing. For these static triangle-list exports, this read-only command accepts one or more GLBs and counts from the default scene:

```sh
node - .sculta/models/crystal_beetle_low.glb .sculta/models/crystal_beetle_low_skinned.glb <<'JS'
const fs = require("node:fs");
for (const path of process.argv.slice(2)) {
  const bytes = fs.readFileSync(path);
  const json = JSON.parse(bytes.toString("utf8", 20, 20 + bytes.readUInt32LE(12)));
  const pending = [...json.scenes[json.scene ?? 0].nodes];
  let instances = 0, triangles = 0;
  while (pending.length) {
    const node = json.nodes[pending.pop()];
    pending.push(...(node.children ?? []));
    if (node.mesh === undefined) continue;
    instances++;
    for (const p of json.meshes[node.mesh].primitives) {
      if ((p.mode ?? 4) !== 4) throw Error("Expected triangle-list primitives");
      triangles += json.accessors[p.indices ?? p.attributes.POSITION].count / 3;
    }
  }
  console.log({path, bytes: bytes.length, meshes: json.meshes.length, instances, triangles});
}
JS
```

If bytes rise after triangle removal, compare mesh reuse, stored position and normal counts, index bytes, and JSON chunk lengths. After texturing, also account for UV seams and embedded image bytes. A model can draw fewer triangles while storing more vertex data.

## 5. Paint the low-poly model from the references

Unwrap the **cleaned mesh**. Pack the UV islands of distinct meshes together with padding at the intended texture resolution. Retain shared UVs for repeated parts that use the same artwork. Start at 1024 px under the project's art direction; compare at the intended viewing distance before choosing a larger atlas.

1. Assign image regions by anatomy and material: shell, shin, joint, eye, crystal, trim. Exclude the reference background, adjacent limbs and cast shadows from each sample. Taper the crop for tapered features such as crystal tips.
2. Map those regions using local coordinates. For a limb, run texture length along its joint-to-joint axis. For a shell, align the frontal markings to the brow and seam; use the lateral image across the flank and blend toward the rear image over the back. Inspect both mirrored sides for reversed markings and stretching.
3. Bake the color into the UV atlas. One reproducible method is to rasterize each UV triangle, interpolate the corresponding surface position at each covered texel, and sample the assigned image region there. Extend island-edge colors into padding to prevent pale seams when viewed at a distance. Save the lossless atlas and the mapping or bake recipe with the editable sources.
4. Use the atlas as sRGB base color. Tune roughness and metallic response for each material under the same light. Subdue strong painted highlights that would otherwise appear to stay fixed as the model rotates. Embed a compressed copy of the atlas in the GLB and check the result for visible compression artifacts.

## 6. Review the file the user will open

Import the **final GLB into a fresh scene**. Check that every textured primitive has UVs, the referenced image is embedded, all parts and materials appear, and the model stands at the intended scale. Orbit under viewer lighting to inspect seams, shading, mirrored normals and the underside. Use the target viewer when available. Save the editable Blender scene with the atlas packed and the model framed. **View → Frame Selected** recovers a tiny model in the viewport.

Deliver the self-contained GLB, editable Sculta and Blender sources, lossless atlas, relevant rebuild steps, and front and side renders from the final GLB. For a revision, render before and after with the same camera, crop and lighting. Report measured counts, tested motion range, any inferred reference details, and the actual rig or animation status. If a defect shows up in the viewer, fix its source and repeat the export check.

### Worked example from this checkout

The crystal beetle finished at **3,580 scene triangles, 78 mesh instances and 59 stored meshes**. Restoring sharing reduced the geometry GLB from **155,480 to 145,340 bytes** at the same triangle count. Its textured variant used a **2048 × 2048 embedded JPEG** and measured **1,190,912 bytes**. These are comparison points for a boss of this complexity.

[Sculta source](../.sculta/models/crystal_beetle_low.sculta) · [Lossless atlas](../.sculta/models/crystal_beetle_albedo.png) · [Final GLB](../.sculta/models/crystal_beetle_low_skinned.glb) · [Front and side review](../.sculta/models/crystal_beetle_low_skinned_views.jpg)
