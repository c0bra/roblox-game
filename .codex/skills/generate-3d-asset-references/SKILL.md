---
name: generate-3d-asset-references
description: Generate matching single-view reference PNGs for image-to-3D reconstruction of game characters, creatures, and props. Use for a clean front image and separate rear and side views, like the crystal beetle reference set.
---

# Generate 3D asset references

Use the user's image generator if specified. Otherwise use `$imagegen`. Each request should produce a single image. For alternate views, attach the approved front so every view uses the same design.

## Establish the front view

If the user selects an existing front reference, use that image after checking its pose, framing, and readable geometry. An approved JPEG can serve as the front reference. When a PNG is needed for the reference set, save a PNG copy of the approved image.

For a new front, start with the [shared character prompt](../../../prompts/nano_banana_character_image.md) and replace `[DESCRIPTION HERE]` with the user's asset description. Use the template with the selected generator. For props, adapt the pose and anatomy language to the object's shape. Follow any style the user specifies and use the [game-wide art direction](../../../ART_DIRECTION.md#applying-the-pillars-across-the-game) for unspecified details.

For a new boss, follow the written [boss guidance](../../../ART_DIRECTION.md#bosses). Use the current boss brief for proportions, anatomy, materials, palette, and signature features.

Keep the template's single square frame, centered full asset, level frontal camera, pure white background, and neutral lighting. Check that each major part reads as a solid form before using the image for other views. Review generated bosses for believable weight, varied edge profiles, and distinct materials. If the result reads as a toy, revise the forms, edge profiles, or material shading causing that effect.

## Generate the other views

By default, make one PNG each for the rear, left profile, and right profile. Make only the angles the user requested if they specified a subset. Generate each in a separate image request. Use the asset's own left and right and describe the visible flank explicitly:

- **Back** — camera directly behind the asset, 180° from the front. The asset faces away from the camera.
- **Left** — camera directly at the asset's left flank, 90° from the front. Its front points toward image left.
- **Right** — camera directly at the asset's right flank, 90° from the front. Its front points toward image right.

Attach the approved front as the design and rendering reference in every request and use the view prompt below on its own. Add an approved adjacent view if it clarifies a hidden joint, seam, or attachment. Generate both profiles directly so asymmetrical details stay on the correct side.

```text
Generate one [view and direction from the list above] of the exact asset in the attached reference. Move only the camera. Keep the asset in the same neutral pose and preserve its proportions, appendage count and attachments, surface details, colors, and asymmetry. Continue existing forms and materials consistently across surfaces hidden in the front view.

Use the same square crop, apparent scale, generous margins, level camera at the asset's vertical center, pure white background, and soft neutral lighting. Show one full asset from one angle. Keep the frame free of floors, shadows, labels, extra objects, and panels.
```

## Review and save

Compare each PNG with the front and its neighboring views. Confirm the angle from physical landmarks such as the face, feet, seams, and appendage roots. Check that the whole asset fits, anatomy and attachments line up across views, and side-specific features stay on the correct flank. Regenerate the affected view when an angle or geometry drifts.

Save accepted outputs as `front.png`, `back.png`, `left.png`, and `right.png` under `assets/3d_gen/<asset-slug>/` unless the user specifies a destination. Use the [beetle set](../../../assets/3d_gen/beetles) as a reference for the deliverable. For 3D conversion, hand the PNGs off to [$build-model-from-references](../build-model-from-references/SKILL.md).
