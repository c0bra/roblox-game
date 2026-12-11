import { readFileSync } from "node:fs";

function inspectGlb(path) {
  const bytes = readFileSync(path);
  if (
    bytes.length < 20 ||
    bytes.toString("ascii", 0, 4) !== "glTF" ||
    bytes.readUInt32LE(4) !== 2 ||
    bytes.readUInt32LE(8) !== bytes.length ||
    bytes.toString("ascii", 16, 20) !== "JSON"
  ) {
    throw new TypeError(`${path}: expected a glTF 2.0 binary file`);
  }
  const jsonEnd = 20 + bytes.readUInt32LE(12);
  if (jsonEnd > bytes.length) throw new RangeError(`${path}: truncated JSON chunk`);
  const gltf = JSON.parse(bytes.toString("utf8", 20, jsonEnd));
  const pending = [...(gltf.scenes[gltf.scene ?? 0].nodes ?? [])];
  let meshInstances = 0;
  let sceneTriangles = 0;
  while (pending.length) {
    const node = gltf.nodes[pending.pop()];
    pending.push(...(node.children ?? []));
    if (node.mesh === undefined) continue;
    const instanceAttributes = node.extensions?.EXT_mesh_gpu_instancing?.attributes;
    const copies = instanceAttributes
      ? gltf.accessors[Object.values(instanceAttributes)[0]].count
      : 1;
    meshInstances += copies;
    for (const primitive of gltf.meshes[node.mesh].primitives) {
      if ((primitive.mode ?? 4) !== 4) {
        throw new TypeError(`${path}: expected triangle-list primitives`);
      }
      const corners = gltf.accessors[primitive.indices ?? primitive.attributes.POSITION].count;
      sceneTriangles += copies * (corners / 3);
    }
  }
  const clips = (gltf.animations ?? []).map(({ name, samplers }) => {
    const times = samplers.map(({ input }) => gltf.accessors[input]);
    const first = Math.min(...times.map(({ min }) => min[0]));
    const last = Math.max(...times.map(({ max }) => max[0]));
    return { name, seconds: Number((last - first).toFixed(3)) };
  });
  return {
    path,
    bytes: bytes.length,
    storedMeshes: gltf.meshes?.length ?? 0,
    meshInstances,
    sceneTriangles,
    jointsPerSkin: (gltf.skins ?? []).map(({ joints }) => joints.length),
    clips,
  };
}

const paths = process.argv.slice(2);
if (!paths.length) {
  console.error("Usage: node inspect-glb.mjs <model.glb> [model.glb ...]");
  process.exitCode = 1;
}
for (const path of paths) {
  console.log(JSON.stringify(inspectGlb(path)));
}
