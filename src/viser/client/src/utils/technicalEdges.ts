// Edge extraction for the technical (CAD-like) render.
//
// The lines of a technical drawing are computed from the mesh itself rather
// than detected in screen space, which keeps them crisp, stable and cheap:
//
// - HARD edges are always drawn: open borders, non-manifold edges, and
//   creases (adjacent faces meeting at more than the crease angle).
// - SMOOTH edges lie inside a curved surface. They are only drawn when they
//   are on the silhouette, i.e. when one adjacent face points towards the
//   camera and the other away. That test runs in the vertex shader, from the
//   two face normals stored per edge.
// - Edges between coplanar faces can never be on a silhouette and are
//   dropped, so flat CAD faces cost nothing.

import * as THREE from "three";

/** Marker set in `userData` of the edge meshes, for the passes that must
 * leave them out (ambient occlusion G-buffer). */
export const TECHNICAL_EDGES = "viserTechnicalEdges";

/** Above this triangle count only the hard edges are kept. */
export const MAX_SILHOUETTE_TRIANGLES = 1_000_000;

/** Adjacent faces closer than this (cosine of the angle between normals) are
 * coplanar: their shared edge is dropped. About 0.08 degrees. */
const COPLANAR_COS = 1 - 1e-6;

/** Cells per axis of the grid that welds vertices by position. */
const WELD_CELLS = 131071; // 17 bits per axis: the key stays below 2^53.
const WELD_OFFSET = 1000.317;

export type TechnicalEdgeData = {
  /** Number of edges. */
  count: number;
  /** Number of always-drawn edges among them. */
  hardCount: number;
  /** Edge end points in the mesh's local frame, 3 floats per edge. */
  starts: Float32Array;
  ends: Float32Array;
  /** Normals of the two adjacent faces, as normalized int16, 3 per edge. Both
   * are zero for hard edges, which marks them as always drawn. */
  normalsA: Int16Array;
  normalsB: Int16Array;
};

/** Vertex positions as a plain xyz array (a copy only when needed). */
function flatPositions(
  attribute: THREE.BufferAttribute | THREE.InterleavedBufferAttribute,
): ArrayLike<number> {
  const plain = attribute as THREE.BufferAttribute;
  if (
    (attribute as THREE.InterleavedBufferAttribute)
      .isInterleavedBufferAttribute !== true &&
    plain.itemSize === 3 &&
    !plain.normalized
  ) {
    return plain.array;
  }
  const out = new Float32Array(attribute.count * 3);
  for (let i = 0; i < attribute.count; i++) {
    out[3 * i] = attribute.getX(i);
    out[3 * i + 1] = attribute.getY(i);
    out[3 * i + 2] = attribute.getZ(i);
  }
  return out;
}

/**
 * Extract the edges to draw for a triangle mesh.
 *
 * Vertices are welded by position first: meshes often carry duplicated
 * vertices along creases and seams (split normals, UVs), which would
 * otherwise read as open borders.
 *
 * @param creaseAngle Faces meeting at more than this angle (radians) make a
 * hard edge.
 * @param silhouettes Whether to keep the smooth edges for silhouettes.
 */
export function computeTechnicalEdges(
  geometry: THREE.BufferGeometry,
  creaseAngle: number,
  silhouettes: boolean,
): TechnicalEdgeData {
  const empty: TechnicalEdgeData = {
    count: 0,
    hardCount: 0,
    starts: new Float32Array(0),
    ends: new Float32Array(0),
    normalsA: new Int16Array(0),
    normalsB: new Int16Array(0),
  };
  const positionAttribute = geometry.getAttribute("position") as
    THREE.BufferAttribute | THREE.InterleavedBufferAttribute | undefined;
  if (positionAttribute === undefined) return empty;
  const pos = flatPositions(positionAttribute);
  const vertexCount = positionAttribute.count;
  const index = geometry.getIndex()?.array ?? null;
  const triangleCount = Math.floor(
    (index !== null ? index.length : vertexCount) / 3,
  );
  if (triangleCount === 0) return empty;

  // Weld vertices by position.
  let minX = Infinity,
    minY = Infinity,
    minZ = Infinity,
    maxX = -Infinity,
    maxY = -Infinity,
    maxZ = -Infinity;
  for (let i = 0; i < vertexCount; i++) {
    const x = pos[3 * i],
      y = pos[3 * i + 1],
      z = pos[3 * i + 2];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  const extent = Math.max(maxX - minX, maxY - minY, maxZ - minZ);
  if (!Number.isFinite(extent)) return empty;
  // The grid is deliberately misaligned with the bounds (scale and offset are
  // not round): a mesh symmetric about its center would otherwise have
  // vertices exactly on cell borders, where rounding noise splits them.
  const cellsPerUnit = extent > 0 ? (WELD_CELLS * 0.97) / extent : 0;
  const welded = new Uint32Array(vertexCount);
  const cellToVertex = new Map<number, number>();
  let weldedCount = 0;
  for (let i = 0; i < vertexCount; i++) {
    const qx = Math.round((pos[3 * i] - minX) * cellsPerUnit + WELD_OFFSET);
    const qy = Math.round((pos[3 * i + 1] - minY) * cellsPerUnit + WELD_OFFSET);
    const qz = Math.round((pos[3 * i + 2] - minZ) * cellsPerUnit + WELD_OFFSET);
    const key = (qx * 131072 + qy) * 131072 + qz;
    let id = cellToVertex.get(key);
    if (id === undefined) {
      id = weldedCount++;
      cellToVertex.set(key, id);
    }
    welded[i] = id;
  }

  // Face normals. Degenerate faces are flagged and take no part.
  const faceNormals = new Float32Array(triangleCount * 3);
  const faceValid = new Uint8Array(triangleCount);
  for (let f = 0; f < triangleCount; f++) {
    const a = index !== null ? index[3 * f] : 3 * f;
    const b = index !== null ? index[3 * f + 1] : 3 * f + 1;
    const c = index !== null ? index[3 * f + 2] : 3 * f + 2;
    const ax = pos[3 * a],
      ay = pos[3 * a + 1],
      az = pos[3 * a + 2];
    const ux = pos[3 * b] - ax,
      uy = pos[3 * b + 1] - ay,
      uz = pos[3 * b + 2] - az;
    const vx = pos[3 * c] - ax,
      vy = pos[3 * c + 1] - ay,
      vz = pos[3 * c + 2] - az;
    const nx = uy * vz - uz * vy,
      ny = uz * vx - ux * vz,
      nz = ux * vy - uy * vx;
    const length = Math.hypot(nx, ny, nz);
    if (!(length > 0)) continue;
    faceNormals[3 * f] = nx / length;
    faceNormals[3 * f + 1] = ny / length;
    faceNormals[3 * f + 2] = nz / length;
    faceValid[f] = 1;
  }

  // Edge adjacency over the welded vertices.
  const maxEdges = triangleCount * 3;
  const edgeV0 = new Uint32Array(maxEdges); // Original vertex indices.
  const edgeV1 = new Uint32Array(maxEdges);
  const edgeFaceA = new Uint32Array(maxEdges);
  const edgeFaceB = new Uint32Array(maxEdges);
  // Number of faces on the edge; 3 stands for "3 or more".
  const edgeFaces = new Uint8Array(maxEdges);
  // Bit 0: direction of the edge in face A; bit 1: face B runs along the edge
  // in the same direction (inconsistent winding: its normal is flipped).
  const edgeFlags = new Uint8Array(maxEdges);
  const edgeFromKey = new Map<number, number>();
  let edgeCount = 0;
  for (let f = 0; f < triangleCount; f++) {
    if (faceValid[f] === 0) continue;
    for (let k = 0; k < 3; k++) {
      const v0 = index !== null ? index[3 * f + k] : 3 * f + k;
      const v1 =
        index !== null ? index[3 * f + ((k + 1) % 3)] : 3 * f + ((k + 1) % 3);
      const w0 = welded[v0];
      const w1 = welded[v1];
      if (w0 === w1) continue;
      const forward = w0 < w1 ? 1 : 0;
      const key = forward ? w0 * weldedCount + w1 : w1 * weldedCount + w0;
      const e = edgeFromKey.get(key);
      if (e === undefined) {
        edgeFromKey.set(key, edgeCount);
        edgeV0[edgeCount] = v0;
        edgeV1[edgeCount] = v1;
        edgeFaceA[edgeCount] = f;
        edgeFaces[edgeCount] = 1;
        edgeFlags[edgeCount] = forward;
        edgeCount++;
      } else if (edgeFaces[e] === 1) {
        edgeFaceB[e] = f;
        edgeFaces[e] = 2;
        if ((edgeFlags[e] & 1) === forward) edgeFlags[e] |= 2;
      } else {
        edgeFaces[e] = 3;
      }
    }
  }

  // Classify: 1 = hard, 2 = smooth (silhouette candidate), 0 = dropped.
  const keepSmooth = silhouettes && triangleCount <= MAX_SILHOUETTE_TRIANGLES;
  const creaseCos = Math.cos(creaseAngle);
  const edgeKind = edgeFaces; // Reused in place.
  let count = 0;
  let hardCount = 0;
  for (let e = 0; e < edgeCount; e++) {
    let kind = 1;
    if (edgeFaces[e] === 2) {
      const a = 3 * edgeFaceA[e];
      const b = 3 * edgeFaceB[e];
      let cos =
        faceNormals[a] * faceNormals[b] +
        faceNormals[a + 1] * faceNormals[b + 1] +
        faceNormals[a + 2] * faceNormals[b + 2];
      if ((edgeFlags[e] & 2) !== 0) cos = -cos;
      if (cos >= creaseCos) kind = cos > COPLANAR_COS || !keepSmooth ? 0 : 2;
    }
    edgeKind[e] = kind;
    if (kind !== 0) count++;
    if (kind === 1) hardCount++;
  }

  const starts = new Float32Array(count * 3);
  const ends = new Float32Array(count * 3);
  const normalsA = new Int16Array(count * 3);
  const normalsB = new Int16Array(count * 3);
  let out = 0;
  for (let e = 0; e < edgeCount; e++) {
    const kind = edgeKind[e];
    if (kind === 0) continue;
    const v0 = 3 * edgeV0[e];
    const v1 = 3 * edgeV1[e];
    for (let k = 0; k < 3; k++) {
      starts[out + k] = pos[v0 + k];
      ends[out + k] = pos[v1 + k];
    }
    if (kind === 2) {
      const a = 3 * edgeFaceA[e];
      const b = 3 * edgeFaceB[e];
      const signB = (edgeFlags[e] & 2) !== 0 ? -32767 : 32767;
      for (let k = 0; k < 3; k++) {
        normalsA[out + k] = Math.round(faceNormals[a + k] * 32767);
        normalsB[out + k] = Math.round(faceNormals[b + k] * signB);
      }
    }
    out += 3;
  }
  return { count, hardCount, starts, ends, normalsA, normalsB };
}

/** A quad per edge, expanded to the line width in the vertex shader. */
export function buildTechnicalEdgeGeometry(
  source: THREE.BufferGeometry,
  creaseAngle: number,
  silhouettes: boolean,
): THREE.InstancedBufferGeometry {
  const edges = computeTechnicalEdges(source, creaseAngle, silhouettes);
  const geometry = new THREE.InstancedBufferGeometry();
  // x: side of the line (-1 / +1); y: end of the edge (0 start, 1 end).
  geometry.setAttribute(
    "position",
    new THREE.Float32BufferAttribute([-1, 0, 0, 1, 0, 0, -1, 1, 0, 1, 1, 0], 3),
  );
  geometry.setIndex([0, 1, 2, 2, 1, 3]);
  geometry.setAttribute(
    "instanceStart",
    new THREE.InstancedBufferAttribute(edges.starts, 3),
  );
  geometry.setAttribute(
    "instanceEnd",
    new THREE.InstancedBufferAttribute(edges.ends, 3),
  );
  geometry.setAttribute(
    "normalA",
    new THREE.InstancedBufferAttribute(edges.normalsA, 3, true),
  );
  geometry.setAttribute(
    "normalB",
    new THREE.InstancedBufferAttribute(edges.normalsB, 3, true),
  );
  geometry.instanceCount = edges.count;

  // The quad says nothing about where the lines are: take the bounds of the
  // mesh, for frustum culling and scene framing.
  if (source.boundingSphere === null) source.computeBoundingSphere();
  if (source.boundingBox === null) source.computeBoundingBox();
  geometry.boundingSphere = source.boundingSphere!.clone();
  geometry.boundingBox = source.boundingBox!.clone();
  return geometry;
}
