import { describe, expect, it } from "vitest";
import * as THREE from "three";
import {
  buildTechnicalEdgeGeometry,
  computeTechnicalEdges,
} from "./technicalEdges";

const CREASE = Math.PI / 6;

describe("computeTechnicalEdges", () => {
  it("box: the 12 creases, no face diagonals", () => {
    // BoxGeometry duplicates its vertices per face: needs welding.
    const edges = computeTechnicalEdges(
      new THREE.BoxGeometry(1, 2, 3),
      CREASE,
      true,
    );
    expect(edges.count).toBe(12);
    expect(edges.hardCount).toBe(12);
    expect(Array.from(edges.normalsA).every((v) => v === 0)).toBe(true);
  });

  it("plane: only the open border", () => {
    const edges = computeTechnicalEdges(
      new THREE.PlaneGeometry(1, 1, 4, 4),
      CREASE,
      true,
    );
    expect(edges.count).toBe(16);
    expect(edges.hardCount).toBe(16);
  });

  it("cylinder: two rims hard, the wall edges as silhouette candidates", () => {
    const segments = 32;
    const geometry = new THREE.CylinderGeometry(1, 1, 1, segments);
    const edges = computeTechnicalEdges(geometry, CREASE, true);
    expect(edges.hardCount).toBe(2 * segments);
    // One wall edge per segment (the wall diagonals are coplanar).
    expect(edges.count - edges.hardCount).toBe(segments);
    // No seam line where the wall closes on itself.
    const withoutSilhouettes = computeTechnicalEdges(geometry, CREASE, false);
    expect(withoutSilhouettes.count).toBe(2 * segments);
  });

  it("sphere: silhouette candidates only, with opposed-facing normals", () => {
    const edges = computeTechnicalEdges(
      new THREE.IcosahedronGeometry(1, 3),
      CREASE,
      true,
    );
    expect(edges.hardCount).toBe(0);
    expect(edges.count).toBeGreaterThan(0);
    for (let i = 0; i < edges.count; i++) {
      const a = new THREE.Vector3().fromArray(edges.normalsA, 3 * i);
      const b = new THREE.Vector3().fromArray(edges.normalsB, 3 * i);
      // Both normals point outwards, like the edge itself.
      const mid = new THREE.Vector3()
        .fromArray(edges.starts, 3 * i)
        .add(new THREE.Vector3().fromArray(edges.ends, 3 * i));
      expect(a.dot(mid)).toBeGreaterThan(0);
      expect(b.dot(mid)).toBeGreaterThan(0);
    }
  });

  it("inconsistent winding does not make a crease", () => {
    // Two coplanar triangles, the second one wound the other way.
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      "position",
      new THREE.Float32BufferAttribute([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0], 3),
    );
    geometry.setIndex([0, 1, 2, 0, 3, 2]);
    const edges = computeTechnicalEdges(geometry, CREASE, true);
    expect(edges.count).toBe(4);
  });

  it("degenerate input yields no edges", () => {
    expect(
      computeTechnicalEdges(new THREE.BufferGeometry(), CREASE, true).count,
    ).toBe(0);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      "position",
      new THREE.Float32BufferAttribute([0, 0, 0, 0, 0, 0, 0, 0, 0], 3),
    );
    expect(computeTechnicalEdges(geometry, CREASE, true).count).toBe(0);
  });
});

describe("buildTechnicalEdgeGeometry", () => {
  it("one instance per edge, bounds of the source mesh", () => {
    const source = new THREE.BoxGeometry(2, 2, 2);
    const geometry = buildTechnicalEdgeGeometry(source, CREASE, true);
    expect(geometry.instanceCount).toBe(12);
    expect(geometry.boundingSphere!.radius).toBeCloseTo(Math.sqrt(3));
  });
});
