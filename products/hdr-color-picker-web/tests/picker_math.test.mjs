import assert from "node:assert/strict";
import test from "node:test";
import {
  BACKGROUND_J_SNAP_DISTANCE,
  J_REFERENCE_WHITE,
  J_SNAP_DISTANCE,
  TRACK_MAX_ACCELERATION,
  PATCH_ENTRY_RADIUS,
  PATCH_SNAP_DISTANCE,
  canvasPoint,
  hueFromDisk,
  jHkFromPosition,
  jHkPosition,
  patchCandidate,
  nearestSnapTarget,
  nearestJSnapTarget,
  nearestBackgroundJSnapTarget,
  trackpadDelta,
  trackMotionAcceleration,
  trackMotionVelocity,
  trackwheelDelta,
  trackwheelJHkDelta,
  neighborhoodPixels,
  covarianceEllipse,
  ellipsePoint,
  projectSnapCode,
  rawSaturationFromDisk,
  slicePoint,
  snapCartesianPoint,
  snapCoordinate,
} from "../src/picker_math.ts";

test("Cartesian canvas mapping keeps Y upward", () => {
  assert.deepEqual(canvasPoint(-1, -1, 512), [0, 511]);
  assert.deepEqual(canvasPoint(1, 1, 512), [511, 0]);
  assert.deepEqual(canvasPoint(0, 0, 513), [256, 256]);
});

test("slice pointer mapping clamps to the centered Cartesian viewport", () => {
  assert.deepEqual(slicePoint(150, 200, { left: 100, top: 100, width: 100, height: 100 }), {
    x: 0,
    y: -1,
  });
  assert.deepEqual(slicePoint(80, 40, { left: 100, top: 100, width: 100, height: 100 }), {
    x: -1,
    y: 1,
  });
  assert.deepEqual(slicePoint(240, 260, { left: 100, top: 100, width: 100, height: 100 }), {
    x: 1,
    y: -1,
  });
});

test("candidate selection uses the reduced nearest-dot radius", () => {
  const boundaryPatch = [{ x: 0, y: 0 }];
  assert.equal(
    patchCandidate(
      PATCH_ENTRY_RADIUS - 1e-12,
      0,
      boundaryPatch,
    ),
    0,
  );
  assert.equal(
    patchCandidate(PATCH_ENTRY_RADIUS + 1e-6, 0, boundaryPatch),
    null,
  );

  const patches = [
    { x: 0, y: 0 },
    { x: 0.03, y: 0 },
  ];
  assert.equal(patchCandidate(0.02, 0, patches), 1);
  assert.equal(patchCandidate(0.01, 0, patches), 0);
});

test("candidate selection chooses the nearest patch", () => {
  const patches = [
    { x: 0, y: 0 },
    { x: 0.03, y: 0 },
  ];
  assert.equal(patchCandidate(0.025, 0, patches), 1);
});

test("neutral and ColorChecker targets compete by nearest distance", () => {
  const patches = [{ x: 0.02, y: 0 }];
  assert.deepEqual(nearestSnapTarget(0.001, 0, patches), {
    kind: "neutral",
    x: 0,
    y: 0,
  });
  assert.deepEqual(nearestSnapTarget(0.015, 0, patches), {
    kind: "patch",
    index: 0,
    x: 0.02,
    y: 0,
  });
  assert.equal(nearestSnapTarget(0.1, 0, patches), null);
});

test("snap band changes only the supplied coordinate", () => {
  assert.equal(snapCoordinate(PATCH_SNAP_DISTANCE - 1e-12, 0), 0);
  assert.equal(snapCoordinate(PATCH_SNAP_DISTANCE + 1e-6, 0), PATCH_SNAP_DISTANCE + 1e-6);
});

const RULER_MAXIMUM = 1024;
function shiftLightness(value, positionDelta) {
  return jHkFromPosition(jHkPosition(value, RULER_MAXIMUM) + positionDelta, RULER_MAXIMUM);
}

test("lightness snaps use distance on the ruler and choose the closest available target", () => {
  const snap = (value, patch, average) =>
    nearestJSnapTarget(value, patch, J_REFERENCE_WHITE, J_SNAP_DISTANCE, average, RULER_MAXIMUM);
  assert.deepEqual(snap(shiftLightness(J_REFERENCE_WHITE, .8 * J_SNAP_DISTANCE)), {
    kind: "reference",
    value: J_REFERENCE_WHITE,
  });
  assert.equal(snap(shiftLightness(J_REFERENCE_WHITE, 1.2 * J_SNAP_DISTANCE)), null);
  const patchJ = shiftLightness(J_REFERENCE_WHITE, .8 * J_SNAP_DISTANCE);
  assert.deepEqual(snap(shiftLightness(patchJ, .2 * J_SNAP_DISTANCE), patchJ), {
    kind: "patch",
    value: patchJ,
  });
  assert.deepEqual(snap(J_REFERENCE_WHITE, J_REFERENCE_WHITE), { kind: "patch", value: J_REFERENCE_WHITE });
  const averageJ = shiftLightness(J_REFERENCE_WHITE, -.5 * J_SNAP_DISTANCE);
  assert.deepEqual(snap(shiftLightness(averageJ, -.2 * J_SNAP_DISTANCE), undefined, averageJ), {
    kind: "average",
    value: averageJ,
  });
  assert.equal(snap(RULER_MAXIMUM, RULER_MAXIMUM + 1), null);
  assert.equal(snap(RULER_MAXIMUM + 1, RULER_MAXIMUM), null);
});

test("background snaps choose foreground first on ties or reference white", () => {
  const snap = (background, foreground) => nearestBackgroundJSnapTarget(
    background, foreground, J_REFERENCE_WHITE, BACKGROUND_J_SNAP_DISTANCE, RULER_MAXIMUM,
  );
  const foregroundJ = 40;
  assert.deepEqual(
    snap(J_REFERENCE_WHITE, J_REFERENCE_WHITE),
    { kind: "foreground", value: J_REFERENCE_WHITE },
  );
  assert.deepEqual(
    snap(shiftLightness(J_REFERENCE_WHITE, -.6 * BACKGROUND_J_SNAP_DISTANCE), foregroundJ),
    { kind: "reference", value: J_REFERENCE_WHITE },
  );
  assert.deepEqual(
    snap(shiftLightness(foregroundJ, .8 * BACKGROUND_J_SNAP_DISTANCE), foregroundJ),
    { kind: "foreground", value: foregroundJ },
  );
  assert.equal(snap(shiftLightness(foregroundJ, 1.2 * BACKGROUND_J_SNAP_DISTANCE), foregroundJ), null);
});

test("Cartesian snap preserves the real pointer and releases without hysteresis", () => {
  assert.deepEqual(snapCartesianPoint(0.002, 0.003, 0, 0), {
    x: 0,
    y: 0,
  });
  assert.deepEqual(snapCartesianPoint(0.012, 0, 0, 0), {
    x: 0.012,
    y: 0,
  });
  assert.deepEqual(nearestSnapTarget(0.012, 0, [{ x: 0, y: 0 }]), {
    kind: "neutral",
    x: 0,
    y: 0,
  });
});

test("neutral targets omit patch J while reference-white J remains available", () => {
  const target = nearestSnapTarget(0, 0, []);
  assert.equal(target?.kind, "neutral");
  assert.deepEqual(
    projectSnapCode({ j: 0.503, x: 0.002, y: 0.003 }, target),
    { j: 0.503, x: 0, y: 0 },
  );
  assert.equal(
    projectSnapCode({ j: J_REFERENCE_WHITE + 0.004, x: 0.002, y: 0.003 }, target).j,
    J_REFERENCE_WHITE,
  );
  assert.equal(
    projectSnapCode(
      { j: J_REFERENCE_WHITE + 0.004, x: 0.002, y: 0.003 },
      target,
      undefined,
      "j",
      { j: 0.2, x: 0, y: 0 },
      undefined,
      false,
    ).j,
    J_REFERENCE_WHITE + 0.004,
  );
});

test("ColorChecker J snapping remains independent from vector snapping", () => {
  const target = nearestSnapTarget(0.022, 0.003, [{ x: 0.02, y: 0 }]);
  assert.equal(target?.kind, "patch");
  assert.deepEqual(
    projectSnapCode(
      { j: 0.404, x: 0.022, y: 0.003 },
      target,
      0.4,
      "xy",
      { j: 0.42, x: 0.1, y: -0.1 },
    ),
    { j: 0.42, x: 0.02, y: 0 },
  );
  assert.deepEqual(
    projectSnapCode(
      { j: 0.404, x: 0.022, y: 0.003 },
      target,
      0.4,
      "j",
      { j: 0.42, x: 0.1, y: -0.1 },
    ),
    { j: 0.4, x: 0.1, y: -0.1 },
  );
  assert.deepEqual(
    projectSnapCode({ j: 0.404, x: 0.022, y: 0.003 }, target, 0.4),
    { j: 0.4, x: 0.02, y: 0 },
  );
  assert.equal(
    projectSnapCode(
      { j: 0.404, x: 0.022, y: 0.003 },
      target,
      0.4,
      "j",
    ).j,
    0.4,
  );
});

test("a color-trackpad projection preserves the displayed J channel", () => {
  const target = nearestSnapTarget(0.022, 0.003, [{ x: 0.02, y: 0 }]);
  assert.equal(target?.kind, "patch");
  assert.deepEqual(
    projectSnapCode(
      { j: 0.404, x: 0.032, y: 0 },
      target,
      0.4,
      "xy",
    { j: 0.4, x: 0.02, y: 0 },
    ),
    { j: 0.4, x: 0.032, y: 0 },
  );
});

test("J trackwheel maps upward movement to increasing J", () => {
  assert.equal(trackwheelDelta(0.5, -100, 400), 0.5625);
  assert.equal(trackwheelDelta(0.5, 100, 400), 0.4375);
  assert.equal(trackwheelDelta(0.02, 1000, 400), 0);
  assert.equal(trackwheelDelta(0.98, -1000, 400), 1);
});

test("J trackwheel acceleration scales movement with the shared 1x..4x profile", () => {
  const acceleration = trackMotionAcceleration(2.5);
  const base = trackwheelDelta(0.3, -100, 400);
  const accelerated = trackwheelDelta(0.3, -100, 400, undefined, acceleration);
  assert.ok(acceleration > 2 && acceleration < 3);
  assert.ok(accelerated > base);
  assert.ok(Math.abs(accelerated - (0.3 + 0.25 * acceleration * 0.25)) < 1e-12);
});

test("lightness ruler round-trips absolute values and places reference white at J_HK 100", () => {
  assert.equal(J_REFERENCE_WHITE, 100);
  for (const maximum of [110, 230, RULER_MAXIMUM]) {
    assert.equal(jHkPosition(0, maximum), 0);
    assert.equal(jHkPosition(maximum, maximum), 1);
    assert.ok(Math.abs(jHkPosition(J_REFERENCE_WHITE, maximum) - Math.log(2) / Math.log1p(maximum / 100)) < 1e-12);
    for (const value of [0, 1, 32.6, 100, maximum]) {
      assert.ok(Math.abs(jHkFromPosition(jHkPosition(value, maximum), maximum) - value) < 1e-9);
    }
    assert.equal(trackwheelJHkDelta(15, 10000, 400, undefined, 1, maximum), 0);
    assert.ok(Math.abs(trackwheelJHkDelta(15, -10000, 400, undefined, 1, maximum) - maximum) < 1e-9);
  }
  const advanced = trackwheelJHkDelta(100, -100, 400, undefined, 1, RULER_MAXIMUM);
  assert.ok(Math.abs(advanced - shiftLightness(100, .0625)) < 1e-9);
});

test("hue and uncompressed saturation are derived from the centered disk", () => {
  assert.equal(hueFromDisk(0, 0), undefined);
  assert.equal(rawSaturationFromDisk(0, 0), 0);
  assert.equal(hueFromDisk(0, .5), 0);
  assert.equal(hueFromDisk(-.5, 0), 90);
  assert.equal(hueFromDisk(0, -.5), 180);
  assert.equal(hueFromDisk(.5, 0), 270);
  assert.ok(Math.abs(rawSaturationFromDisk(.6, 0) - (34.09902169100728 / 75) * .6 / .8) < 1e-12);
  assert.ok(rawSaturationFromDisk(.999, 0) > 1);
  assert.ok(Number.isNaN(rawSaturationFromDisk(1, .1)));
});

test("color-trackpad deltas use quarter-speed centered Cartesian movement", () => {
  assert.deepEqual(trackpadDelta(-0.24, 0.3, 100, -100, 400, 400), {
    x: -0.11499999999999999,
    y: 0.425,
  });
  assert.deepEqual(trackpadDelta(-0.98, 0.98, -1000, 1000, 400, 400), {
    x: -1,
    y: -0.27,
  });
});

test("color-trackpad acceleration preserves slow precision and boosts fast motion", () => {
  assert.equal(trackMotionAcceleration(0), 1);
  assert.ok(trackMotionAcceleration(0.1) < 1.2);
  assert.ok(trackMotionAcceleration(8) > 3.8);
  assert.ok(trackMotionAcceleration(100) <= TRACK_MAX_ACCELERATION);
});

test("image neighborhoods use native pixel centers within the requested radius", () => {
  assert.equal(neighborhoodPixels(3, 3, 9, 9, 0).length, 1);
  assert.equal(neighborhoodPixels(3, 3, 9, 9, 3).length, 29);
  assert.ok(neighborhoodPixels(0, 0, 9, 9, 3).every(([x, y]) => x >= 0 && y >= 0));
});

test("image statistics produce a rotated 95 percent covariance ellipse", () => {
  const ellipse = covarianceEllipse([
    { x: -1, y: -1 }, { x: 1, y: 1 }, { x: -0.5, y: -0.5 }, { x: 0.5, y: 0.5 },
  ]);
  assert.ok(ellipse);
  assert.ok(Math.abs(ellipse.angle - Math.PI / 4) < 1e-12);
  assert.ok(ellipse.major > ellipse.minor);
  const p = ellipsePoint(ellipse, 0);
  assert.ok(p.x > 0 && p.y > 0);
});

test("robust image ellipse resists a distant outlier deterministically", () => {
  const clean = Array.from({ length: 10 }, (_, index) => ({
    x: 0.4 + index * 0.001,
    y: 0.6 + index * 0.001,
  }));
  const withOutlier = [...clean, { x: 0.95, y: 0.05 }];
  const ellipse = covarianceEllipse(withOutlier);
  assert.ok(ellipse);
  assert.equal(ellipse.sampleCount, 11);
  assert.equal(ellipse.subsetSize, 6);
  assert.ok(ellipse.mean.x < 0.42 && ellipse.mean.y > 0.58);
  assert.ok(ellipse.major < 0.02, `major axis unexpectedly expanded: ${ellipse.major}`);
  assert.deepEqual(covarianceEllipse(withOutlier), ellipse);
});

test("image average is an additional nearest snap target", () => {
  assert.equal(nearestSnapTarget(0.01, 0, [], { x: 0, y: 0 }, { x: 0.01, y: 0 })?.kind, "average");
});

test("color-trackpad velocity is smoothed from normalized pointer speed", () => {
  const slow = trackMotionVelocity({ x: 0, y: 0 }, 4, 0, 400, 400, 40);
  const fast = trackMotionVelocity({ x: 0, y: 0 }, 80, 0, 400, 400, 40);
  assert.ok(fast.x > slow.x);
  assert.equal(slow.y, 0);
});
