"use strict";

const DEG_TO_RAD = Math.PI / 180;
const RAD_TO_DEG = 180 / Math.PI;
const EPSILON = 1e-9;

/**
 * Immutable 2D point / vector.
 *
 *   new Point(5, 10)          // scalar
 *   new Point([5, 10])        // array
 *   new Point({x: 5, y: 10})  // object
 *   new Point(otherPoint)     // copy
 *   new Point()               // (0, 0)
 *
 * Invalid or non-finite coordinates become 0. Instances are frozen after
 * construction, so subclasses cannot add instance properties. Methods that
 * yield points return frozen instances; exact no-op cases may return `this`.
 */
class Point {
  constructor(x = 0, y = 0) {
    if (Array.isArray(x)) {
      y = x[1] ?? 0;
      x = x[0] ?? 0;
    } else if (x !== null && typeof x === "object") {
      y = x.y ?? 0;
      x = x.x ?? 0;
    }
    this.x = Number.isFinite(x) ? x : 0;
    this.y = Number.isFinite(y) ? y : 0;
    Object.freeze(this);
  }

  // ================================================================ statics

  /** Copy of any Point-like value; null/undefined → shared Point.ZERO. */
  static from(value) {
    if (value == null) return Point.ZERO;
    return value instanceof Point ? value : new Point(value);
  }

  /** Build a point from a length and a bearing in degrees. */
  static fromPolar(length, angleDegrees = 0) {
    const a = angleDegrees * DEG_TO_RAD;
    return new Point(length * Math.cos(a), length * Math.sin(a));
  }

  /** Midpoint between two points. */
  static midpoint(a, b) {
    return new Point((a.x + b.x) * 0.5, (a.y + b.y) * 0.5);
  }

  /** Shared, frozen (0, 0). */
  static ZERO = new Point(0, 0);

  // ================================================================ getters

  get length()         { return Math.hypot(this.x, this.y); }
  get lengthSquared()  { return this.x * this.x + this.y * this.y; }
  get angle()          { return Math.atan2(this.y, this.x) * RAD_TO_DEG; }
  get angleInRadians() { return Math.atan2(this.y, this.x); }

  // ================================================ legacy accessor compat

  getLength()         { return this.length; }
  getAngle()          { return this.angle; }
  getAngleInRadians() { return this.angleInRadians; }

  // ============================================================ arithmetic

  add(p)      { return new Point(this.x + p.x, this.y + p.y); }
  subtract(p) { return new Point(this.x - p.x, this.y - p.y); }
  scale(k)    { return new Point(this.x * k, this.y * k); }
  divide(k)   { return k === 0 ? Point.ZERO : new Point(this.x / k, this.y / k); }
  negate()    { return new Point(-this.x, -this.y); }

  /** Dot product. */
  dot(p)   { return this.x * p.x + this.y * p.y; }

  /** 2D cross product (z of 3D cross). */
  cross(p) { return this.x * p.y - this.y * p.x; }

  /** 90° CCW rotation of this vector: (x, y) → (−y, x). */
  perp() { return new Point(-this.y, this.x); }

  // ============================================================= direction

  /** Unit vector from this point towards `p`; (0,0) if coincident. */
  directTo(p) {
    const dx = p.x - this.x, dy = p.y - this.y;
    const len = Math.hypot(dx, dy);
    return len > 0 ? new Point(dx / len, dy / len) : Point.ZERO;
  }

  /** Unit vector in the same direction as this vector. */
  normalize() {
    const len = this.length;
    return len > 0 ? new Point(this.x / len, this.y / len) : Point.ZERO;
  }

  /** Same direction, with the given magnitude. */
  withLength(length) {
    const len = this.length;
    return len > 0
      ? new Point((this.x / len) * length, (this.y / len) * length)
      : Point.ZERO;
  }

  /** Clamp magnitude to at most `maxLength` (never grows the vector). */
  limit(maxLength) {
    const len = this.length;
    let limit;
    if (maxLength === Infinity) {
      limit = Infinity;
    } else if (Number.isFinite(maxLength) && maxLength > 0) {
      limit = maxLength;
    } else {
      // Negative values, -Infinity, and NaN mean a zero-length limit.
      limit = 0;
    }
    return len > limit && len > 0
      ? new Point((this.x / len) * limit, (this.y / len) * limit)
      : this;
  }

  /** Bearing from this point towards `p`, in degrees. */
  angleTo(p) {
    return Math.atan2(p.y - this.y, p.x - this.x) * RAD_TO_DEG;
  }

  /** Signed angle from this vector to `p`, in degrees (−180, 180]. */
  signedAngleTo(p) {
    return Math.atan2(this.cross(p), this.dot(p)) * RAD_TO_DEG;
  }

  /** Unsigned angle between this vector and `p`, in degrees [0, 180]. */
  angleBetween(p) {
    const denom = this.length * p.length;
    if (denom === 0) return 0;
    const c = Math.max(-1, Math.min(1, this.dot(p) / denom));
    return Math.acos(c) * RAD_TO_DEG;
  }

  /** Projection of this vector onto `v`. */
  projectOnto(v) {
    const lenSq = v.lengthSquared;
    if (lenSq === 0) return Point.ZERO;
    const t = this.dot(v) / lenSq;
    return new Point(v.x * t, v.y * t);
  }

  /** Reflect this vector across a line with the given `normal`. */
  reflect(normal) {
    const lenSq = normal.lengthSquared;
    if (lenSq === 0) return this;
    const d = this.dot(normal) / lenSq;
    return new Point(
      this.x - 2 * d * normal.x,
      this.y - 2 * d * normal.y
    );
  }

  // ============================================================== distance

  distanceTo(p) { return Math.hypot(p.x - this.x, p.y - this.y); }

  distanceToSquared(p) {
    const dx = p.x - this.x, dy = p.y - this.y;
    return dx * dx + dy * dy;
  }

  /** Perpendicular distance to the infinite line through a and b. */
  distanceToLine(a, b) {
    const abx = b.x - a.x, aby = b.y - a.y;
    const lenSq = abx * abx + aby * aby;
    if (lenSq === 0) return this.distanceTo(a);
    const cross = abx * (this.y - a.y) - aby * (this.x - a.x);
    return Math.abs(cross) / Math.sqrt(lenSq);
  }

  /** Distance to the segment a–b. */
  distanceToSegment(a, b) {
    const abx = b.x - a.x, aby = b.y - a.y;
    const lenSq = abx * abx + aby * aby;
    if (lenSq === 0) return this.distanceTo(a);
    const t = Math.max(0, Math.min(1,
      ((this.x - a.x) * abx + (this.y - a.y) * aby) / lenSq));
    return Math.hypot(this.x - (a.x + t * abx), this.y - (a.y + t * aby));
  }

  // ============================================================== movement

  /**
   * Translate by direction * length. Direction is used as-is, not normalized;
   * pass a unit vector to move exactly `length` units.
   * @example new Point(0, 0).moveAlong(new Point(2, 0), 5) // Point(10, 0)
   */
  moveAlong(direction, length) {
    return new Point(
      this.x + direction.x * length,
      this.y + direction.y * length
    );
  }

  /**
   * Move towards `p` by at most `length` units. Negative lengths are treated
   * as 0; the result never overshoots `p`. Coincident points return `this`.
   * @example new Point(0, 0).moveAlongDirectTo(new Point(10, 0), 3) // Point(3, 0)
   */
  moveAlongDirectTo(p, length) {
    const d = this.distanceTo(p);
    if (d === 0) return this;
    let step;
    if (length === Infinity) {
      step = d;
    } else if (Number.isFinite(length) && length > 0) {
      step = Math.min(length, d);
    } else {
      // Negative values, -Infinity, and NaN mean no movement.
      step = 0;
    }
    return this.moveAlong(this.directTo(p), step);
  }

  /**
   * Linear interpolation: t = 0 returns this, t = 1 returns p.
   * `t` is not clamped, so values outside [0, 1] extrapolate.
   * @example new Point(0, 0).lerp(new Point(10, 0), 1.5) // Point(15, 0)
   */
  lerp(p, t) {
    return new Point(
      this.x + (p.x - this.x) * t,
      this.y + (p.y - this.y) * t
    );
  }

  // ============================================================== rotation

  /** Rotate around `pivot` (default origin) by `angle` degrees. */
  rotate(angle, pivot = null) {
    return this.rotateInRadians(angle * DEG_TO_RAD, pivot);
  }

  /** Rotate around `pivot` (default origin) by `radians`. */
  rotateInRadians(radians, pivot = null) {
    const cos = Math.cos(radians), sin = Math.sin(radians);
    const cx = pivot ? pivot.x : 0;
    const cy = pivot ? pivot.y : 0;
    const dx = this.x - cx, dy = this.y - cy;
    return new Point(cx + dx * cos - dy * sin, cy + dx * sin + dy * cos);
  }

  // ============================================================ comparison

  /**
   * Per-axis epsilon comparison. For a distance tolerance, compare
   * distanceToSquared(p) against epsilon squared.
   */
  equals(p, epsilon = EPSILON) {
    return Math.abs(this.x - p.x) <= epsilon
        && Math.abs(this.y - p.y) <= epsilon;
  }

  /** True when both coordinates are within epsilon of zero. */
  isZero(epsilon = EPSILON) {
    return Math.abs(this.x) <= epsilon && Math.abs(this.y) <= epsilon;
  }

  /** True when both coordinates are finite. */
  isFinite() {
    return Number.isFinite(this.x) && Number.isFinite(this.y);
  }

  // ============================================================ conversion

  clone()    { return new Point(this.x, this.y); }
  toArray()  { return [this.x, this.y]; }

  /** Plain object copy; toJSON also enables JSON.stringify(point). */
  toObject() { return { x: this.x, y: this.y }; }
  toJSON()   { return { x: this.x, y: this.y }; }
  toString() { return `Point(${this.x}, ${this.y})`; }

  *[Symbol.iterator]() {
    yield this.x;
    yield this.y;
  }
}

// Use mutually exclusive CommonJS and browser-global exports.
if (typeof module !== "undefined" && module.exports) {
  module.exports = Point;
  module.exports.default = Point;
} else if (typeof globalThis !== "undefined") {
  globalThis.Point = Point;
}
