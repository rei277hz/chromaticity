"""Host-independent preparation of static matrices and tone coefficients."""
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Optional, TYPE_CHECKING
import math
import numpy as np

from ..color_core import linear as color_linear
from .settings import D65, LOW_Y, SATURATION_AXIS_SCALE, SPACES, TONE_INPUT_WHITE_NITS
from .settings import (LinearSettings, ToneSettings, Settings,
                       AdaptanceSettings, AppearanceSettings, OutputSettings,
                       Warp6Settings)
from ..color_core.modcam16 import (encode_cones, eccentricity, INVERSE,
                                   signed_power, HK)
from ..color_core.output_capacity import (
    BOUNDARY_MARGIN, LOOKUP_SAFETY_SCALE, lookup_capacity,
)
from .warp6 import apply_state as apply_warp
from .tables import TEXTURE_WIDTH, kernel, readonly, build_runtime_table
from .layouts import TONE_CELLS
from .boundary import (MAXIMUM as BOUNDARY_MAXIMUM,
                       PreparedBoundary, prepare_boundary)

if TYPE_CHECKING:
    from .stage2_parameters import PreparedParameters

GAMMA = .525*(1.48+math.sqrt(.1))
CAT16 = np.asarray(color_linear.CAT16, dtype=np.float64)
WHITE_XYZ = np.asarray(color_linear.xyz(D65), dtype=np.float64)


@lru_cache(maxsize=1)
def _prepared_grade_boundary(fl, aw, gamma):
    """Share the immutable packaged boundary across temporary Grade snapshots."""
    return prepare_boundary(fl, aw, gamma)


def _output_compress(input_ratio, threshold, limit, rolloff):
    """Apply the ACES parametric shoulder to a local normalized chroma radius."""
    input_ratio, threshold, limit, rolloff = np.broadcast_arrays(
        np.asarray(input_ratio, dtype=np.float64), np.asarray(threshold, dtype=np.float64),
        np.asarray(limit, dtype=np.float64), np.asarray(rolloff, dtype=np.float64))
    clipped = np.minimum(input_ratio, 1.)
    active = (limit > 1.) & (threshold < 1.) & (input_ratio > threshold)
    safe_threshold = np.where(active, threshold, 0.)
    safe_limit = np.where(active, limit, 2.)
    shoulder_input = np.where(active, np.minimum(input_ratio, limit), 0.)
    width = 1. - safe_threshold
    span = safe_limit - safe_threshold
    coefficient = 1. - ((width / span) ** rolloff)
    excess = np.maximum(shoulder_input - safe_threshold, 0.) / width
    shoulder = (shoulder_input - safe_threshold) / np.power(
        1. + coefficient * np.power(excess, rolloff), 1. / rolloff)
    mapped = np.where(input_ratio >= limit, 1., np.minimum(1., safe_threshold + shoulder))
    return np.where(active, mapped, clipped)


def _finite(value, shape, description):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f'{description} must have shape {shape} and finite values')
    return array


def _native_array(value, description):
    array = np.asarray(value, dtype=np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        native = array.astype(np.float32)
    if not np.isfinite(array).all() or not np.isfinite(native).all():
        raise ValueError(f'{description} is not representable as float32')
    if np.any((array != 0) & (native == 0)):
        raise ValueError(f'{description} underflows float32')
    return readonly(array)


def project_source_white(point):
    """Nearest point in the CAT16-positive xy polygon used by the reference."""
    point = np.clip(_finite(point, (2,), 'Source xy'), 0., .9)
    normals = CAT16[:, :2]-CAT16[:, 2, None]
    offsets = CAT16[:, 2]-.002*np.linalg.norm(normals, axis=1)
    planes = np.vstack((np.column_stack((normals, offsets)), (0., 1., -.002)))
    polygon = np.array(((0., 0.), (.9, 0.), (.9, .9), (0., .9)))
    for a, b, c in planes:
        output = []
        for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
            p, q = a*start[0]+b*start[1]+c, a*end[0]+b*end[1]+c
            if p >= 0:
                output.append(start)
            if (p >= 0) != (q >= 0):
                output.append(start+p/(p-q)*(end-start))
        polygon = np.asarray(output)
    if np.all(planes[:, :2] @ point+planes[:, 2] >= 0):
        return tuple(map(float, point))
    edges = np.roll(polygon, -1, axis=0)-polygon
    t = np.clip(np.sum((point-polygon)*edges, axis=1)/np.sum(edges*edges, axis=1), 0., 1.)
    candidates = polygon+t[:, None]*edges
    return tuple(map(float, candidates[np.argmin(np.sum((candidates-point)**2, axis=1))]))


def project_source_white_component(point, axis):
    """Clamp one xy coordinate while keeping the other coordinate fixed."""
    if axis not in (0, 1):
        raise ValueError('Source xy axis must be 0 or 1')
    point = np.clip(_finite(point, (2,), 'Source xy'), 0., .9)
    normals = CAT16[:, :2]-CAT16[:, 2, None]
    offsets = CAT16[:, 2]-.002*np.linalg.norm(normals, axis=1)
    planes = np.vstack((np.column_stack((normals, offsets)), (0., 1., -.002)))
    other = 1-axis
    fixed = point[other]
    lower, upper = 0., .9
    for plane in planes:
        coefficient = plane[axis]
        offset = plane[other]*fixed+plane[2]
        if coefficient > 0:
            lower = max(lower, -offset/coefficient)
        elif coefficient < 0:
            upper = min(upper, -offset/coefficient)
        elif offset < 0:
            return project_source_white(point)[axis]
    result = point.copy()
    result[axis] = np.clip(point[axis], lower, upper)
    return float(result[axis])


def linear_matrix(settings=LinearSettings()):
    """Construct the complete XYZ matrix in the fixed D65 grading frame."""
    if not isinstance(settings, LinearSettings):
        raise TypeError('linear must be LinearSettings')
    exposure = _finite(settings.exposure, (), 'Exposure').item()
    balance = _finite(settings.balance, (2,), 'Balance')
    spread = _finite(settings.spread, (2,), 'Spread')
    heading = _finite(settings.heading, (2,), 'Heading')
    source = project_source_white(settings.source_xy)
    if settings.matrix is not None:
        return _native_array(_finite(settings.matrix, (3, 3), 'XYZ matrix'), 'XYZ matrix')
    cat = np.asarray(color_linear.cat16(source, D65))
    directional = np.eye(3)
    try:
        if np.any(balance != 0) or np.any(spread != 0) or np.any(heading != 0):
            anchors = np.asarray(D65)+.3*(np.array(((.64, .33), (.15, .06)))-D65)
            targets = []
            for anchor, gain, dilation, angle in zip(anchors, balance, spread, heading):
                radians = math.radians(float(angle % 360))
                c, s = math.cos(radians), math.sin(radians)
                direction = np.array(((c, -s), (s, c))) @ (anchor-D65)
                point = np.asarray(D65)+(1+dilation/100)*direction
                point[1] = max(.01, point[1])
                targets.append(np.asarray(color_linear.xyz(point))*2.**(-float(gain)))
            basis = np.column_stack((WHITE_XYZ, *(color_linear.xyz(p) for p in anchors)))
            target = np.column_stack((WHITE_XYZ, *targets))
            directional += (target-basis) @ np.linalg.inv(basis)
        result = 2.**exposure*(directional @ cat)
    except (OverflowError, FloatingPointError) as exc:
        raise ValueError('Linear controls exceed the practical float32 domain') from exc
    return _native_array(result, 'Prepared linear matrix')


@dataclass(frozen=True)
class PreparedLinear:
    settings: LinearSettings
    space: str
    xyz_matrix: np.ndarray
    rgb_matrix: np.ndarray
    rgb_to_xyz: np.ndarray
    xyz_to_rgb: np.ndarray
    to_cones: np.ndarray
    from_cones: np.ndarray
    linear_to_cones: np.ndarray


def prepare_linear(settings=LinearSettings(), space='Linear Rec.709'):
    if space not in SPACES:
        raise ValueError(f'Unsupported scene RGB space: {space}')
    matrix = linear_matrix(settings)
    raw = np.asarray(color_linear.rgb_to_xyz(space))
    rgb_white = color_linear.SPACES[space][1]
    before = np.asarray(color_linear.bradford(rgb_white, D65)) @ raw
    after = np.linalg.inv(before)
    normalized = CAT16/(CAT16 @ WHITE_XYZ)[:, None]
    to_cones = normalized @ before
    rgb = after @ matrix @ before
    # Preserve exact neutral/reset and scalar-exposure transforms.
    scalar = matrix[0, 0]
    if np.array_equal(matrix, scalar*np.eye(3)):
        rgb = scalar*np.eye(3)
    return PreparedLinear(settings, space, matrix, _native_array(rgb, 'RGB matrix'),
                          readonly(before), readonly(after), readonly(to_cones),
                          readonly(np.linalg.inv(to_cones)),
                          _native_array(normalized @ matrix @ before, 'Linear cone matrix'))


def viewing(reference=203.):
    la = .1*reference
    k = 1/(5*la+1)
    fl = .2*k**4*5*la+.1*(1-k**4)**2*(5*la)**(1/3)
    p = fl**.42
    return fl, 3.05*400*p/(27.13+p)


def nits_to_j(nits, reference=203.):
    """Normalized (J/100) neutral lightness, without response offsets."""
    fl, _ = viewing(reference)
    p = fl**.42
    white = p/(27.13+p)
    p = (fl*np.maximum(0., np.asarray(nits, dtype=np.float64))/reference)**.42
    return ((p/(27.13+p))/white)**GAMMA


def _smooth_floor(value, lower):
    d = value-lower
    return lower if d <= 0 else value if d >= 1 else lower+d**3*(6+d*(-8+3*d))


def _smooth_cap(value, upper):
    d = upper-value
    return upper if d <= 0 else value if d >= 1 else upper-d**3*(6+d*(-8+3*d))


def _adaptance_targets_at(anchors, targets, height):
    height = np.asarray(height, dtype=np.float64)
    result = np.empty(height.shape + (2,), dtype=np.float64)
    assigned = height < anchors[0]
    result[assigned] = targets[0] * (height[assigned] / anchors[0])[..., None]
    for index in range(3):
        left, right = anchors[index:index + 2]
        active = (~assigned) & (height < right)
        fraction = np.divide(height - left, right - left,
                             out=np.zeros_like(height), where=right > left)
        result[active] = (targets[index] + (targets[index + 1] - targets[index])
                          * fraction[active, None])
        assigned |= active
    result[~assigned] = targets[-1]
    return result


def adaptance_displacement(ab, targets, reach, *, inverse=False):
    """Translate along the tonal tint, with an explicit rational forward weight."""
    normalizer = np.maximum(np.maximum(np.max(np.abs(ab), axis=-1),
                                       np.max(np.abs(targets), axis=-1)), reach)
    normalizer = np.where(normalizer > 0., normalizer, 1.)
    opponent = ab / normalizer[..., None]
    tint = targets / normalizer[..., None]
    tint_squared = np.sum(tint * tint, axis=-1)
    base = (reach / normalizer) ** 2 + tint_squared
    numerator = base + .25 * tint_squared

    def weight(midpoint):
        denominator = base + np.sum(midpoint * midpoint, axis=-1)
        return np.divide(numerator, denominator, out=np.zeros_like(denominator),
                         where=denominator > 0.)

    if inverse:
        # Recover p = q - m*T from the monotone residual m - W(q - m*T).
        low = np.zeros_like(base)
        high = np.full_like(base, 1.25)
        for _ in range(50):
            middle = low + .5 * (high - low)
            below = middle < weight(opponent + (.5 - middle)[..., None] * tint)
            low = np.where(below, middle, low)
            high = np.where(below, high, middle)
        multiplier = .5 * (low + high)
        # Evaluate the final weight directly to recover shifts below a bisection step.
        shift = weight(opponent + (.5 - multiplier)[..., None] * tint)
        source = np.where(np.all(ab == 0., axis=-1)[..., None], -targets,
                          ab - shift[..., None] * targets)
        return np.where(np.all(ab == targets, axis=-1)[..., None], 0., source)

    return ab + weight(opponent + .5 * tint)[..., None] * targets


def saturation_position(s):
    """Compress raw C/|J_A| into picker coordinates, including infinity."""
    saturation = np.clip(np.asarray(s, dtype=np.float64), 0., np.finfo(np.float64).max)
    return saturation / np.hypot(SATURATION_AXIS_SCALE, saturation)


def saturation_value(position):
    """Expand picker coordinates to raw C/|J_A|, including the unit rim."""
    position = np.clip(np.asarray(position, dtype=np.float64), 0., 1.)
    denominator = np.sqrt((1. - position) * (1. + position))
    return np.divide(SATURATION_AXIS_SCALE * position, denominator,
                     out=np.full_like(position, np.inf), where=denominator > 0.)


def _appearance_radius(chroma, height, settings):
    pivot = height * saturation_value(settings.saturation_pivot)
    crossover = 100. * settings.tone_crossover
    offset = (height / crossover - 1.) / settings.tone_crossover_width
    weight = np.clip(np.abs(offset), 0., 1.)
    weight = weight * weight * (3. - 2. * weight)
    amount = np.where(offset < 0., settings.shadow_chroma,
                      settings.highlight_chroma) * weight
    largest = np.maximum(chroma, pivot)
    ratio = np.divide(np.minimum(chroma, pivot), largest,
                      out=np.zeros_like(chroma), where=largest > 0.)
    blend = settings.saturation_contrast * (1. - ratio) + ratio
    contrast = np.where(chroma < pivot, 1. / blend, blend)
    knee = (35. / (75. * 9.)) * height
    after_gain = chroma * contrast
    denominator = after_gain + knee
    weight = np.divide(after_gain, denominator, out=np.zeros_like(chroma), where=denominator > 0.)
    return after_gain * np.exp2(amount * weight)


def _radial_gain(chroma, knee, low, high, *, invert=False):
    chroma, knee = np.broadcast_arrays(chroma, knee)
    if not invert:
        total = chroma+knee
        weight = np.divide(chroma, total, out=np.ones_like(chroma), where=total > 0.)
        return low+(high-low)*weight

    # Use either form of the positive quadratic root to avoid cancellation.
    scale = np.maximum(chroma, knee)
    y = np.divide(chroma, scale, out=np.zeros_like(chroma), where=scale > 0.)
    k = np.divide(knee, scale, out=np.zeros_like(knee), where=scale > 0.)
    d = low*k-y
    root = np.hypot(d, 2*np.sqrt(high*k)*np.sqrt(y))
    positive = (knee > 0.) & (d >= 0.)
    result = np.empty_like(chroma)
    result[...] = 1./high
    np.divide(2*k, root+d, out=result, where=positive)
    np.divide(root-d, 2*high*y, out=result, where=(knee > 0.) & ~positive)
    return np.where(low == high, 1./high, result)


def _black_compress(x, black, *, invert=False):
    return x*_radial_gain(x, 2*black, .5, 1., invert=invert)


@dataclass(frozen=True)
class PreparedTone:
    settings: ToneSettings
    reference: float
    peak: float
    fl: float
    aw: float
    gamma: float
    source: np.ndarray
    target: np.ndarray
    black: float
    span: float
    knots: np.ndarray
    width: float
    slope: float
    residual: np.ndarray
    norms: np.ndarray
    active: bool
    high: float
    table: object = None

    def remap_normalized(self, t):
        """Normalized target J at normalized source position t (always active math)."""
        t = np.maximum(0., np.asarray(t, dtype=np.float64))
        out = self.slope*t
        for left, right, weight, normal in zip(self.knots[:-1], self.knots[1:],
                                               self.residual, self.norms):
            if weight:
                out = out+(weight/normal)*kernel(t, left, right, self.width)
        return np.where(t == 1., self.high, out)

    def remap(self, h):
        """Full-precision scalar curve; H and result use J units, white = 100."""
        h = np.asarray(h, dtype=np.float64)
        if not self.active:
            return h.copy()
        compressed = _black_compress(h/100., self.black)
        return 100*self.remap_normalized(compressed/self.span)

    def remap_table(self, h, dtype=np.float32):
        h = np.asarray(h, dtype=dtype)
        if not self.active:
            return h.copy()
        compressed = _black_compress(h/dtype(100), dtype(self.black))
        t = np.maximum(dtype(0), compressed/dtype(self.span))
        z = np.minimum(t/dtype(self.table.domain), dtype(1))
        result = dtype(100)*(dtype(self.slope)*t+self.table.evaluate(z, dtype))
        return np.where(t == dtype(1), dtype(100*self.high), result)

    def inverse(self, h):
        """Undo the scalar H-K curve and Black Compression."""
        h = np.asarray(h, dtype=float)
        if not np.isfinite(h).all() or np.any(h < 0.):
            raise ValueError('Tone inverse requires finite nonnegative lightness')
        if not self.active:
            return h.copy()
        target = h/100.
        upper_slope = self.slope + np.sum(self.residual/self.norms)
        low, high = target/upper_slope, target/self.slope
        for _ in range(60):
            middle = low+.5*(high-low)
            below = self.remap_normalized(middle) < target
            low, high = np.where(below, middle, low), np.where(below, high, middle)
        t = np.where(h == 100*self.high, 1., low+.5*(high-low))
        return 100*_black_compress(t*self.span, self.black, invert=True)

    def _map_appearance(self, points, invert):
        points = np.asarray(points, dtype=float)
        if points.shape[-1:] != (3,) or not np.isfinite(points).all():
            raise ValueError('Tone input must contain finite (J_A, a, b) triples')
        if not self.active:
            return points.copy()
        ja, ab = points[..., 0], points[..., 1:]
        chroma = np.hypot(ab[..., 0], ab[..., 1])
        root_chroma = math.sqrt(HK)*np.sqrt(chroma)
        height = np.hypot(ja, root_chroma)
        mapped = self.inverse(height) if invert else self.remap(height)
        ratio = np.divide(mapped, height, out=np.ones_like(height), where=height > 0.)
        j_fraction = np.divide(ja, height, out=np.zeros_like(ja), where=height > 0.)
        c_fraction = np.divide(root_chroma, height, out=np.zeros_like(height), where=height > 0.)**2
        denominator = np.hypot(c_fraction, 2*j_fraction*ratio)+c_fraction
        gain = np.divide(2*ratio**2, denominator, out=np.ones_like(height), where=height > 0.)
        ja, ab = ja*gain, ab*gain[..., None]
        return np.concatenate((ja[..., None], ab), axis=-1)

    def forward(self, points):
        """Apply the Tone curve to signed appearance triples."""
        return self._map_appearance(points, False)

    def inverse_appearance(self, points):
        """Undo 3A on signed appearance triples before Warp."""
        return self._map_appearance(points, True)


def prepare_tone(settings=ToneSettings(), *, full_fields=False):
    if not isinstance(settings, ToneSettings):
        raise TypeError('tone must be ToneSettings')
    shadows, midtones, highlights = settings.input_nits
    fit = _finite(settings.fit, (), 'Tone fit').item()
    reference = _finite(settings.reference_nits, (), 'Viewing reference').item()
    peak = _finite(settings.peak_nits, (), 'Tone peak').item()
    if reference != 203.:
        raise ValueError('This experiment supports the reference Model at D65 / 203 nits')
    if not -2. <= fit <= 2.:
        raise ValueError('The evaluated Tone fit domain is [-2, 2]')
    peak = _smooth_cap(_smooth_floor(peak, 2.*reference), 10000.)
    target = nits_to_j((0., LOW_Y*reference, .18*reference, reference, peak), reference)
    target[0], target[3] = 0., 1.
    source = nits_to_j((0., shadows, midtones, TONE_INPUT_WHITE_NITS, highlights), reference)
    for i in (1, 2):
        source[i] = max(source[i], source[i-1]+.001)
    black = float(nits_to_j(settings.black_compression_nits, reference))
    compressed = _black_compress(source, black)
    span = float(compressed[-1])
    knots = compressed/span
    width = .05*2.**(-fit)
    slope = float(np.min(np.diff(target)/np.diff(knots)))
    residual = np.maximum(0., np.diff(target)-slope*np.diff(knots))
    norms = np.array([kernel(1., left, right, width) for left, right in zip(knots[:-1], knots[1:])])
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError('Tone kernel normalization is outside the practical domain')
    fl, aw = viewing(reference)
    prepared = PreparedTone(settings, reference, peak, fl, aw, GAMMA,
                            readonly(source), readonly(target), black, span, readonly(knots),
                            width, slope, readonly(residual), readonly(norms),
                            black != 0. or not np.array_equal(source, target), float(target[-1]))
    # An exact reset has an exact native bypass and needs no image resource.
    return replace(prepared, table=build_runtime_table(prepared, TONE_CELLS) if prepared.active or full_fields else None)


@dataclass(frozen=True)
class PreparedGrade:
    linear: PreparedLinear
    tone: PreparedTone
    space: str
    warp: Warp6Settings
    adaptance: AdaptanceSettings
    appearance: AppearanceSettings
    output: OutputSettings
    full_fields: bool = False
    parameters: Optional['PreparedParameters'] = None

    @property
    def linear_rgb(self): return self.linear.rgb_matrix

    @property
    def identity_grade(self):
        return (np.array_equal(self.linear.xyz_matrix, np.eye(3))
                and not (self.tone.active or self.warp.active
                         or any(any(row) for row in self.adaptance.targets)
                         or self.appearance != AppearanceSettings()))

    @property
    def to_cones(self): return self.linear.to_cones
    @property
    def from_cones(self): return self.linear.from_cones
    @property
    def linear_to_cones(self): return self.linear.linear_to_cones
    @property
    def fl(self): return self.tone.fl
    @property
    def aw(self): return self.tone.aw
    @property
    def gamma(self): return self.tone.gamma
    @property
    def table(self): return self.tone.table

    @property
    def boundary(self) -> PreparedBoundary:
        """Packaged working-space capacity tables shared with the native guard."""
        return _prepared_grade_boundary(self.fl, self.aw, self.gamma)

    @staticmethod
    def _validate_rgba(rgba):
        pixels = np.asarray(rgba, dtype=np.float64)
        if pixels.shape[-1:] != (4,) or not np.isfinite(pixels).all():
            raise ValueError('RGBA input must contain finite four-channel pixels')
        return pixels

    def _chart_from_response(self, response):
        red, green, blue = np.moveaxis(response, -1, 0)
        ca = (red - green) + (blue - green) / 11.
        cb = ((red - blue) + (green - blue)) / 9.
        factor = (1204. / self.aw) * eccentricity(np.arctan2(cb, ca))
        ja = 100. * signed_power((2. * red + green + .05 * blue) / self.aw, self.gamma)
        return np.stack((ja, ca * factor, cb * factor), axis=-1)

    def _encode(self, rgb):
        cones = np.asarray(rgb, dtype=np.float64) @ self.linear.linear_to_cones.T
        power = self.fl ** .42 * np.abs(cones) ** .42
        denominator = power + 27.13
        # The DCTL opens a response above 200 as 40000 / (400 - response).
        # In terms of cone power the same branch is linear and has no pole.
        magnitude = np.where(power <= 27.13, 400. * power / denominator,
                             (40000. / 10852.) * denominator)
        return self._chart_from_response(np.sign(cones) * magnitude)

    def _responses(self, q):
        ja, a, b = np.moveaxis(q, -1, 0)
        achromatic = self.aw * signed_power(ja / 100., 1. / self.gamma)
        scale = self.aw / (1204. * eccentricity(np.arctan2(b, a)))
        return np.stack((achromatic, a * scale, b * scale), axis=-1) @ INVERSE.T

    def _physical_chart(self, q):
        response = self._responses(q)
        magnitude = np.abs(response)
        extended = magnitude > 200.
        if not np.any(extended):
            return q
        response[extended] = np.sign(response[extended]) * (400. - 40000. / magnitude[extended])
        closed = self._chart_from_response(response)
        return np.where(np.any(extended, axis=-1, keepdims=True), closed, q)

    def _decode_cones(self, q):
        response = self._responses(q)
        if np.any(np.abs(response) >= 400.) or not np.isfinite(response).all():
            raise ValueError('Appearance output is outside the response decoder domain')
        cone = (np.sign(response)
                * (27.13 * np.abs(response) / (400. - np.abs(response))) ** (1. / .42)
                / self.tone.fl)
        return cone

    def _decode(self, q):
        return self._decode_cones(q) @ self.linear.from_cones.T

    def _output_curve(self, height, opponents, capacity):
        """Blend controls by fourth-power normalized RGB deficits at the boundary."""
        thresholds = self.output
        if not np.any(np.asarray((thresholds.magenta_limit, thresholds.yellow_limit,
                                  thresholds.cyan_limit)) > 1.):
            return (np.ones_like(height), np.ones_like(height),
                    np.full_like(height, thresholds.roll_off))
        chroma = np.hypot(opponents[:, 0], opponents[:, 1])
        direction = np.divide(opponents, chroma[:, None], out=np.zeros_like(opponents),
                              where=chroma[:, None] > 0.)
        boundary_rgb = self._decode(np.column_stack((height, direction * capacity[:, None])))
        deficit = np.maximum(np.max(boundary_rgb, axis=-1, keepdims=True) - boundary_rgb, 0.)
        largest = np.max(deficit, axis=-1, keepdims=True)
        weights = np.divide(deficit, largest, out=np.full_like(deficit, 1. / 3.),
                            where=largest > 0.) ** 4
        weights /= np.sum(weights, axis=-1, keepdims=True)
        # R/G/B deficits correspond to cyan/magenta/yellow controls.
        threshold_values = np.asarray((thresholds.cyan_threshold,
                                       thresholds.magenta_threshold,
                                       thresholds.yellow_threshold))
        limit_values = np.asarray((thresholds.cyan_limit,
                                   thresholds.magenta_limit,
                                   thresholds.yellow_limit))
        threshold = 1. - weights @ (1. - threshold_values)
        limit = 1. + weights @ (limit_values - 1.)
        return (threshold, limit,
                np.full_like(height, thresholds.roll_off))

    def _limit(self, chart, opened):
        """Limit radius at fixed J_A and hue, with one secant face correction."""
        data = self.boundary
        q = chart.reshape(-1, 3)
        rgb = opened[..., :3].reshape(-1, 3)
        limited = rgb.copy()
        ja = q[:, 0]
        black = ja <= 0.
        white = ja >= data.white
        limited[black] = 0.
        limited[white] = BOUNDARY_MAXIMUM
        source_rgb = opened[..., :3].reshape(-1, 3)
        preserve = np.zeros(len(source_rgb), dtype=bool)
        if self.identity_grade:
            preserve = np.all((source_rgb >= 0.) & (source_rgb <= BOUNDARY_MAXIMUM), axis=-1)
        chroma = np.hypot(q[:, 1], q[:, 2])
        active = ~(black | white) & (chroma > 0.)
        if np.any(active):
            height = ja[active]
            opponents = q[active, 1:]
            hue = np.arctan2(opponents[:, 1], opponents[:, 0])
            capacity = height * lookup_capacity(
                data.tables[SPACES.index(self.space)], height, hue, data.white)
            ratio = np.divide(chroma[active], capacity, out=np.zeros_like(capacity),
                              where=capacity > 0.)
            threshold, limit, rolloff = self._output_curve(height, opponents, capacity)
            compressed = _output_compress(ratio, threshold, limit, rolloff)
            soft = (limit > 1.) & (threshold < 1.) & (ratio > threshold)
            preserve[active] &= ~soft
            radius = np.where(soft, capacity * compressed,
                              np.minimum(chroma[active], capacity))
            candidate = q[active].copy()
            candidate[:, 1:] *= (radius / chroma[active])[:, None]
            trial = self._decode(candidate)
            neutral = self._decode(np.column_stack((height, np.zeros_like(opponents))))
            delta = trial - neutral
            low = (trial < 0.) & (delta < 0.)
            high = (trial > BOUNDARY_MAXIMUM) & (delta > 0.)
            target = np.where(low, BOUNDARY_MARGIN, BOUNDARY_MAXIMUM - BOUNDARY_MARGIN)
            ratios = np.divide(target - neutral, delta,
                               out=np.ones_like(trial), where=low | high)
            scale = np.clip(np.min(ratios, axis=-1), 0., 1.)
            repair = scale < 1.
            if np.any(repair):
                corrected = candidate[repair]
                corrected[:, 1:] *= (scale[repair] * LOOKUP_SAFETY_SCALE)[:, None]
                trial[repair] = self._decode(corrected)
            reduced = repair | (radius < chroma[active])
            limited[active] = np.where(reduced[:, None], trial, rgb[active])

        # A float32 face can round outward after conversion to scene RGB.
        np.clip(limited, 0., BOUNDARY_MAXIMUM, out=limited)
        limited[preserve] = source_rgb[preserve]
        result = opened.copy()
        result[..., :3] = limited.reshape(opened[..., :3].shape)
        affected = np.any(result[..., :3] != opened[..., :3], axis=-1)
        return opened, result, affected

    def _adaptance(self, q, *, inverse=False):
        settings = self.adaptance
        targets = np.asarray(settings.targets, dtype=np.float64)
        if not np.any(targets):
            return q.copy()
        height = np.abs(q[..., 0])
        anchors = 100. * np.asarray(self.tone.target[1:], dtype=np.float64)
        target = _adaptance_targets_at(anchors, targets, height)
        reach = settings.half_influence_saturation * height
        ab = adaptance_displacement(q[..., 1:], target, reach, inverse=inverse)
        return np.concatenate((q[..., :1], ab), axis=-1)

    @staticmethod
    def _appearance_gain(q, settings):
        q = np.asarray(q, dtype=np.float64)
        chroma = np.hypot(q[..., 1], q[..., 2])
        height = np.abs(q[..., 0])
        if not np.any(chroma):
            return q.copy()
        mapped = _appearance_radius(chroma, height, settings)
        gain = np.divide(mapped, chroma, out=np.ones_like(mapped), where=chroma > 0.)
        return np.concatenate((q[..., :1], q[..., 1:] * gain[..., None]), axis=-1)

    def _process(self, rgba):
        pixels = self._validate_rgba(rgba)
        q = apply_warp(self._encode(pixels[..., :3]), self.warp)
        q = self.tone.forward(q)
        q = self._adaptance(q)
        q = self._appearance_gain(q, self.appearance)
        return self._physical_chart(q), pixels

    def appearance_rgb(self, rgba):
        _rgb, appearance = self.analyze_rgb(rgba)
        return appearance

    def appearance_from_rgb(self, rgba):
        """Encode already-final working RGB in the appearance chart."""
        pixels = self._validate_rgba(rgba)
        cones = pixels[..., :3] @ self.linear.to_cones.T
        encoded = encode_cones(cones, constants=(self.tone.fl, self.tone.aw))
        result = np.concatenate((encoded.ja[..., None], encoded.q[..., 1:],
                                 pixels[..., 3, None]), axis=-1)
        return result

    def analyze_rgb(self, rgba):
        """Evaluate the final RGB and appearance state in one pipeline pass."""
        output = self.forward_rgb(rgba)
        return output, self.appearance_from_rgb(output)

    def _open_result(self, rgba):
        q, pixels = self._process(rgba)
        if self.identity_grade:
            return q, pixels.copy()
        return q, np.concatenate((self._decode(q), pixels[..., 3:]), axis=-1)

    def inspect_rgb(self, rgba):
        """Return open and limited RGBA plus the affected-pixel mask."""
        return self._limit(*self._open_result(rgba))

    def inspect_output_rgb(self, rgba):
        """Inspect already-graded working RGB without applying Grade stages."""
        pixels = self._validate_rgba(rgba)
        appearance = self.appearance_from_rgb(pixels)[..., :3]
        return self._limit(appearance, pixels.copy())

    def forward_rgb(self, rgba):
        if self.output.limit_to_gamut:
            return self.inspect_rgb(rgba)[1]
        return self.forward_rgb_open(rgba)

    def forward_rgb_open(self, rgba):
        """Decode the signed open-range Grade used by CPU Stack baking."""
        return self._open_result(rgba)[1]


def prepare(settings: Settings = Settings(), *, full_fields=False, previous=None):
    """Prepare one immutable complete Grade snapshot without Blender access."""
    if not isinstance(settings, Settings):
        raise TypeError('settings must be Settings')
    if previous is not None and not isinstance(previous, PreparedGrade):
        raise TypeError('previous must be PreparedGrade')
    first = (previous.linear if previous is not None
             and previous.linear.settings == settings.linear
             and previous.space == settings.space
             else prepare_linear(settings.linear, settings.space))
    second = (previous.tone if previous is not None
              and previous.tone.settings == settings.tone
              and (previous.tone.table is None or (
                  previous.tone.table.cells == TONE_CELLS
                  and previous.tone.table.pixels.shape == (
                      (TONE_CELLS+TEXTURE_WIDTH)//TEXTURE_WIDTH, TEXTURE_WIDTH, 4)))
              and (not full_fields or previous.tone.table is not None)
              else prepare_tone(settings.tone, full_fields=full_fields))
    return PreparedGrade(first, second, settings.space, settings.warp,
                         settings.adaptance, settings.appearance,
                         settings.output, full_fields)


def prepare_update(settings, previous):
    """Prepare a value snapshot, reusing unchanged immutable field payloads.

    The caller owns native update admission and revision identity. Reuse here
    transfers no publication authority and never mutates the prior snapshot.
    """
    if not isinstance(settings, Settings):
        raise TypeError('settings must be Settings')
    if not isinstance(previous, PreparedGrade):
        raise TypeError('previous must be PreparedGrade')
    return prepare(settings, full_fields=previous.full_fields, previous=previous)
