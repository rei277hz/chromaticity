"""Independent complete grade in XYZ, with explicit RGB boundary adapters."""
from dataclasses import dataclass, field
import colour
import numpy as np
from .appearance import (
    CAT16, close_chart, cone_wire, encode_cones, expand_wire, open_wire,
    response_constants, response_from_state, state_from_response,
)
from .dctl_stages import (ToneStageSettings, AdaptanceSettings,
                           AppearanceSettings, ToneStage, AdaptanceStage,
                           AppearanceStage)
from .warp6 import Warp6Settings, Warp6
from ..color_core.scaled import Scalar as S, dot
from .export import (
    OutputCompressionSettings, OutputDensitySettings, apply_output_effects, inverse_output_effects,
)
from .output_direct import (
    DirectFocusDensityOutputSettings, DirectFocusOutputSettings, direct_focus_output,
)
from .cube import context as cube_context
from ..perceptual_grade_core.model.hk_guard import guard
from .responses import State


WHITES = {'D65': (.3127, .329), 'D60': (.32161671, .33761992), 'ACES': (.32168, .33767),
          'D50': (.34567, .35850), 'D55': (.33242, .34743), 'D75': (.29903, .31488),
          'DCI': (.314, .351), 'E': (1/3, 1/3)}
RGB_SPACES = {'Linear Rec.709': 'ITU-R BT.709', 'Linear Rec.2020': 'ITU-R BT.2020', 'ACEScg': 'ACEScg'}


@dataclass(frozen=True)
class LinearSettings:
    exposure: float = 0.
    source_xy: tuple = WHITES['D65']
    balance: tuple = (0., 0.)
    spread: tuple = (0., 0.)
    heading: tuple = (0., 0.)
    # Optional authoritative complete XYZ matrix; replaces control construction.
    matrix: tuple | None = None


@dataclass(frozen=True)
class Settings:
    white: str = 'D65'
    linear: LinearSettings = field(default_factory=LinearSettings)
    warp: Warp6Settings = field(default_factory=Warp6Settings)
    tone: ToneStageSettings = field(default_factory=ToneStageSettings)
    adaptance: AdaptanceSettings = field(default_factory=AdaptanceSettings)
    appearance: AppearanceSettings = field(default_factory=AppearanceSettings)
    output_compression: OutputCompressionSettings = field(default_factory=OutputCompressionSettings)
    output_density: OutputDensitySettings = field(default_factory=OutputDensitySettings)
    # Optional Resolve Direct Focus Chroma Rational output stage.
    output_direct_focus: DirectFocusOutputSettings | None = None
    # Direct Focus Density keeps the same shoulder with implicit steering controls.
    output_direct_focus_density: DirectFocusDensityOutputSettings | None = None

    def __post_init__(self):
        for name, kind in (("warp", Warp6Settings), ("tone", ToneStageSettings),
                           ("adaptance", AdaptanceSettings), ("appearance", AppearanceSettings),
                           ("output_compression", OutputCompressionSettings),
                           ("output_density", OutputDensitySettings),
                           ("output_direct_focus", DirectFocusOutputSettings),
                           ("output_direct_focus_density", DirectFocusDensityOutputSettings)):
            value = getattr(self, name)
            if name in ("output_direct_focus", "output_direct_focus_density") and value is None:
                continue
            if isinstance(value, dict):
                object.__setattr__(self, name, kind(**value))
            elif not isinstance(value, kind):
                raise TypeError(f"{name} must be {kind.__name__} or a settings object")
        if self.output_direct_focus is not None and self.output_direct_focus_density is not None:
            raise ValueError("Only one Direct Focus output variant may be configured")

    @property
    def direct_focus(self) -> DirectFocusOutputSettings | DirectFocusDensityOutputSettings | None:
        return self.output_direct_focus or self.output_direct_focus_density


def xyz_from_xy(xy):
    return np.asarray(colour.xy_to_XYZ(np.asarray(xy, dtype=np.float64)), dtype=np.float64)


def adaptation(source, destination, method='CAT16'):
    return np.asarray(colour.adaptation.matrix_chromatic_adaptation_VonKries(
        np.asarray(source), np.asarray(destination), transform=method), dtype=np.float64)


def rgb_matrix(space):
    rgb = colour.RGB_COLOURSPACES[RGB_SPACES[space]]
    return np.asarray(colour.normalised_primary_matrix(rgb.primaries, rgb.whitepoint), dtype=np.float64)


def source_white(point):
    """Project clamped xy onto the independently constructed CAT16-positive polygon."""
    point = np.asarray(point, dtype=np.float64)
    if point.shape != (2,):
        raise ValueError('Source xy must have two components')
    if not np.isfinite(point).all():
        raise ValueError('Source xy must be finite')
    point = np.clip(point, 0, .9)
    normals = CAT16[:, :2]-CAT16[:, 2, None]
    offsets = CAT16[:, 2]-.002*np.linalg.norm(normals, axis=-1)
    planes = np.vstack((np.column_stack((normals, offsets)), [0, 1, -.002]))
    polygon = np.array([[0., 0.], [.9, 0.], [.9, .9], [0., .9]])
    for a, b, c in planes:
        vertices = []
        for p, q in zip(polygon, np.roll(polygon, -1, axis=0)):
            fp, fq = a*p[0]+b*p[1]+c, a*q[0]+b*q[1]+c
            if fp >= 0:
                vertices.append(p)
            if (fp >= 0) != (fq >= 0):
                vertices.append(p+fp/(fp-fq)*(q-p))
        polygon = np.array(vertices)
    if np.all(planes[:, :2] @ point+planes[:, 2] >= 0):
        return point
    starts, ends = polygon, np.roll(polygon, -1, axis=0)
    edges = ends-starts
    t = np.clip(np.sum((point-starts)*edges, axis=-1)/np.sum(edges*edges, axis=-1), 0, 1)
    candidates = starts+t[:, None]*edges
    return candidates[np.argmin(np.sum((candidates-point)**2, axis=-1))]


def linear_matrix(settings, white):
    values = np.array([settings.exposure, *settings.balance, *settings.spread, *settings.heading])
    if not np.isfinite(values).all() or any(len(getattr(settings, name)) != 2 for name in ('balance', 'spread', 'heading')):
        raise ValueError('Linear controls must be finite, with two directional axes')
    source = source_white(settings.source_xy)
    if settings.matrix is not None:
        matrix = np.asarray(settings.matrix, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError('Authoritative XYZ matrix must be finite and 3 by 3')
        return matrix.copy()
    white_xy = np.asarray(colour.XYZ_to_xy(white))
    # I + a change makes equal whites exactly I, without a tolerance boundary.
    ratios = (CAT16 @ white)/(CAT16 @ xyz_from_xy(source))
    cat = np.eye(3)+np.linalg.inv(CAT16) @ np.diag(ratios-1) @ CAT16
    if np.any(values[1:] != 0):
        primaries = np.array([[.64, .33], [.15, .06]])
        anchors = colour.XYZ_to_xy(xyz_from_xy(primaries) @ adaptation(xyz_from_xy(WHITES['D65']), white).T)
        anchors = white_xy+.3*(anchors-white_xy)
        targets = []
        for xy, balance, spread, heading in zip(anchors, settings.balance, settings.spread, settings.heading):
            angle = np.deg2rad(float(np.remainder(heading, 360)))
            rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            direction = rotation @ (xy-white_xy)
            point = [S(v)+(1+S(spread)/100)*d for v, d in zip(white_xy, direction)]
            point[1] = max(S(.01), point[1])
            gain = (-S(balance)).exp2()
            targets.append([point[0]/point[1]*gain, gain, (1-point[0]-point[1])/point[1]*gain])
        basis = np.column_stack((white, xyz_from_xy(anchors).T))
        target = np.column_stack((white, np.asarray(targets, dtype=object).T))
        inverse = np.linalg.inv(basis)
        change = [[S(target[i, j])-basis[i, j] for j in range(3)] for i in range(3)]
        directional = [[dot(row, inverse[:, j])+(1. if i == j else 0.)
                        for j in range(3)] for i, row in enumerate(change)]
    else:
        directional = np.eye(3)
    gain = S(settings.exposure).exp2()
    matrix = [[gain*dot(row, cat[:, j]) for j in range(3)] for row in directional]
    if all(abs(v) <= S(np.finfo(np.float64).max) and (not v or v.e >= -1021) for row in matrix for v in row):
        return np.array([[float(v) for v in row] for row in matrix])
    return np.asarray(matrix, dtype=object)


class Model:
    def __init__(self, settings=Settings(), space='Linear Rec.709', *, hk_guard=True):
        if settings.white not in WHITES or space not in RGB_SPACES:
            raise ValueError('Unknown grading white or RGB space')
        if settings.white != 'D65' or settings.tone.reference_nits != 203.:
            raise ValueError('Only cached D65 / 203 nits is supported')
        if not isinstance(settings.output_compression, OutputCompressionSettings):
            raise ValueError('Unknown output compression settings schema')
        if not isinstance(settings.output_density, OutputDensitySettings):
            raise ValueError('Unknown output density settings schema')
        self.hk_guard = bool(hk_guard)
        self.settings, self.space = settings, space
        self.white = xyz_from_xy(WHITES[settings.white])
        rgb_white = xyz_from_xy(colour.RGB_COLOURSPACES[RGB_SPACES[space]].whitepoint)
        self.rgb_to_xyz = rgb_matrix(space)
        if not np.array_equal(rgb_white, self.white):
            self.rgb_to_xyz = adaptation(rgb_white, self.white, 'Bradford') @ self.rgb_to_xyz
        self.xyz_to_rgb = np.linalg.inv(self.rgb_to_xyz)
        self.canonical_to_xyz = adaptation(xyz_from_xy(WHITES['D65']), self.white, 'Bradford') @ rgb_matrix('Linear Rec.709')
        self.xyz_to_canonical = np.linalg.inv(self.canonical_to_xyz)
        if not isinstance(settings.warp, Warp6Settings):
            raise ValueError('Unknown Warp6 settings schema')
        if not isinstance(settings.tone, ToneStageSettings):
            raise ValueError('Unknown Tone stage settings schema')
        if not isinstance(settings.adaptance, AdaptanceSettings):
            raise ValueError('Unknown Adaptance settings schema')
        if not isinstance(settings.appearance, AppearanceSettings):
            raise ValueError('Unknown Appearance settings schema')
        self.linear = linear_matrix(settings.linear, self.white)
        self.warp = Warp6(settings.warp)
        self.tone_stage = ToneStage(settings.tone)
        self.tone = self.tone_stage
        self.adaptance_stage = AdaptanceStage(settings.adaptance, self.tone_stage)
        self.appearance_stage = AppearanceStage(settings.appearance)
        self.white_cones = CAT16 @ self.white
        self.cones_to_xyz = np.linalg.inv(CAT16) @ np.diag(self.white_cones)
        self.fl, self.aw = response_constants(self.tone.reference)
        self.rgb_white = self.white
        self.to_acescg = (np.linalg.inv(rgb_matrix('ACEScg'))
                          @ adaptation(self.rgb_white, xyz_from_xy(WHITES['ACES']), 'Bradford') @ self.rgb_to_xyz)
        self.acescg_y = rgb_matrix('ACEScg')[1]
        self.native_matrix = (np.linalg.inv(rgb_matrix('ACEScg'))
                              @ adaptation(self.rgb_white, xyz_from_xy(WHITES['ACES']), 'Bradford')
                              @ self.cones_to_xyz)
        self.native_to_xyz = self.cones_to_xyz @ np.linalg.inv(self.native_matrix)

    @property
    def boundary(self):
        return cube_context(self.fl, self.aw, self.native_matrix)

    @property
    def nonlinear_active(self):
        return (self.warp.settings.active or self.tone_stage.active
                or self.adaptance_stage.active or self.appearance_stage.active)

    def encode_cones(self, cones):
        return encode_cones(cones, self.tone.reference, (self.fl, self.aw))

    def enter_native(self, values):
        """Encode signed AP1 input in the opened grading chart."""
        native = self._triples(values)
        cones = native[..., 1, None] + (native - native[..., 1, None]) @ np.linalg.inv(self.native_matrix).T
        return state_from_response(open_wire(cone_wire(cones, self.fl)), self.aw)

    def grade_state(self, state):
        warped = self.warp.apply_state(state)
        toned = self.tone_stage.apply_state(warped)
        adapted = self.adaptance_stage.apply_state(toned)
        return self.appearance_stage.apply_state(adapted)

    def inverse_grade_state(self, state):
        appearance = self.appearance_stage.inverse_state(state)
        adaptance = self.adaptance_stage.apply_state(appearance, inverse=True)
        tone = self.tone_stage.inverse_state(adaptance)
        return self.warp.apply_state(tone, inverse=True)

    @staticmethod
    def _triples(values):
        values = np.asarray(values, dtype=np.float64)
        if values.shape[-1:] != (3,) or not np.isfinite(values).all():
            raise ValueError('Input must contain finite triples')
        return values

    def _export_wire(self, wire):
        """Run H-K repair and Output effects in physical cone-response coordinates."""
        source = state_from_response(wire, self.aw)
        physical = (State(*guard(source.q, source.energy, source.energy))
                    if self.hk_guard else source)
        mapped = apply_output_effects(physical, self.settings.output_density,
                                      self.settings.output_compression)
        changed = (mapped.energy != source.energy) | np.any(mapped.q[..., 1:] != source.q[..., 1:], axis=-1)
        if not np.any(changed):
            return wire
        return np.where(changed[..., None], response_from_state(mapped, self.aw), wire)

    def _forward(self, values, input_matrix, output_matrix, apply_linear=True, export=True):
        values = self._triples(values)
        input_white = np.linalg.solve(input_matrix, self.white)
        xyz = (values[..., 1, None] * self.white
               + (values - values[..., 1, None] * input_white) @ input_matrix.T)
        if apply_linear:
            xyz = xyz @ self.linear.T
        cones = xyz[..., 1, None] + ((xyz - xyz[..., 1, None] * self.white) @ CAT16.T) / self.white_cones
        wire = cone_wire(cones, self.fl)
        if self.nonlinear_active:
            source = state_from_response(open_wire(wire), self.aw)
            graded = self.grade_state(source)
            wire = close_chart(response_from_state(graded, self.aw))
        if export:
            wire = self._export_wire(wire)
        if export and self.settings.direct_focus is not None:
            xyz = direct_focus_output(wire, self.settings.direct_focus)
        else:
            cones = expand_wire(wire, self.fl)
            xyz = self.white * cones[..., 1, None] + (cones - cones[..., 1, None]) @ self.cones_to_xyz.T
        output_white = output_matrix @ self.white
        return (xyz[..., 1, None] * output_white
                + (xyz - xyz[..., 1, None] * self.white) @ output_matrix.T)

    def forward_native(self, values, export=True, apply_linear=True):
        """Evaluate signed AP1 input and return AP1 RGB at the same boundary."""
        return self._forward(values, self.native_to_xyz, np.linalg.inv(self.native_to_xyz),
                             apply_linear=apply_linear, export=export)

    def inverse_prior(self, xyz):
        """Analytic preimage where Output's physical repair is inactive."""
        xyz = self._triples(xyz)
        if self.settings.direct_focus is not None:
            wire = direct_focus_output(xyz, self.settings.direct_focus, inverse=True)
        else:
            cones = xyz[..., 1, None] + ((xyz - xyz[..., 1, None] * self.white) @ CAT16.T) / self.white_cones
            wire = cone_wire(cones, self.fl)
        physical = state_from_response(wire, self.aw)
        physical = inverse_output_effects(physical, self.settings.output_density,
                                          self.settings.output_compression)
        wire = response_from_state(physical, self.aw)
        if self.nonlinear_active:
            state = self.inverse_grade_state(state_from_response(open_wire(wire), self.aw))
            wire = close_chart(response_from_state(state, self.aw))
        cones = expand_wire(wire, self.fl)
        before = cones[..., 1, None] * self.white + (cones - cones[..., 1, None]) @ self.cones_to_xyz.T
        return before @ np.linalg.inv(np.asarray(self.linear, dtype=np.float64)).T

    def nonlinear_xyz(self, xyz):
        return self._forward(xyz, np.eye(3), np.eye(3), False)

    def forward_xyz(self, xyz):
        return self._forward(xyz, np.eye(3), np.eye(3))

    def forward(self, rgb):
        return self._forward(rgb, self.rgb_to_xyz, self.xyz_to_rgb)

    def inverse_xyz(self, xyz):
        from .inverse import solve
        return solve(self, xyz)

    def inverse(self, rgb):
        from .inverse import InverseResult
        rgb = np.asarray(rgb, dtype=np.float64)
        if rgb.shape[-1:] != (3,):
            raise ValueError('Inverse input must have a final dimension of three')
        xyz = rgb[..., 1, None] * self.white + (rgb - rgb[..., 1, None]) @ self.rgb_to_xyz.T
        result = self.inverse_xyz(xyz)
        value = result.value
        recovered = value[..., 1, None] + (value - value[..., 1, None] * self.white) @ self.xyz_to_rgb.T
        return InverseResult(recovered, result.residual, result.status)
