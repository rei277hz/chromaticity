"""Create a detached full native grade; run with the component available in Blender."""
from color_tools.kernel import (
    AdaptanceSettings, AppearanceSettings, LinearSettings, OutputSettings,
    Settings, ToneSettings, Warp6Settings, prepare,
)
from color_tools.template_build.graph import build_group


def build_example(tree_type='ShaderNodeTree'):
    settings = Settings(
        linear=LinearSettings(exposure=.7, balance=(.15, -.12)),
        tone=ToneSettings(input_nits=(8., 40., 235., 1150.), fit=0),
        warp=Warp6Settings(
            exposure_stops=(.1, .1, .1, .1, .1, .1),
            radial_spread=(5., 5., 5., 5., 5., 5.),
        ),
        adaptance=AdaptanceSettings(
            targets=((2., -1.), (-1., 2.), (3., 1.), (-2., -1.)),
        ),
        appearance=AppearanceSettings(saturation_contrast=1.1),
        output=OutputSettings(limit_to_gamut=True),
    )
    prepared = prepare(settings, full_fields=True)
    built = build_group(prepared, tree_type, name='Full native Grade example')
    print('Detached group:', built.tree.name, 'expanded nodes:', built.stats.expanded_nodes)
    print('Packed helper bytes:', built.stats.texture_bytes)
    print('Connect and retain built.tree before saving; dispose after removing its users.')
    return built


if __name__ == '__main__':
    built = build_example()
