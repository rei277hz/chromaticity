"""Create a detached full native Grade with reset Output on its group inputs."""
from color_tools.kernel import (
    AppearanceSettings, LinearSettings, Settings,
    ToneSettings, ToningSettings, Warp6Settings, prepare,
)
from color_tools.template_build.graph import build_group


def build_example(tree_type='ShaderNodeTree'):
    settings = Settings(
        linear=LinearSettings(exposure=.7, balance=(.15, -.12)),
        tone=ToneSettings(
            input_ev=(1., -.5, .25),
            midtone_contrast=.25,
            shadow_contrast=.1,
            white_contrast=.5,
            merged_black_level=1.,
        ),
        warp=Warp6Settings(
            exposure_stops=(.1, 0., -.1, 0., .1, 0.),
            radial_hue_offset=(2., 0., -3., 0., 1., 0.),
            radial_density=(5.,) * 6,
        ),
        toning=ToningSettings(
            targets=((2., -1.), (-1., 2.), (3., 1.), (-2., -1.), (1., 2.)),
        ),
        appearance=AppearanceSettings(
            saturation_contrast=1.1,
            saturation_stops=.1,
            shadow_saturation=.25,
            highlight_saturation=-.1,
        ),
    )
    prepared = prepare(settings)
    built = build_group(prepared, tree_type, name='Full native Grade example')
    print('Detached group:', built.tree.name, 'expanded nodes:', built.stats.expanded_nodes)
    print('Packed helper bytes:', built.stats.texture_bytes)
    print('Connect and retain built.tree before saving; dispose after removing its users.')
    return built


if __name__ == '__main__':
    built = build_example()
