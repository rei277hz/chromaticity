"""Create one detached native group in a host with this component on sys.path.

No active scene, material, compositor, render settings, or user data is replaced.
The returned BuiltGrade owns the new group and its packed parameter images.
"""
from color_tools.kernel import LinearSettings, Settings, ToneSettings, prepare
from color_tools.template_build.graph import build_group


def build_example(tree_type='ShaderNodeTree'):
    settings = Settings(
        linear=LinearSettings(exposure=.7, source_xy=(.34, .36),
                              balance=(.15, -.12), spread=(20., -15.), heading=(8., -12.)),
        tone=ToneSettings(input_nits=(8., 40., 1150.)),
        space='Linear Rec.709',
    )
    prepared = prepare(settings, full_fields=True)
    built = build_group(prepared, tree_type, name='Linear + Tone example')
    print('Created detached group:', built.tree.name)
    print('Expanded nodes:', built.stats.expanded_nodes)
    print('Coefficient images owned by this result:', [image.name for image in built.images])
    print('Connect built.tree to a native group node before saving it in a project.')
    print('After removing its users, call built.dispose() to release the owned resources.')
    return built


if __name__ == '__main__':
    # Use 'CompositorNodeTree' to create the corresponding compositor group.
    built = build_example()
