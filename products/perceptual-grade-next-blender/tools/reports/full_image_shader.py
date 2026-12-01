"""Measure a full-resolution Eevee render of the installed Shader Grade."""

from pathlib import Path
from time import perf_counter


def _scene(bpy, width, height, workload, fixture):
    scene = bpy.context.scene
    for obj in tuple(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.use_compositing = False
    scene.render.film_transparent = False
    scene.render.filter_size = 0.01
    scene.eevee.taa_samples = 1
    scene.eevee.taa_render_samples = 1
    scene.eevee.use_taa_reprojection = False
    settings = scene.render.image_settings
    settings.file_format = "OPEN_EXR"
    settings.color_depth = "32"
    settings.color_mode = "RGBA"
    settings.exr_codec = "NONE"
    settings.color_management = "OVERRIDE"
    settings.linear_colorspace_settings.name = "Linear Rec.2020"

    camera_data = bpy.data.cameras.new("Perceptual Grade full-image Shader camera")
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = 2.0
    camera = bpy.data.objects.new("Perceptual Grade full-image Shader camera", camera_data)
    scene.collection.objects.link(camera)
    camera.location = (0.0, 0.0, 2.0)
    scene.camera = camera

    aspect = height / width
    mesh = bpy.data.meshes.new("Perceptual Grade full-image Shader plane")
    mesh.from_pydata(((-1.0, -aspect, 0.0), (1.0, -aspect, 0.0),
                      (1.0, aspect, 0.0), (-1.0, aspect, 0.0)), (), ((0, 1, 2, 3),))
    uv = mesh.uv_layers.new(name="Perceptual Grade full-image Shader UV")
    for item, coordinate in zip(uv.data, ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
        item.uv = coordinate
    mesh.update()
    plane = bpy.data.objects.new("Perceptual Grade full-image Shader plane", mesh)
    scene.collection.objects.link(plane)

    material = bpy.data.materials.new("Perceptual Grade full-image Shader material")
    material.use_nodes = True
    plane.data.materials.append(material)
    tree = material.node_tree
    tree.nodes.clear()
    coordinates = tree.nodes.new("ShaderNodeTexCoord")
    texture = tree.nodes.new("ShaderNodeTexImage")
    texture.interpolation = "Closest"
    tree.links.new(coordinates.outputs["UV"], texture.inputs["Vector"])
    emission = tree.nodes.new("ShaderNodeEmission")
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
    color = texture.outputs["Color"]
    if workload == "grade":
        grade = fixture.grade(tree)
        tree.links.new(color, grade.inputs["Color"])
        tree.links.new(texture.outputs["Alpha"], grade.inputs["Alpha"])
        tree.links.new(grade.outputs["Color"], emission.inputs["Color"])
        fixture.wait_grade(grade)
    else:
        tree.links.new(color, emission.inputs["Color"])
    return scene, texture


def _verify(bpy, scene, fixture, index, size, path):
    # The Render Result datablock can expose zero pixels through RNA. Save
    # the completed frame once, outside the timer, to read its linear values.
    result = bpy.data.images["Render Result"]
    result.save_render(str(path), scene=scene)
    try:
        readback = bpy.data.images.load(str(path), check_existing=False)
        try:
            readback.colorspace_settings.name = "Linear Rec.2020"
            actual_size = tuple(readback.size)
            if actual_size != size:
                raise RuntimeError(f"Shader rendered {actual_size}, expected {size}")

            def pixel_at(x, y):
                offset = 4 * (y * size[0] + x)
                return tuple(readback.pixels[offset:offset + 4])

            return fixture.verify(index, actual_size, pixel_at)
        finally:
            bpy.data.images.remove(readback)
    finally:
        path.unlink()


def run(bpy, config, fixture):
    size = config["width"], config["height"]
    scene, texture = _scene(bpy, *size, config["workload"], fixture)
    exr = Path(config["directory"]) / "shader-verification.exr"
    samples = []
    for index in range(4):
        previous_image = texture.image
        image = fixture.image(index)
        if tuple(image.size) != size:
            raise RuntimeError(f"Shader source has size {tuple(image.size)}, expected {size}")
        texture.image = image
        if previous_image is not None and not previous_image.users:
            bpy.data.images.remove(previous_image)

        started = perf_counter()
        status = bpy.ops.render.render("EXEC_DEFAULT", write_still=False, scene=scene.name)
        elapsed = perf_counter() - started
        if status != {"FINISHED"}:
            raise RuntimeError(f"Eevee render returned {status} for sample {index}")
        witnesses = _verify(bpy, scene, fixture, index, size, exr)
        samples.append({"index": index, "dimensions": list(size), "request_seconds": elapsed,
                        "evaluation_seconds": None, "witnesses": witnesses})
    return samples
