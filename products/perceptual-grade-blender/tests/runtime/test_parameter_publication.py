"""Fixed helper banks remain shared, selected, and pinned across lifecycles."""

import importlib
from importlib.resources import files
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np


SPACE = "Linear Rec.709"


class PixelBuffer:
    def __init__(self, values, shape):
        self.values = np.asarray(values, dtype=np.float32).reshape(shape)

    def foreach_get(self, output):
        output[:] = self.values.ravel()

    def foreach_set(self, values):
        self.values = np.asarray(values, dtype=np.float32).reshape(self.values.shape).copy()


class Image(dict):
    def __init__(self, pointer, *, schema, content_key, content_signature,
                 role_key, role, shape, users=0, fake=False, fill=0.):
        super().__init__()
        self.pointer = pointer
        self.size = (shape[1], shape[0])
        self.users = users
        self.use_fake_user = fake
        self.live = True
        self.raise_when_removed = False
        self.is_dirty = False
        self.packed_file = object()
        pixels = np.full(shape, fill, dtype=np.float32)
        self.pixels = PixelBuffer(pixels, shape)
        self["_perceptual_grade_parameter_schema"] = schema
        self[content_key] = content_signature(self.pixels.values)
        self[role_key] = role

    def as_pointer(self):
        if not self.live and self.raise_when_removed:
            raise ReferenceError("removed image wrapper")
        return self.pointer if self.live else 0

    def get(self, *args):
        if not self.live and self.raise_when_removed:
            raise ReferenceError("removed image wrapper")
        return super().get(*args)

    def __eq__(self, other):
        return self is other

    __hash__ = object.__hash__


class Nodes(dict):
    """Blender collections support lookup by name and iterate over nodes."""

    def __iter__(self):
        return iter(self.values())


class Tree(dict):
    def __init__(self, templates, tree_type, owner, banks, active=0, generation=1,
                 roles=(), bank_images=None):
        super().__init__()
        self.bl_idname = tree_type
        self["_perceptual_grade_parameter_owner"] = owner
        self["_perceptual_grade_parameter_owner_node_uuid"] = None
        self[templates.KERNEL_WORKING_SPACE] = SPACE
        self["_perceptual_grade_complete"] = True
        self["_perceptual_grade_parameter_bank_0"] = banks[0]
        self["_perceptual_grade_parameter_bank_1"] = banks[1]
        self["_perceptual_grade_parameter_active_bank"] = active
        self["_perceptual_grade_parameter_generation"] = generation
        selector = Node({"_perceptual_grade_parameter_selector": True})
        selector.bl_idname = ("ShaderNodeValue" if tree_type == "ShaderNodeTree"
                              else "ShaderNodeMath")
        selector.operation = "ADD"
        selector.outputs = {"Value": SimpleNamespace(
            default_value=float(active), links=(object(),),
        )}
        selector.inputs = {
            0: SimpleNamespace(default_value=float(active), is_linked=False),
            1: SimpleNamespace(default_value=0.0, is_linked=False),
            "Switch": SimpleNamespace(default_value=bool(active)),
        }
        self.nodes = Nodes(selector=selector)
        # The immutable Output image is separate from both editable banks.
        self.capacity = CapacityImage({templates.CAPACITY_SPACE: SPACE})
        self.capacity.size = templates.capacity_pixels(SPACE).shape[1::-1]
        record = templates.TemplateStore().record(templates.TemplateVariant("grade", tree_type))
        for name in record.slots[templates.SLOT_CAPACITY]:
            reader = Node()
            reader.image = self.capacity
            self.nodes[name] = reader
        for bank, _primary in enumerate(banks):
            images = bank_images[bank]
            for role in roles:
                reader = Node({
                    "_perceptual_grade_parameter_reader": True,
                    "_perceptual_grade_parameter_reader_bank": bank,
                    "_perceptual_grade_parameter_reader_role": role,
                })
                reader.image = images[role]
                self.nodes[bank, role] = reader


class CapacityImage(dict):
    library = None
    packed_file = object()
    is_dirty = False
    is_float = True
    channels = 4
    colorspace_settings = SimpleNamespace(name="Non-Color")
    alpha_mode = "CHANNEL_PACKED"
    use_half_precision = False


class Node(dict):
    pass


class BankedResourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix="grade-banked-resources-")
        root = Path(cls.directory.name)
        package = root / "grade_banked_resources_test"
        package.mkdir()
        with zipfile.ZipFile(files("tests.perceptual_grade_blender") / "extension.zip") as archive:
            archive.extractall(package)
        sys.path.insert(0, str(root))
        cls.module = importlib.import_module(
            "grade_banked_resources_test.features.grade.resources"
        )
        cls.grade = importlib.import_module(
            "grade_banked_resources_test.kernel.grade_bindings"
        )
        cls.templates = importlib.import_module(
            "grade_banked_resources_test.kernel.node_templates"
        )
        cls.schema = importlib.import_module(
            "grade_banked_resources_test.kernel.grade_parameters"
        )
        cls.parameter_roles = cls.schema.PARAMETER_ROLES
        cls.role_shapes = cls.schema.PARAMETER_ROLE_SHAPES
        grade_parameters = importlib.import_module(
            "grade_banked_resources_test.kernel.grade_parameters"
        )
        cls.content_key = grade_parameters.PARAMETER_CONTENT_SIGNATURE
        cls.content_signature = staticmethod(grade_parameters.parameter_content_signature)
        cls.bind_parameter_bank = staticmethod(grade_parameters.bind_parameter_bank)

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(cls.directory.name)
        for name in tuple(sys.modules):
            if name == "grade_banked_resources_test" or name.startswith(
                    "grade_banked_resources_test."):
                del sys.modules[name]
        cls.directory.cleanup()

    def setUp(self):
        self.owner = SimpleNamespace(as_pointer=lambda: 31)
        self.node = SimpleNamespace(pg_grade=self.owner)
        self.first, self.first_images = self._make_bank(11, 0.)
        self.second, self.second_images = self._make_bank(21, 1.)
        self.banks = (self.first, self.second)
        self.bank_images = (self.first_images, self.second_images)
        self.alternate, self.alternate_images = self._make_bank(31, 2.)
        self.shader = Tree(self.templates, "ShaderNodeTree", self.owner, self.banks,
                           roles=self.parameter_roles,
                           bank_images=self.bank_images)
        self.compositor = Tree(self.templates, "CompositorNodeTree", self.owner, self.banks,
                               roles=self.parameter_roles,
                               bank_images=self.bank_images)

        class Data:
            node_groups = [self.shader, self.compositor]

        self.cache = self.module.GradeResources(SimpleNamespace(data=Data()))
        validator = patch.object(self.module, "validate_grade_template", return_value=True)
        validator.start()
        self.addCleanup(validator.stop)
        self.quiescent = False
        self.cache.gate = SimpleNamespace(
            quiescent=lambda: self.quiescent,
            retirement_allowed=lambda: self.quiescent,
        )

    def _make_bank(self, pointer, fill):
        images = {
            role: Image(
                pointer + index, schema=self.schema.PARAMETER_SCHEMA,
                content_key=self.content_key, content_signature=self.content_signature,
                role_key=self.grade.PARAMETER_ROLE, role=role,
                shape=self.role_shapes[role], fill=fill,
            )
            for index, role in enumerate(self.parameter_roles)
        }
        primary = self.bind_parameter_bank(images, {
            role: image[self.content_key] for role, image in images.items()
        })
        return primary, images

    def test_adoption_and_publication_agree_on_native_bank_slots(self):
        adoption = self.module.resource_policy
        for policy in (adoption, self.module):
            self.assertEqual((policy.BANK_A, policy.BANK_B), (0, 1))
            self.assertIs(self.shader[self.grade.PARAMETER_BANK_BINDINGS[policy.BANK_A]], self.first)
            self.assertIs(self.shader[self.grade.PARAMETER_BANK_BINDINGS[policy.BANK_B]], self.second)

    def test_load_adopts_same_banks_selector_and_generation_for_both_tree_types(self):
        resource = self.cache.resource(self.node, SPACE)
        self.assertEqual(resource.banks, self.banks)
        self.assertEqual(resource.images, tuple(
            image for bank in self.bank_images for image in bank.values()))
        self.assertIs(resource.image, self.first)
        self.assertEqual(resource.candidate_bank, 1)
        self.assertEqual(resource.generation, 1)
        self.assertEqual(set(resource.trees), {"ShaderNodeTree", "CompositorNodeTree"})

    def test_local_owner_identity_survives_rename_and_is_regenerated_on_copy(self):
        class LocalNode(dict):
            def __init__(self, name, owner_tree, values=None):
                super().__init__(values or {})
                self.name = name
                self.pg_grade = None
                self.id_data = owner_tree

        owner_tree = SimpleNamespace(is_embedded_data=False, as_pointer=lambda: 81)
        first = LocalNode("Original", owner_tree)
        first_owner = self.cache.owner(first)
        first.name = "Renamed"
        self.assertEqual(self.cache.owner(first), first_owner)

        previous_kernel = {
            self.module.OWNER: owner_tree,
            self.module.OWNER_NODE: first_owner[1],
        }
        duplicate = LocalNode("Original", owner_tree, first)
        self.module.ensure_node_uuid(duplicate, fresh=True)
        self.assertNotEqual(self.cache.owner(duplicate)[1], first_owner[1])
        self.assertFalse(self.cache.belongs_to(duplicate, previous_kernel))
        self.assertTrue(self.cache.belongs_to(first, previous_kernel))

    def test_cold_adoption_validates_only_matching_owner_graphs_once(self):
        foreign, _foreign_images = self._make_bank(101, 3.)
        foreign_tree = Tree(self.templates, "ShaderNodeTree", SimpleNamespace(as_pointer=lambda: 90),
                            (foreign, self.second), roles=self.parameter_roles,
                            bank_images=(self._make_bank(111, 3.)[1], self.second_images))
        self.cache.bpy.data.node_groups.append(foreign_tree)
        with patch.object(self.module, "parameter_bank_pair_images",
                          wraps=self.schema.parameter_bank_pair_images) as validate:
            resource = self.cache.resource(self.node, SPACE)
        self.assertEqual(resource.banks, self.banks)
        self.assertEqual(validate.call_count, 2)

    def test_load_adopts_metadata_valid_banks_for_later_repair(self):
        role = self.parameter_roles[-1]
        self.first_images[role].is_dirty = True
        self.second_images[role].packed_file = None
        resource = self.cache.resource(self.node, SPACE)
        self.assertEqual(resource.banks, self.banks)
        self.assertEqual(set(resource.trees), {"ShaderNodeTree", "CompositorNodeTree"})

    def test_mismatched_kernel_selector_or_bank_pair_is_not_adopted(self):
        other = self.alternate
        self.compositor[self.grade.PARAMETER_BANK_BINDINGS[1]] = other
        for reader in self.compositor.nodes:
            if (reader.get(self.grade.PARAMETER_READER_BANK) == 1):
                role = reader.get(self.grade.PARAMETER_READER_ROLE)
                reader.image = self.alternate_images[role]
        with self.assertRaisesRegex(RuntimeError, "disagree"):
            self.cache.resource(self.node, SPACE)

    def test_cold_adoption_requires_equal_generations(self):
        self.compositor[self.grade.PARAMETER_GENERATION] += 1
        with self.assertRaisesRegex(RuntimeError, "disagree"):
            self.cache.resource(self.node, SPACE)
        self.assertFalse(self.cache._resources)

    def test_cold_adoption_requires_equal_native_selectors(self):
        self.cache.bpy.data.node_groups[1] = Tree(
            self.templates, "CompositorNodeTree", self.owner, self.banks, active=1,
            roles=self.parameter_roles, bank_images=self.bank_images,
        )
        with self.assertRaisesRegex(RuntimeError, "disagree"):
            self.cache.resource(self.node, SPACE)

    def test_warm_adoption_rechecks_selection_and_ownership_without_graph_scan(self):
        self.cache.resource(self.node, SPACE)
        with patch.object(self.module, "parameter_bank_pair_images",
                          side_effect=AssertionError("unexpected graph scan")):
            self.assertTrue(self.cache.accepts_kernel(self.node, self.shader, SPACE))
            for key, value in (
                (self.grade.PARAMETER_GENERATION, 5),
                (self.grade.PARAMETER_ACTIVE_BANK, 1),
                (self.grade.PARAMETER_BANK_BINDINGS[1], self.alternate),
                (self.module.OWNER, None),
                (self.module.OWNER_NODE, "foreign"),
                ("_perceptual_grade_working_space", "other"),
                ("_perceptual_grade_complete", False),
            ):
                with self.subTest(key=key), patch.dict(self.shader, {key: value}):
                    self.assertFalse(self.cache.accepts_kernel(self.node, self.shader, SPACE))

    def test_coordinated_generation_drift_cannot_replace_cached_receipt(self):
        resource = self.cache.resource(self.node, SPACE)
        for tree in (self.shader, self.compositor):
            tree[self.grade.PARAMETER_GENERATION] = 2
        with self.assertRaisesRegex(RuntimeError, "disagree"):
            self.cache.resource(self.node, SPACE)
        self.assertEqual(resource.generation, 1)

    def test_fixed_bank_identity_and_generation_advance_only_after_selector_receipt(self):
        resource = self.cache.resource(self.node, SPACE)
        next_generation = self.cache.next_generation(resource)
        self.assertEqual(next_generation, 2)
        self.cache.publish(resource, 1, next_generation)
        self.assertIs(resource.image, self.second)
        self.assertEqual(resource.candidate_bank, 0)
        self.assertEqual(resource.generation, 2)
        with self.assertRaisesRegex(RuntimeError, "fixed"):
            self.cache.set_banks(
                resource, (self.first, self.alternate), 0, 2
            )

    def test_restore_reverts_selector_receipt_without_replacing_images(self):
        resource = self.cache.resource(self.node, SPACE)
        self.cache.publish(resource, 1, self.cache.next_generation(resource))
        self.cache.restore(resource, 0, 1)
        self.assertEqual(resource.banks, self.banks)
        self.assertIs(resource.image, self.first)
        self.assertEqual(resource.generation, 1)

    def test_capacity_from_another_space_blocks_adoption_of_that_kernel(self):
        self.shader.capacity[self.templates.CAPACITY_SPACE] = "ACEScg"
        resource = self.cache.resource(self.node, SPACE)
        self.assertEqual(resource.trees, {"CompositorNodeTree": self.compositor})
        self.assertEqual(resource.banks, self.banks)
        self.assertFalse(self.cache.accepts_kernel(self.node, self.shader, SPACE))

    def test_missing_bank_image_is_not_adopted(self):
        for tree in (self.shader, self.compositor):
            del tree[self.grade.PARAMETER_BANK_BINDINGS[0]]
        self.assertIsNone(self.cache.resource(self.node, SPACE).banks)

    def test_reader_pointing_to_the_wrong_bank_is_not_adopted(self):
        for tree in (self.shader, self.compositor):
            reader = next(item for item in tree.nodes
                          if item.get(self.grade.PARAMETER_READER_BANK) == 0)
            reader.image = self.second
        self.assertIsNone(self.cache.resource(self.node, SPACE).banks)

    def test_mixed_generation_bundle_receipt_is_not_adopted(self):
        role_image = self.first_images[self.parameter_roles[-1]]
        role_image[self.schema.PARAMETER_BUNDLE_SIGNATURE] = "0" * 64
        self.assertFalse(self.schema.parameter_bundle_receipt_matches(self.first))
        self.assertIsNone(self.cache.resource(self.node, SPACE).banks)

    def test_bank_pair_rejects_the_same_parameter_image(self):
        banks = (self.first, self.first)
        self.assertTrue(self.schema.parameter_bundle_receipt_matches(self.first))
        with self.assertRaisesRegex(ValueError, "two valid banks"):
            self.cache.set_banks(self.module.GradeResource(), banks, 0, 0)

        for tree in (self.shader, self.compositor):
            tree[self.grade.PARAMETER_BANK_BINDINGS[1]] = self.first
            for reader in tree.nodes:
                if reader.get(self.grade.PARAMETER_READER_BANK) == 1:
                    reader.image = self.first
        self.assertIsNone(self.cache.resource(self.node, SPACE).banks)

    def test_retirement_retries_preserve_role_identities_after_primary_removal(self):
        resource = self.cache.resource(self.node, SPACE)
        resource.trees.clear()
        self.quiescent = True
        delayed = self.first_images[self.parameter_roles[-1]]
        delayed.users = 1

        def remove(image):
            image.live = False
            image.raise_when_removed = True

        self.assertEqual(self.cache.reclaim(resource, remove), ())
        self.assertTrue(delayed.live)
        self.assertIsNotNone(resource.banks)
        delayed.users = 0
        self.assertEqual(self.cache.reclaim(resource, remove), ())
        self.assertFalse(delayed.live)
        self.assertIsNone(resource.banks)

    def test_banks_stay_protected_while_any_tracked_kernel_exists(self):
        resource = self.cache.resource(self.node, SPACE)
        self.assertTrue(all(self.cache.protected(image)
                            for bank in self.bank_images for image in bank.values()))
        self.quiescent = True
        removed = []
        self.assertEqual(self.cache.reclaim(resource, removed.append), ())
        self.assertEqual(removed, [])

    def test_orphan_banks_retire_only_when_quiescent_and_without_users(self):
        resource = self.cache.resource(self.node, SPACE)
        resource.trees.clear()
        for image in resource.images:
            image.users = 1
        self.second.use_fake_user = True
        self.quiescent = True
        removed = []
        self.assertEqual(self.cache.reclaim(resource, removed.append), ())
        self.assertEqual(removed, [])

        for image in resource.images:
            image.users = 0
        self.second.use_fake_user = False

        def remove(image):
            removed.append(image)
            image.live = False

        self.assertEqual(self.cache.reclaim(resource, remove), ())
        self.assertEqual(set(removed), {
            image for bank in self.bank_images for image in bank.values()
        })
        self.assertIsNone(resource.banks)
        self.assertFalse(any(self.cache.protected(image)
                             for bank in self.bank_images for image in bank.values()))

    def test_reclaim_accepts_removed_native_wrappers(self):
        resource = self.cache.resource(self.node, SPACE)
        resource.trees.clear()
        self.quiescent = True
        for image in resource.images:
            image.raise_when_removed = True

        def remove(image):
            image.live = False

        self.assertEqual(self.cache.reclaim(resource, remove), ())
        self.assertIsNone(resource.banks)

    def test_external_primary_removal_does_not_poison_other_image_retirement(self):
        resource = self.cache.resource(self.node, SPACE)
        self.first.live = False
        self.first.raise_when_removed = True
        self.assertEqual(resource.images, (self.first, *self.second_images.values()))
        self.assertTrue(self.cache.protected(self.second))
        self.assertFalse(self.cache.protected(self.alternate))
        self.assertIsNone(self.cache.resource(self.node, SPACE).banks)

    def test_clear_requires_quiescence_and_generation_serial_survives_reset(self):
        resource = self.cache.resource(self.node, SPACE)
        self.assertEqual(self.cache.next_generation(resource), 2)
        with self.assertRaises(self.module.PublicationDeferred):
            self.cache.clear()
        self.quiescent = True
        self.cache.clear()
        replacement = self.module.GradeResource()
        self.assertEqual(self.cache.next_generation(replacement), 3)

    def test_load_fences_resources_and_pins_all_roles_across_repeated_restores(self):
        original = self.cache.resource(self.node, SPACE)
        self.cache.pending[object()] = object()
        self.cache.invalidate()
        self.assertFalse(self.cache.pending)
        self.assertTrue(all(self.cache.protected(image) for image in original.images))
        restored = self.cache.resource(self.node, SPACE)
        self.assertIsNot(original, restored)
        self.assertEqual(original.images, restored.images)
        self.cache.invalidate()

        # An exclusive preflight may retire ordinary banks, but shared image
        # identities from the old lifecycle stay pinned until actual quiescence.
        self.cache.gate.retirement_allowed = lambda: True
        current = self.cache.resource(self.node, SPACE)
        current.trees.clear()
        removed = []
        self.assertEqual(self.cache.reclaim(current, removed.append), ())
        self.assertFalse(removed)
        with self.assertRaises(self.module.PublicationDeferred):
            self.cache.release_lifecycle_images()
        self.quiescent = True
        self.cache.release_lifecycle_images()
        self.assertIs(current, self.cache.resource(self.node, SPACE))
        self.assertTrue(all(self.cache.protected(image) for image in current.images))


if __name__ == "__main__":
    unittest.main()
