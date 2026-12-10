"""Caller-owned six-stage Grade graphs with transactional parameter updates."""

from dataclasses import dataclass
import time

import numpy as np

from ..kernel.stage2_bindings import (
    PARAMETER_ACTIVE_BANK,
    PARAMETER_BANK_BINDINGS,
    PARAMETER_GENERATION,
    TEMPLATE_IMAGE_ROLE,
    TEMPLATE_IMAGE_ROLE_BOUNDARY,
)
from ..kernel.stage2_parameters import (
    PARAMETER_CONTENT_SIGNATURE,
    PARAMETER_IMAGE,
    PARAMETER_ROLE,
    PARAMETER_SCHEMA,
    bind_parameter_bank,
    parameter_bank_pair_images,
    parameter_content_signature,
    parameter_image_matches,
    prepare_parameters,
)
from .graph import BuiltGrade, TREE_TYPES


@dataclass(frozen=True)
class _ParameterBank:
    image: object
    pixels: np.ndarray


class PersistentGrade:
    """Fixed node topology whose two parameter images update as one revision."""

    def __init__(self, built):
        self.tree = built.tree
        self.images = built.images
        self.helper_groups = built.helper_groups
        self.prepared = built.prepared
        self.stats = built.stats
        self.revision = 0
        self.valid = True
        self._disposed = False
        self._applying = False
        self._node_ids = tuple(node.as_pointer() for node in self.tree.nodes)
        self._image_ids = tuple(image.as_pointer() for image in self.images)
        parameters = prepare_parameters(self.prepared)
        self._pixels = parameters.pixels.copy()
        self._banks = self._parameter_banks()

    def _parameter_banks(self):
        primaries = tuple(self.tree.get(key) for key in PARAMETER_BANK_BINDINGS)
        bundles = parameter_bank_pair_images(primaries)
        if bundles is None:
            raise ValueError("Persistent Grade parameter banks are invalid")
        mutable_images = tuple(image for image in self.images
                               if image.get(TEMPLATE_IMAGE_ROLE) != TEMPLATE_IMAGE_ROLE_BOUNDARY)
        if len(self.images) != len(primaries) + 1 or mutable_images != primaries:
            raise ValueError("Persistent Grade image inventory changed")
        return tuple(_ParameterBank(image, self._pixels) for image in primaries)

    @property
    def parameter_images(self):
        """The two live parameter images in bank order for host inspection."""
        return tuple(bank.image for bank in self._banks)

    @property
    def parameter_pixels(self):
        """A read-only snapshot of the authoritative packed parameter pixels."""
        result = self._pixels.copy()
        result.setflags(write=False)
        return result

    def inspect_parameters(self):
        """Return immutable receipt data for publication diagnostics."""
        return {
            "schema": PARAMETER_SCHEMA,
            "revision": self.revision,
            "active_bank": self.tree.get(PARAMETER_ACTIVE_BANK),
            "generation": self.tree.get(PARAMETER_GENERATION),
            "images": tuple(image.name for image in self.parameter_images),
            "content_signature": parameter_content_signature(self._pixels),
        }

    @staticmethod
    def _write_bank(image, pixels):
        image.pixels.foreach_set(pixels.ravel())
        image.update()
        image.pack()
        signature = parameter_content_signature(pixels)
        image[PARAMETER_IMAGE] = PARAMETER_SCHEMA
        image[PARAMETER_ROLE] = "parameter"
        image[PARAMETER_CONTENT_SIGNATURE] = signature
        bind_parameter_bank({"parameter": image}, {"parameter": signature})
        actual = np.empty(pixels.shape, dtype=np.float32)
        image.pixels.foreach_get(actual.ravel())
        if not np.array_equal(actual, pixels):
            raise RuntimeError("Persistent Grade parameter readback failed")
        if not parameter_image_matches(image, signature):
            raise RuntimeError("Persistent Grade parameter receipt failed")

    def _validate(self, prepared):
        if self._disposed or not self.valid:
            raise ValueError("Persistent Grade is disposed or requires recovery")
        if self._applying:
            raise ValueError("Persistent Grade update is already applying")
        if self.tree.get("_perceptual_grade_stage2_complete") is not True:
            raise ValueError("Persistent Grade topology is obsolete")
        if tuple(node.as_pointer() for node in self.tree.nodes) != self._node_ids:
            raise ValueError("Persistent Grade node inventory changed")
        if tuple(image.as_pointer() for image in self.images) != self._image_ids:
            raise ValueError("Persistent Grade image inventory changed")
        if (not isinstance(getattr(prepared, "space", None), str)
                or prepared.space != self.prepared.space
                or prepared.table is None):
            raise ValueError("Persistent Grade context or Tone preparation changed")
        if len(self._banks) != 2 or any(
                not parameter_image_matches(bank.image) for bank in self._banks):
            self.valid = False
            raise ValueError("Persistent Grade parameter image requires recovery")

    def apply(self, prepared, *, expected_revision):
        started = time.perf_counter()
        if expected_revision != self.revision:
            raise ValueError("Persistent Grade revision mismatch")
        self._validate(prepared)
        parameters = prepare_parameters(prepared)
        candidate = parameters.pixels.copy()
        previous = self._pixels.copy()
        if np.array_equal(candidate, previous):
            self.prepared = prepared
            self.revision += 1
            self.tree["perceptual_grade_nodes_revision"] = self.revision
            self.tree[PARAMETER_GENERATION] = self.revision
            return {
                "revision": self.revision,
                "changed_fields": (),
                "changed_bindings": 0,
                "phase_seconds": {"total": time.perf_counter() - started},
            }

        self._applying = True
        try:
            upload_started = time.perf_counter()
            for bank in self._banks:
                self._write_bank(bank.image, candidate)
            upload_seconds = time.perf_counter() - upload_started
            next_revision = self.revision + 1
            self.tree[PARAMETER_ACTIVE_BANK] = 0
            self.tree[PARAMETER_GENERATION] = next_revision
            self.tree["perceptual_grade_nodes_revision"] = next_revision
            if (self.tree.get(PARAMETER_GENERATION) != next_revision
                    or self.tree.get("perceptual_grade_nodes_revision") != next_revision):
                raise RuntimeError("Persistent Grade revision readback failed")
        except BaseException:
            try:
                for bank in self._banks:
                    self._write_bank(bank.image, previous)
                self.tree[PARAMETER_ACTIVE_BANK] = 0
                self.tree[PARAMETER_GENERATION] = self.revision
                self.tree["perceptual_grade_nodes_revision"] = self.revision
            except BaseException:
                self.valid = False
            raise
        finally:
            self._applying = False

        self._pixels = candidate
        self._banks = self._parameter_banks()
        self.prepared = prepared
        self.revision += 1
        return {
            "revision": self.revision,
            "changed_fields": ("parameter",),
            "changed_bindings": 0,
            "phase_seconds": {
                "parameter_images": upload_seconds,
                "total": time.perf_counter() - started,
            },
        }

    def dispose(self, *, unlink=False):
        BuiltGrade(self.tree, self.images, self.helper_groups, self.prepared,
                   self.stats).dispose(unlink=unlink)
        self._disposed = True


def build_persistent(prepared, tree_type="ShaderNodeTree", *,
                     name="Perceptual Grade Persistent", candidate_owner="",
                     candidate_revision=0, diagnostics=False):
    """Build the current fixed six-stage graph for caller-excluded updates."""
    if tree_type not in TREE_TYPES:
        raise ValueError("Expected a ShaderNodeTree or CompositorNodeTree")
    if prepared.table is None:
        raise ValueError("Persistent Grade requires complete Tone preparation")
    from .stage2_graph import build_stage2_group

    built = build_stage2_group(prepared, tree_type, name=name,
                               diagnostics=diagnostics)
    if candidate_owner:
        built.tree["perceptual_grade_next_candidate_owner"] = str(candidate_owner)
        built.tree["perceptual_grade_next_candidate_revision"] = int(candidate_revision)
    built.tree["perceptual_grade_nodes_persistent"] = True
    built.tree["perceptual_grade_nodes_revision"] = 0
    built.tree[PARAMETER_GENERATION] = 0
    return PersistentGrade(built)
