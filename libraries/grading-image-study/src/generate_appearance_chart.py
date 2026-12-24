"""Generate a reproducible XYZ chart covering a broad appearance volume."""

import argparse
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__" and "validation-regions" in sys.argv:
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np
import scipy
from scipy.stats import qmc

from color_tools.color_core import aces2, linear, modcam16
from color_tools.grading_image_study.chart_io import fingerprint, write_xyz


DEFAULT_SIZE = 4096
SOBOL_SEED = 20261212
SHUFFLE_SEED = 20261213
AP1_SAMPLES_PER_GROUP = 3
FULL_VOLUME_SAMPLES_PER_GROUP = 1
GROUP_SIZE = AP1_SAMPLES_PER_GROUP + FULL_VOLUME_SAMPLES_PER_GROUP
VIEWING_REFERENCE_NITS = 203.0
AP1_RGB_MAXIMUM = 1024.0
RESPONSE_ENDPOINT_MARGIN = 2.0 ** -24
CHUNK_SIZE = 1 << 18
SAMPLING_PROFILES = ("appearance-volume", "cube-regions", "shadow-regions", "validation-regions")
SHADOW_COUNTS = (16384, 13108, 3276, 24576, 7680, 512)
VALIDATION_COUNTS = (65536, 65536, 32768, 32768, 32768, 2048, 12288, 9216, 9216)
VALIDATION_SOBOL_SEED = 20261222
VALIDATION_SHUFFLE_SEED = 20261231
REGION_WEIGHTS = (5, 4, 1)
AP0_RGB_MAXIMUM = 1024.0


def _region_counts(sample_count):
    """Allocate whole pixels by largest remainder, resolving ties by region order."""
    total_weight = sum(REGION_WEIGHTS)
    counts = [sample_count * weight // total_weight for weight in REGION_WEIGHTS]
    remainders = [sample_count * weight % total_weight for weight in REGION_WEIGHTS]
    order = sorted(range(len(counts)), key=lambda index: (-remainders[index], index))
    for index in order[:sample_count - sum(counts)]:
        counts[index] += 1
    return counts


def _xyz_d65_to_ap1(xyz):
    adaptation = np.asarray(
        linear.bradford(linear.D65, linear.SPACES["ACEScg"][1]),
        dtype=np.float64,
    )
    xyz_to_rgb = np.asarray(linear.xyz_to_rgb("ACEScg"), dtype=np.float64)
    return (xyz @ adaptation.T) @ xyz_to_rgb.T


def _inside_cube(rgb, maximum):
    return np.all((rgb >= 0.0) & (rgb <= maximum), axis=1)


def _cube_region_samples(region_index, count, *, seed=None):
    """Draw one region, retaining its membership after XYZ float32 quantization."""
    dimensions = 4 if region_index == 2 else 3
    sequence = qmc.Sobol(d=dimensions, scramble=True, seed=SOBOL_SEED + region_index if seed is None else seed)
    samples = np.empty((count, 3), dtype=np.float32)
    accepted_count = 0
    attempted_count = 0
    eligible_candidate_count = 0
    ap0_to_ap1 = np.asarray(aces2.AP0_TO_ACESCG, dtype=np.float64)
    ap1_to_ap0 = np.linalg.inv(ap0_to_ap1)

    while accepted_count < count:
        uniforms = sequence.random(CHUNK_SIZE)
        attempted_count += uniforms.shape[0]
        if region_index == 2:
            faces = np.floor(uniforms[:, 0] * 3.0).astype(np.int8)
            radius = np.expm1(uniforms[:, 3] * np.log1p(AP0_RGB_MAXIMUM))
            ap0_rgb = np.empty((uniforms.shape[0], 3), dtype=np.float64)
            indices = np.arange(uniforms.shape[0])
            ap0_rgb[indices, faces] = radius
            ap0_rgb[indices, (faces + 1) % 3] = uniforms[:, 1] * radius
            ap0_rgb[indices, (faces + 2) % 3] = uniforms[:, 2] * radius
            ap1_rgb = ap0_rgb @ ap0_to_ap1.T
            selected = ~_inside_cube(ap1_rgb, 10.0)
        else:
            maximum = 1.0 if region_index == 0 else 10.0
            ap1_rgb = uniforms * maximum
            selected = np.ones(uniforms.shape[0], dtype=bool)
            if region_index == 1:
                selected &= ~_inside_cube(ap1_rgb, 1.0)

        xyz = _ap1_to_xyz_d65(ap1_rgb[selected]).astype(np.float32)
        decoded_ap1 = _xyz_d65_to_ap1(xyz.astype(np.float64))
        if region_index == 0:
            valid = _inside_cube(decoded_ap1, 1.0)
        elif region_index == 1:
            valid = _inside_cube(decoded_ap1, 10.0) & ~_inside_cube(decoded_ap1, 1.0)
        else:
            decoded_ap0 = decoded_ap1 @ ap1_to_ap0.T
            valid = _inside_cube(decoded_ap0, AP0_RGB_MAXIMUM)
            valid &= ~_inside_cube(decoded_ap1, 10.0)
        xyz = xyz[valid]
        eligible_candidate_count += xyz.shape[0]
        take = min(count - accepted_count, xyz.shape[0])
        samples[accepted_count:accepted_count + take] = xyz[:take]
        accepted_count += take

    return samples, {
        "count": count,
        "sobol_dimensions": dimensions,
        "sobol_batch_size": CHUNK_SIZE,
        "sobol_candidates_drawn": attempted_count,
        "eligible_candidates": eligible_candidate_count,
    }


def _ap1_to_xyz_d65(rgb):
    rgb_to_xyz = np.asarray(linear.rgb_to_xyz("ACEScg"), dtype=np.float64)
    adaptation = np.asarray(
        linear.bradford(linear.SPACES["ACEScg"][1], linear.D65),
        dtype=np.float64,
    )
    xyz_d60 = rgb @ rgb_to_xyz.T
    return xyz_d60 @ adaptation.T


def _shadow_samples(index, count, *, seed=None):
    """Cover sixteen stops independently of the direction sampled in AP1."""
    if index == 5:
        # Interleave the ramp across the two halves. Reserve black for holdout.
        levels = np.geomspace(2. ** -16, 1., count - 1)
        y = np.r_[levels[::2], 0., levels[1::2]]
        return y[:, None] * linear.xyz(linear.D65), {
            "name": "neutral_ramp", "count": count,
            "distribution": "D65 log ramp from 2^-16 to 1 plus exact black",
        }
    seed = SOBOL_SEED + index if seed is None else seed
    sequence = qmc.Sobol(d=4, scramble=True, seed=seed)
    samples = sequence.random_base2((count - 1).bit_length())[:count]
    rgb = samples[:, :3]
    if index == 4:
        rgb = .92 + .16 * rgb
    xyz = _ap1_to_xyz_d65(rgb)
    y = np.exp2(16. * (samples[:, 3] - 1.))
    return xyz * (y / xyz[:, 1])[:, None], {
        "name": "log_ap1" if index == 3 else "near_neutral",
        "count": count, "sobol_seed": seed, "sobol_dimensions": 4,
        "distribution": "Scale AP1 directions to log-uniform D65 Y between 2^-16 and 1",
        "ap1_range_before_scaling": [0., 1.] if index == 3 else [.92, 1.08],
    }


def _response_to_xyz_d65(response, inverse_cone_matrix, fl):
    magnitude = np.abs(response)
    cone_magnitude = (
        27.13 * magnitude / (400.0 - magnitude)
    ) ** (1.0 / 0.42) / fl
    cones = np.copysign(cone_magnitude, response)
    return cones @ inverse_cone_matrix.T


def _validation_samples(index, count, normalized_cat16):
    """Use independent scrambles for each random region and each set of edge directions."""
    seed = VALIDATION_SOBOL_SEED + index
    if index == 0:
        xyz, detail = _cube_region_samples(0, count, seed=seed)
        return xyz, dict(detail, name="ap1_reference_cube", sobol_seed=seed,
                         distribution="Uniform AP1 unit cube, checked after float32 XYZ conversion")
    if index in (1, 2):
        return _shadow_samples(index + 2, count, seed=seed)

    if index in (3, 4):
        signed = index == 4
        dimensions = 5 if signed else 4
        u = qmc.Sobol(d=dimensions, scramble=True, seed=seed).random_base2(count.bit_length() - 1)
        rgb = u[:, :3] / u[:, :3].max(axis=1, keepdims=True)
        low, high = (-12., 4.) if signed else (0., 6.)
        if signed:
            # One of the six sign patterns containing both signs. The fifth
            # dimension is independent of the three magnitudes and exposure.
            mask = 1 + (6. * u[:, 4]).astype(int)
            rgb *= np.where(mask[:, None] & [1, 2, 4], -1., 1.)
        rgb *= np.exp2(low + (high - low) * u[:, 3:4])
        return _ap1_to_xyz_d65(rgb), {
            "name": "signed_ap1" if signed else "hdr_ap1", "count": count,
            "sobol_seed": seed, "sobol_dimensions": dimensions, "log2_max_abs_rgb": [low, high],
            "distribution": ("Scale uniform AP1 cube directions to a log-uniform maximum magnitude. "
                             + ("Choose uniformly among all six mixed-sign patterns." if signed
                                else "All three channels are positive.")),
        }

    if index == 5:
        # Offset the log grid by a third of a step to avoid reproducing the
        # previous ramp. Only the two canonical probes are shared.
        ev = -18. + 24. * (np.arange(count - 2) + 1. / 3.) / (count - 2)
        y = np.sort(np.r_[0., 1., np.exp2(ev)])
        pixels = y[:, None] * linear.xyz(linear.D65)
        details = {
            "name": "neutral_ramp", "samples_per_ramp": count, "fit_parity": 1,
            "distribution": ("Ascending D65 Y with exact black and white plus "
                             "2^(-18 + 24(i + 1/3)/2046) for i = 0 through 2045"),
        }
    elif index == 6:
        centers = np.arange(30., 361., 30.)
        levels = [10., 40., 80., 140.]
        saturation = [.18, .75]
        center, ja, ratio, offset = np.meshgrid(
            centers, levels, saturation, np.linspace(-4., 4., 128), indexing="ij")
        angle = np.deg2rad(center + offset)
        fl, aw = modcam16.viewing(VIEWING_REFERENCE_NITS)
        radius = ja * ratio * aw / (1204. * modcam16.eccentricity(angle))
        achromatic = aw * (ja / 100.)**(1. / modcam16.GAMMA)
        axes = np.stack((achromatic, radius * np.cos(angle), radius * np.sin(angle)), axis=-1)
        response = axes.reshape(-1, 3) @ modcam16.INVERSE.T
        pixels = _response_to_xyz_d65(response, np.linalg.inv(normalized_cat16), fl)
        details = {
            "name": "hue_transition_ramps", "samples_per_ramp": 128, "fit_parity": 0,
            "distribution": "Linear modCAM16 hue sweeps across all six primaries and their midpoints",
            "ramp_order": ["center_degrees", "j_a", "chroma_over_j_a"],
            "center_degrees": centers.tolist(), "j_a": levels, "chroma_over_j_a": saturation,
            "offset_degrees": [-4., 4.],
        }
    else:
        # Keep both unswept channels inside the cube. Use distinct off-axis
        # values for each face so two ramps never intersect at a sampled pixel.
        u = qmc.Sobol(d=2, scramble=True, seed=seed).random_base2(7)
        fixed = (.06 + .88 * u[:72]).reshape(6, 12, 2)
        rgb = np.empty((6, 12, 128, 3))
        for face in range(6):
            axis, boundary = divmod(face, 2)
            rgb[face, :, :, axis] = boundary + np.linspace(-.08, .08, 128)
            rgb[face, :, :, (axis + 1) % 3] = fixed[face, :, 0, None]
            rgb[face, :, :, (axis + 2) % 3] = fixed[face, :, 1, None]
        rgb = rgb.reshape(-1, 3)
        if index == 7:
            pixels = rgb @ np.asarray(linear.rgb_to_xyz("Linear Rec.709")).T
        else:
            pixels = _ap1_to_xyz_d65(rgb)
        details = {
            "name": "rec709_edge_ramps" if index == 7 else "ap1_edge_ramps",
            "samples_per_ramp": 128, "fit_parity": 0, "sobol_seed": seed, "sobol_dimensions": 2,
            "distribution": ("Sweep one linear RGB channel through its unit cube face. "
                             "The other two channels in cyclic order use .06 + .88 times a Sobol pair."),
            "ramp_order": ["face", "direction"], "face": ["R0", "R1", "G0", "G1", "B0", "B1"],
            "directions_per_face": 12, "offset_rgb": [-.08, .08],
        }
    parity = details["fit_parity"]
    length = details["samples_per_ramp"]
    details.update(count=count, ramp_count=count // length)
    return np.vstack((pixels[parity::2], pixels[1 - parity::2])), details


def _metadata(size, sample_count, sobol_power):
    return {
        "schema_version": 1,
        "dataset_name": "Appearance-space volume chart",
        "image_file": "appearance-space-volume.exr",
        "width": size,
        "height": size,
        "channel_encoding": {
            "R": "X",
            "G": "Y",
            "B": "Z",
            "color_space": "Linear CIE XYZ D65",
            "scale": "Relative XYZ with D65 white Y = 1",
            "channel_type": "float32",
        },
        "compression": "ZIP",
        "viewing_reference_nits": VIEWING_REFERENCE_NITS,
        "library_versions": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "appearance_coordinates": {
            "lightness": "signed modCAM16 J_A",
            "chroma": "C = hypot(a, b)",
            "saturation": (
                "C / abs(J_A), with neutral samples assigned zero; chromatic "
                "samples at J_A = 0 are undefined"
            ),
            "hue": "atan2(b, a), wrapped to [0, 360) degrees",
            "white_point": "D65",
            "per_pixel_values": "Recomputed from the XYZ channels at 203 nits.",
        },
        "sampling": {
            "sequence": "scipy.stats.qmc.Sobol",
            "dimensions": 3,
            "point_count": sample_count,
            "sobol_power": sobol_power,
            "scrambled": True,
            "sobol_seed": SOBOL_SEED,
            "source_assignment": (
                "The first Sobol dimension is divided into four equal intervals. "
                "The first three intervals map to AP1 RGB and the fourth maps "
                "to the full response volume. That dimension is remapped within "
                "its selected interval before forming the sample triple."
            ),
            "ap1_share": AP1_SAMPLES_PER_GROUP / GROUP_SIZE,
            "ap1_rgb_space": "ACEScg (AP1), D60",
            "ap1_rgb_range": [0.0, AP1_RGB_MAXIMUM],
            "ap1_xyz_adaptation": "Bradford from D60 to D65",
            "full_response_share": FULL_VOLUME_SAMPLES_PER_GROUP / GROUP_SIZE,
            "full_response_coordinates": "Normalized CAT16 cone responses",
            "full_response_range": [
                -400.0 + 800.0 * RESPONSE_ENDPOINT_MARGIN,
                400.0 - 800.0 * RESPONSE_ENDPOINT_MARGIN,
            ],
            "response_viewing_reference_nits": VIEWING_REFERENCE_NITS,
            "pixel_shuffle": {
                "algorithm": "numpy.random.Generator(PCG64).permutation",
                "seed": SHUFFLE_SEED,
            },
            "pixel_mapping": (
                "Sobol point i maps to flat row-major pixel permutation[i]. "
                "The permutation is generated by the recorded PCG64 seed."
            ),
        },
    }


def _cube_sampling_metadata(sample_count, counts, region_details):
    return {
        "profile": "cube-regions",
        "sequence": "scipy.stats.qmc.Sobol",
        "scrambled": True,
        "point_count": sample_count,
        "region_shares_target": [0.5, 0.4, 0.1],
        "region_counts": counts,
        "count_rounding": (
            "Largest remainder allocation, with ties resolved in region order"
        ),
        "regions": [
            {
                "name": "ap1_reference_cube",
                "rgb_space": "ACEScg (AP1), D60",
                "rgb_range": [0.0, 1.0],
                "distribution": "Uniform by volume in the cube",
                "sobol_seed": SOBOL_SEED,
                **region_details[0],
            },
            {
                "name": "ap1_extended_shell",
                "rgb_space": "ACEScg (AP1), D60",
                "rgb_outer_range": [0.0, 10.0],
                "excluded_rgb_cube": [0.0, 1.0],
                "distribution": (
                    "Uniform by volume in [0,10]^3 excluding [0,1]^3, "
                    "using rejection from the outer cube"
                ),
                "sobol_seed": SOBOL_SEED + 1,
                **region_details[1],
            },
            {
                "name": "ap0_extended_shell",
                "rgb_space": "ACES2065-1 (AP0), D60",
                "rgb_outer_range": [0.0, AP0_RGB_MAXIMUM],
                "excluded_ap1_rgb_cube": [0.0, 10.0],
                "ap0_to_ap1_matrix": np.asarray(
                    aces2.AP0_TO_ACESCG, dtype=np.float64
                ).tolist(),
                "distribution": (
                    "Uniform log(1+r) maximum-channel radius r = expm1(u*log1p(1024)); "
                    "choose the maximum channel uniformly and sample the other "
                    "two channel ratios uniformly in [0,1]"
                ),
                "rejection_condition": (
                    "Reject AP0 samples whose transformed AP1 coordinates are "
                    "inside [0,10]^3"
                ),
                "sobol_seed": SOBOL_SEED + 2,
                **region_details[2],
            },
        ],
        "ap1_to_xyz_d65": "ACEScg RGB to XYZ D60, then Bradford adaptation D60 to D65",
        "viewing_reference_nits": VIEWING_REFERENCE_NITS,
        "float32_membership_check": (
            "Every sample is converted to Linear CIE XYZ D65 float32, converted "
            "back to AP1 for region membership checks, and retained only if it "
            "still belongs to its assigned region"
        ),
        "pixel_shuffle": {
            "algorithm": "numpy.random.Generator(PCG64).permutation",
            "seed": SHUFFLE_SEED,
        },
        "pixel_mapping": (
            "Samples are concatenated in the listed region order, then mapped "
            "to flat row-major pixels using the recorded PCG64 permutation."
        ),
    }


def _validation_sampling_metadata(counts, regions):
    return {
        "profile": "validation-regions",
        "sequence": "scipy.stats.qmc.Sobol for random samples and edge directions, ordered ramps otherwise",
        "scrambled": True,
        "point_count": sum(counts),
        "region_counts": counts,
        "region_shares_target": [count / sum(counts) for count in counts],
        "count_rounding": "Fixed even counts for 512×512",
        "regions": regions,
        "ap1_to_xyz_d65": "ACEScg RGB to XYZ D60, then Bradford adaptation D60 to D65",
        "viewing_reference_nits": VIEWING_REFERENCE_NITS,
        "pixel_shuffle": {
            "algorithm": "numpy.random.Generator(PCG64).permutation",
            "seed": VALIDATION_SHUFFLE_SEED,
        },
        "pixel_mapping": (
            "Index the flat row-major XYZ image by permutation to recover regions in listed order. "
            "Each region contains its fit block followed by its holdout block."
        ),
        "ramp_mapping": (
            "In each ramp region, reshape each block to (ramp_count, samples_per_ramp / 2, 3). "
            "Interleave the two blocks along the sample axis, placing fit samples at zero-based "
            "positions of fit_parity. Ramps are in row-major ramp_order, with the last index varying "
            "fastest. Linear sweeps include both endpoints."
        ),
    }


def _appearance_summary(pixels, normalized_cat16, sample_count):
    ranges = {
        "j_a": [np.inf, -np.inf],
        "chroma": [np.inf, -np.inf],
        "saturation": [np.inf, -np.inf],
        "hue_degrees": [np.inf, -np.inf],
    }
    undefined_saturation_count = 0
    neutral_count = 0

    for start in range(0, sample_count, CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, sample_count)
        xyz = pixels[start:stop].astype(np.float64)
        cones = xyz @ normalized_cat16.T
        encoded = modcam16.encode_cones(
            cones,
            reference=VIEWING_REFERENCE_NITS,
        )
        lightness = np.asarray(encoded.ja, dtype=np.float64)
        opponent = np.asarray(encoded.q[:, 1:], dtype=np.float64)
        chroma = np.hypot(opponent[:, 0], opponent[:, 1])
        hue = np.degrees(np.arctan2(opponent[:, 1], opponent[:, 0])) % 360.0
        neutral = chroma == 0.0
        saturation = np.full(lightness.shape, np.nan, dtype=np.float64)
        saturation[neutral] = 0.0
        defined = (~neutral) & (lightness != 0.0)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            saturation[defined] = chroma[defined] / np.abs(lightness[defined])
        undefined_saturation_count += int(np.count_nonzero(np.isnan(saturation)))
        neutral_count += int(np.count_nonzero(neutral))

        for name, values in (
            ("j_a", lightness),
            ("chroma", chroma),
            ("saturation", saturation),
            ("hue_degrees", hue),
        ):
            finite = values[np.isfinite(values)]
            if finite.size:
                ranges[name][0] = min(ranges[name][0], float(np.min(finite)))
                ranges[name][1] = max(ranges[name][1], float(np.max(finite)))

    return {
        "ranges": {
            name: [minimum, maximum]
            for name, (minimum, maximum) in ranges.items()
        },
        "undefined_saturation_count": undefined_saturation_count,
        "neutral_count": neutral_count,
    }


def generate(output_dir, size, sampling_profile="appearance-volume", *, fit_split=False):
    if size <= 0 or size & (size - 1):
        raise ValueError("The chart size must be a positive power of two")
    if sampling_profile not in SAMPLING_PROFILES:
        raise ValueError(f"Unknown sampling profile {sampling_profile!r}")
    shadows = sampling_profile == "shadow-regions"
    validation = sampling_profile == "validation-regions"
    if shadows and size != 256:
        raise ValueError("The shadow-regions profile requires a 256×256 chart")
    if validation and size != 512:
        raise ValueError("The validation-regions profile requires a 512×512 chart")
    if fit_split and sampling_profile == "appearance-volume":
        raise ValueError("The fitting split requires a region profile")
    sample_count = size * size
    sobol_power = 2 * (size.bit_length() - 1)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_image = output_dir / "appearance-space-volume.exr"
    output_metadata = output_dir / "metadata.json"

    permutation = np.random.Generator(
        np.random.PCG64(VALIDATION_SHUFFLE_SEED if validation else SHUFFLE_SEED)
    ).permutation(sample_count)
    pixels = np.empty((sample_count, 3), dtype=np.float32)

    white_xyz = np.asarray(linear.xyz(linear.D65), dtype=np.float64)
    normalized_cat16 = (
        np.asarray(linear.CAT16, dtype=np.float64)
        / (np.asarray(linear.CAT16, dtype=np.float64) @ white_xyz)[:, None]
    )
    region_details = []
    if sampling_profile != "appearance-volume":
        if validation:
            counts = list(VALIDATION_COUNTS)
        else:
            counts = list(SHADOW_COUNTS) if shadows else _region_counts(sample_count)
        if fit_split:
            if any(count % 2 for count in counts):
                raise ValueError("Every region must split into equal halves")
            region = np.empty(sample_count, dtype=np.uint8)
            holdout = np.empty(sample_count, dtype=bool)
        start = 0
        for region_index, count in enumerate(counts):
            if validation:
                region_pixels, details = _validation_samples(region_index, count, normalized_cat16)
            else:
                sampler = _cube_region_samples if region_index < 3 else _shadow_samples
                region_pixels, details = sampler(region_index, count)
            stop = start + count
            pixels[permutation[start:stop]] = region_pixels
            if fit_split:
                # Split balanced blocks before the pixel shuffle.
                indices = permutation[start:stop]
                region[indices] = region_index
                holdout[indices] = np.arange(count) >= count // 2
            region_details.append(details)
            start = stop
    else:
        sequence = qmc.Sobol(d=3, scramble=True, seed=SOBOL_SEED)
        inverse_cone_matrix = np.linalg.inv(normalized_cat16)
        fl, _ = modcam16.viewing(VIEWING_REFERENCE_NITS)
        for start in range(0, sample_count, CHUNK_SIZE):
            stop = min(start + CHUNK_SIZE, sample_count)
            sample_uniforms = sequence.random(stop - start)
            source_interval = np.minimum(
                np.floor(sample_uniforms[:, 0] * GROUP_SIZE).astype(np.int8),
                GROUP_SIZE - 1,
            )
            sample_uniforms[:, 0] = (
                sample_uniforms[:, 0] * GROUP_SIZE - source_interval
            )
            ap1_mask = source_interval < AP1_SAMPLES_PER_GROUP
            response_mask = ~ap1_mask
            pixel_indices = permutation[start:stop]

            if np.any(ap1_mask):
                ap1_rgb = sample_uniforms[ap1_mask] * AP1_RGB_MAXIMUM
                ap1_xyz = _ap1_to_xyz_d65(ap1_rgb)
                pixels[pixel_indices[ap1_mask]] = ap1_xyz.astype(np.float32)

            if np.any(response_mask):
                response_uniforms = sample_uniforms[response_mask]
                open_uniforms = (
                    RESPONSE_ENDPOINT_MARGIN
                    + (1.0 - 2.0 * RESPONSE_ENDPOINT_MARGIN) * response_uniforms
                )
                response = 800.0 * open_uniforms - 400.0
                response_xyz = _response_to_xyz_d65(
                    response, inverse_cone_matrix, fl
                )
                pixels[pixel_indices[response_mask]] = response_xyz.astype(np.float32)

    del permutation
    pixels[pixels == 0.0] = 0.0
    if not np.isfinite(pixels).all():
        raise ValueError("Generated XYZ samples must be finite float32 values")
    if not np.any(pixels < 0.0) or not np.any(pixels > 1.0):
        raise ValueError("The chart must preserve negative and above-one XYZ values")
    pixel_dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
    packed_pixels = pixels.view(pixel_dtype)
    if np.unique(packed_pixels).size != sample_count:
        raise ValueError("Every chart pixel must contain a distinct XYZ sample")

    coordinate_summary = _appearance_summary(pixels, normalized_cat16, sample_count)
    write_xyz(output_image, pixels, size)
    metadata = _metadata(size, sample_count, sobol_power)
    if validation:
        metadata["dataset_name"] = "Independent Grade validation chart"
        metadata["sampling"] = _validation_sampling_metadata(counts, region_details)
    elif sampling_profile == "cube-regions" or shadows:
        sampling = _cube_sampling_metadata(sample_count, counts, region_details)
        if shadows:
            sampling.update(profile=sampling_profile,
                            region_shares_target=[n / sample_count for n in counts],
                            count_rounding="Fixed even counts for 256×256",
                            float32_membership_check="Applied to the three cube regions")
            sampling["regions"].extend(region_details[3:])
        metadata["sampling"] = sampling
    if fit_split:
        np.savez_compressed(output_dir / "split.npz", region=region, holdout=holdout)
        metadata["fit_split"] = {
            "file": "split.npz",
            "order": "Flat row-major pixels, zero-based region index, True for holdout",
            "assignment": ("First half of each region fits, second half tests. "
                           "Interleaved neutral ramp with exact black in holdout."
                           if shadows else "First half of each accepted Sobol region fits, second half tests"),
            "chart_sha256": fingerprint(pixels, region, holdout),
        }
        if validation:
            metadata["fit_split"]["assignment"] = (
                "Consecutive Sobol halves or alternating samples of each ordered ramp. "
                "The first block fits and the second tests. Exact black is held out."
            )
    metadata["coordinate_summary"] = coordinate_summary
    output_metadata.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    return output_image, output_metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--sampling-profile", choices=SAMPLING_PROFILES,
                        default="appearance-volume")
    parser.add_argument("--fit-split", action="store_true")
    args = parser.parse_args()
    generate(args.output_dir, args.size, sampling_profile=args.sampling_profile,
             fit_split=args.fit_split)


if __name__ == "__main__":
    main()
