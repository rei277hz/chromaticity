"""Known scalar counts, named scopes and uniform dependencies for Grade estimates."""
import json
import unittest

import jax
import jax.numpy as jnp

from color_tools.perceptual_grade_lut_fit import warp_cost as cost


class WarpCostTest(unittest.TestCase):
    def setUp(self):
        self.theta = jnp.asarray([.8, .7, 1.2])
        self.scene = jnp.asarray([[.05, .19, .86]])

    def test_scalar_counts_and_sensitivity(self):
        def pixel(t, x):
            with jax.named_scope("pg_Linear"):
                scaled = x * jnp.exp(t)
            with jax.named_scope("pg_T"):
                return jnp.sqrt(scaled) / t

        result = cost.measure(pixel, self.theta, self.scene)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["counts"]["arithmetic"], 3)
        self.assertEqual(result["operations"], 9)
        self.assertEqual(result["setup"]["operations"], 3)
        self.assertEqual(result["setup"]["counts"]["exp_log"], 3)
        self.assertEqual(result["setup"]["cpu"], 36)
        self.assertEqual(result["setup"]["gpu"], 12)
        self.assertEqual(result["stages"]["Linear"]["cpu"], 3)
        self.assertEqual(result["stages"]["T"]["cpu"], 30)
        self.assertEqual(result["cpu"], 33)
        self.assertEqual(result["gpu"], 27)
        self.assertEqual(result["sensitivity"]["cpu"], {"half": 18., "double": 63})
        self.assertEqual(result["sensitivity"]["gpu"], {"half": 15., "double": 51})

    def test_nested_results_and_dead_code(self):
        @jax.jit
        def helper(t, x):
            return jnp.cos(t), jnp.sin(x), jnp.exp(x + t)

        def pixel(t, x):
            with jax.named_scope("pg_W"):
                table, values, unused = helper(t, x)
                return values + table

        result = cost.measure(pixel, self.theta, self.scene)
        self.assertEqual(result["counts"]["trig"], 3)
        self.assertEqual(result["counts"]["exp_log"], 0)
        self.assertEqual(result["setup"]["counts"]["trig"], 3)
        self.assertEqual(result["stages"]["W"]["cpu"], 51)

    def test_dots_reductions_and_indexing(self):
        def pixel(t, x):
            return (x @ t.reshape(3, 3)) + jnp.sum(x)

        result = cost.measure(pixel, jnp.arange(9.), self.scene)
        self.assertEqual(result["cpu"], 3 * (3 + 2) + 2 + 3)

        def lookup(t, x):
            table = jnp.exp(t)
            return x * table[x.astype(jnp.int32)]

        result = cost.measure(lookup, self.theta, self.scene)
        self.assertEqual(result["counts"]["lookup"], 3)
        self.assertEqual(result["counts"]["exp_log"], 0)
        self.assertEqual(result["setup"]["counts"]["exp_log"], 3)

        def sorted_index(t, x):
            return jnp.searchsorted(t, x, side="right", method="compare_all")

        result = cost.measure(sorted_index, self.theta, self.scene)
        self.assertEqual(result["counts"]["arithmetic"], 3 * (3 + 2))

    def test_static_loops_and_unknown_iterations(self):
        def pixel(t, x):
            def step(state, _):
                output = jax.lax.fori_loop(0, 3, lambda i, v: v + t, state)
                return output, output**2
            y, samples = jax.lax.scan(step, x, xs=None, length=2)
            return y + samples.sum(axis=0)

        result = cost.measure(pixel, self.theta, self.scene)
        self.assertEqual(result["cpu"], 2 * 3 * 3 + 2 * 3 + 3 + 3)
        with self.assertRaisesRegex(ValueError, "while"):
            cost.measure(lambda t, x: jax.lax.while_loop(lambda v: v.sum() < 1., lambda v: v + t, x),
                         self.theta, self.scene)

    def test_scalar_powers_and_select(self):
        result = cost.measure(lambda t, x: jnp.where(x > 0., x**3, x**t), self.theta, self.scene)
        self.assertEqual(result["counts"]["arithmetic"], 3 * (1 + 2 + 1))
        self.assertEqual(result["counts"]["pow"], 3)
        self.assertEqual(result["gpu"], 42)
        self.assertEqual(result["cpu"], 84)

    def test_contract(self):
        with self.assertRaises(ValueError):
            cost.measure(lambda t, x: x, self.theta, self.scene[0])
        with self.assertRaises(ValueError):
            cost.measure(lambda t, x: (x, x), self.theta, self.scene)
