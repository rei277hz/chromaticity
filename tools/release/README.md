# Product version bumps

After publishing a GitHub Release in `rei277hz/perceptual-grade`, update the
development version for the product with:

```sh
python3 tools/release/bump_product_version.py perceptual_grade v0.2.0-alpha
```

The command requires an exact, published GitHub Release tag matching the
product's current version in `products/versions.toml`. It increments that
product's patch version and edits only the registry. Review and commit the
change separately. Publishing a source sync does not bump product versions.
