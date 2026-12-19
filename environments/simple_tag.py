"""Factory entry point for the simple-tag particle experiment."""


def make_env(build_scenario, **options):
    """Construct an environment through an injected particle scenario loader."""
    return build_scenario("simple_tag", **options)
