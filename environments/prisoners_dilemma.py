"""Factory entry point for the iterated prisoner's dilemma experiment."""


def make_env(build_environment, **options):
    """Construct the repeated-game environment using the supplied factory."""
    return build_environment(**options)
