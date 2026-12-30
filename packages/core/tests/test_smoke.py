"""Smoke test — verify rainforge_core and all subpackages are importable."""


def test_core_importable():
    import rainforge_core

    assert rainforge_core is not None
    assert rainforge_core.ValidationError is not None


def test_subpackages_importable():
    """Every implemented subpackage can be imported without error."""
    import rainforge_core.config
    import rainforge_core.schemas
    import rainforge_core.io
    import rainforge_core.events
    import rainforge_core.states
    import rainforge_core.models
    import rainforge_core.retrieval
    import rainforge_core.generation
    import rainforge_core.evaluation

    assert rainforge_core.io is not None
    assert rainforge_core.events is not None
    assert rainforge_core.states is not None
    assert rainforge_core.models is not None
    assert rainforge_core.retrieval is not None
    assert rainforge_core.generation is not None
    assert rainforge_core.evaluation is not None
