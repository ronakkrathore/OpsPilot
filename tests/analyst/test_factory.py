from unittest.mock import Mock

from opspilot.analyst import factory


def test_create_analyst_pipeline(monkeypatch):
    fake_provider = Mock()
    fake_pipeline = Mock()

    fake_pipeline_class = Mock(return_value=fake_pipeline)
    fake_provider_class = Mock(return_value=fake_provider)

    monkeypatch.setattr(
        factory,
        "GroqProvider",
        fake_provider_class,
    )
    monkeypatch.setattr(
        factory,
        "AnalystPipeline",
        fake_pipeline_class,
    )

    db_client = Mock()

    result = factory.create_analyst_pipeline(
        db_client=db_client,
        max_rows=500,
    )

    fake_provider_class.assert_called_once_with()

    fake_pipeline_class.assert_called_once_with(
        db_client=db_client,
        sql_generator_fn=fake_provider.generate,
        max_rows=500,
    )

    assert result is fake_pipeline