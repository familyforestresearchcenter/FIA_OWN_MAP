from ownership_pipeline import RuntimeSettings


def test_runtime_settings_from_system_resolves_positive_process_count() -> None:
    settings = RuntimeSettings.from_system(cpu_total=8, classification_chunk_size=250)

    assert settings.num_processes == 7
    assert settings.classification_chunk_size == 250
    assert settings.validate() == ()
