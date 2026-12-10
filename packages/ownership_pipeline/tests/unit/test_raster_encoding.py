from ownership_pipeline.encoding_resources import _named_payload, encoding_dictionary_payload


def _load_payload() -> dict[str, object]:
    return encoding_dictionary_payload()


def test_curated_symbology_colors_cover_every_group() -> None:
    payload = _load_payload()
    colors = _named_payload("curated_symbology_colors.json")["curated_symbology_group"]
    want = {entry["curated_symbology_group"] for entry in payload["final_encoded_codes"]}

    assert set(colors) == want
    assert all(len(hex_code) == 7 and hex_code.startswith("#") for hex_code in colors.values())


def test_ownership_dictionary_matches_final_encoding_domain() -> None:
    payload = _load_payload()
    ownership_by_code = {entry["code"]: entry for entry in payload["ownership_classes"]}

    assert len(payload["ownership_classes"]) == 13
    assert tuple(entry["code"] for entry in payload["ownership_classes"]) == (-98, -99, 25, 26, 31, 13, 32, 23, 41, 42, 43, 44, 45)
    assert ownership_by_code[-98]["is_missing_data"] is True
    assert ownership_by_code[-99]["source_derived_from"] == "missing_or_incomplete_attributes"
    assert ownership_by_code[26]["source_derived_from"] == "final_pad_overlay"
    assert ownership_by_code[44]["source_derived_from"] == "final_il_overlay"


def test_raster_encoding_dictionary_maps_every_final_combination() -> None:
    payload = _load_payload()
    raster_by_code = {entry["raster_code"]: entry for entry in payload["final_encoded_codes"]}
    raster_code_by_combination = {
        (entry["ownership_code"], entry["landcover_group"]): entry["raster_code"]
        for entry in payload["final_encoded_codes"]
    }

    assert len(payload["final_encoded_codes"]) == 234
    assert payload["reserved_codes"] == {"0": "Reserved nodata/background code."}
    assert raster_code_by_combination[(-98, "unknown")] == 1
    assert raster_code_by_combination[(-98, "tcc_forest_from_barren")] == 18
    assert raster_code_by_combination[(-99, "unknown")] == 19
    assert raster_code_by_combination[(25, "open_water")] == 38
    assert raster_code_by_combination[(45, "tcc_forest_from_barren")] == 234

    developed = raster_by_code[raster_code_by_combination[(41, "developed")]]
    assert tuple(developed["landcover_codes"]) == (21, 22, 23, 24)
    assert developed["is_forested"] is False
    assert developed["combination_name"] == "Corporate | Developed"
    assert developed["curated_symbology_group"] == "Non Forest"


def test_raster_encoding_dictionary_exports_tabular_mapping() -> None:
    payload = _load_payload()
    first_entry = payload["final_encoded_codes"][0]
    developed_codes = [entry for entry in payload["final_encoded_codes"] if entry["landcover_group"] == "developed"]
    curated_groups = {entry["curated_symbology_group"] for entry in payload["final_encoded_codes"]}

    assert list(payload.keys()) == [
        "ownership_classes",
        "landcover_classes",
        "landcover_encoding_groups",
        "reserved_codes",
        "final_encoded_codes",
    ]
    assert first_entry["combination_name"] == "No spatial parcel coverage | Unknown or missing landcover"
    assert first_entry["curated_symbology_group"] == "Non Forest"
    assert any(entry["landcover_codes"] == [21, 22, 23, 24] for entry in developed_codes)
    assert curated_groups == {
        "Water",
        "Corporate Forest",
        "Family Forest",
        "Federal Forest",
        "State Forest",
        "Local Forest",
        "Tribal Forest",
        "Non Forest",
        "Unknown Forest",
    }


def test_raster_encoding_dictionary_assigns_curated_symbology_groups() -> None:
    payload = _load_payload()
    group_by_combination = {
        (entry["ownership_code"], entry["landcover_group"]): entry["curated_symbology_group"]
        for entry in payload["final_encoded_codes"]
    }

    assert group_by_combination[(-98, "open_water")] == "Water"
    assert group_by_combination[(-99, "deciduous_forest")] == "Unknown Forest"
    assert group_by_combination[(25, "mixed_forest")] == "Federal Forest"
    assert group_by_combination[(13, "evergreen_forest")] == "State Forest"
    assert group_by_combination[(23, "woody_wetlands")] == "Local Forest"
    assert group_by_combination[(44, "tcc_forest_from_shrub")] == "Tribal Forest"
    assert group_by_combination[(45, "deciduous_forest")] == "Family Forest"
    assert group_by_combination[(45, "grassland")] == "Non Forest"
    assert group_by_combination[(41, "open_water")] == "Water"
    assert group_by_combination[(42, "crops")] == "Non Forest"
    assert group_by_combination[(43, "mixed_forest")] == "Corporate Forest"
