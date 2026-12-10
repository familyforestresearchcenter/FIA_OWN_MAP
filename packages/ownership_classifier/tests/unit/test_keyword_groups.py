from ownership_classifier.core.models import CanonicalKeyword, Keyword, KeywordGroup
from ownership_classifier.resources.keyword_resources import ClassificationKeywordResources


def test_keyword_respects_boundaries() -> None:
    resources = ClassificationKeywordResources(
        groups={"corp": KeywordGroup(name="corp", keywords=(Keyword(value="CORP"),))}
    )
    assert resources.group_matches_text("corp", "USA STEEL CORP")
    assert not resources.group_matches_text("corp", "CORPORATE HOLDINGS")


def test_keyword_group_returns_boolean_match() -> None:
    resources = ClassificationKeywordResources(
        groups={
            "family_trust": KeywordGroup(
                name="family_trust",
                keywords=(
                    Keyword(value="FAMILY TRUST"),
                    Keyword(value="FAMILY FARMS"),
                ),
            )
        }
    )
    assert resources.group_matches_text("family_trust", "HARRIS FAMILY TRUST LLC")
    assert not resources.group_matches_text("family_trust", "USA STEEL CORP")


def test_multi_word_keyword_respects_phrase_boundaries() -> None:
    resources = ClassificationKeywordResources(
        groups={
            "local_government": KeywordGroup(
                name="local_government",
                keywords=(Keyword(value="CITY OF"),),
            )
        }
    )

    assert resources.group_matches_text("local_government", "CITY OF ADAIR")
    assert not resources.group_matches_text("local_government", "THE ELECTRICITY OF AMERICA")


def test_keyword_group_exposes_owncd_class() -> None:
    definition = CanonicalKeyword(
        name="Weyerhaeuser",
        keyword_group="corporate",
        owncd=41,
        unique_owner=True,
        search_terms=(Keyword(value="WEYERHAEUSER", hard_match=True),),
    )
    resources = ClassificationKeywordResources(
        groups={"corporate": KeywordGroup(name="corporate", keywords=definition.search_terms)},
        keyword_definitions={"Weyerhaeuser": definition},
    )
    assert resources.hard_match_names(("WEYERHAEUSER COMPANY", "")) == ("Weyerhaeuser",)
    assert resources.hard_match_names(("SMALL FAMILY TRUST", "")) == ()
    assert definition.owncd == 41


def test_acronym_keyword_matches_spaced_variants() -> None:
    group = KeywordGroup(
        name="federal",
        keywords=(Keyword(value="USA", acronym=True),),
    )
    resources = ClassificationKeywordResources(groups={"federal": group})
    assert resources.group_matches_text("federal", "LAND HELD BY USA")
    assert resources.group_matches_text("federal", "LAND HELD BY U S A")
    assert resources.group_matches_text("federal", "LAND HELD BY U.S.A.")


def test_keyword_group_match_mask_checks_owner_columns() -> None:
    import pandas as pd

    group = KeywordGroup(
        name="corp",
        keywords=(Keyword(value="CORP"),),
    )
    df = pd.DataFrame(
        [
            {"OWN1": "HARRIS FAMILY TRUST LLC", "OWN2": ""},
            {"OWN1": "USA STEEL", "OWN2": "CORP HOLDINGS"},
            {"OWN1": "COUNTY OF ADAIR", "OWN2": ""},
        ]
    )
    resources = ClassificationKeywordResources(groups={"corp": group})
    mask = resources.group_match_mask("corp", df)
    assert mask.tolist() == [False, True, False]


def test_keyword_resources_expose_required_groups() -> None:
    resources = ClassificationKeywordResources(
        groups={
            "corp": KeywordGroup(name="corp", keywords=(Keyword(value="CORP"),)),
            "family_trust": KeywordGroup(
                name="family_trust",
                keywords=(Keyword(value="FAMILY TRUST"),),
            ),
        }
    )
    assert resources.validate_required_groups(("corp", "family_trust")) == ()
    assert resources.validate_required_groups(("missing",)) == (
        "Missing required keyword group: missing",
    )


def test_keyword_resources_load_json_definitions() -> None:
    import json
    import tempfile
    from pathlib import Path

    payload = {
        "Forest Service": {
            "keyword_group": "federal",
            "OWNCD": 25,
            "unique_owner": True,
            "search_terms": {
                "forest service": {"acronym": False, "hard_match": False},
                "forest serv": {"acronym": False, "hard_match": False},
                "fs": {"acronym": True, "hard_match": False},
            },
        },
        "Weyerhaeuser": {
            "keyword_group": "corporate",
            "OWNCD": 41,
            "unique_owner": True,
            "search_terms": {
                "weyerhaeuser": {"acronym": False, "hard_match": True},
                "weyco": {"acronym": False, "hard_match": False},
            },
        },
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "keywords.json"
        path.write_text("// test comment\n" + json.dumps(payload), encoding="utf-8")
        resources = ClassificationKeywordResources.from_json(path)

    assert "Forest Service" in resources.keyword_definitions
    assert resources.keyword_definitions["Forest Service"].keyword_group == "federal"
    assert resources.keyword_definitions["Forest Service"].owncd == 25
    assert resources.keyword_definitions["Forest Service"].unique_owner
    assert resources.group_matches_text("federal", "UNITED STATES FOREST SERVICE")
    assert resources.group_matches_text("federal", "FS ROAD 210")
    assert resources.hard_match_names(("WEYERHAEUSER COMPANY", "")) == ("Weyerhaeuser",)
    assert resources.hard_match_names(("WEYCO TIMBER", "")) == ()
    assert resources.hard_match_definitions(("WEYERHAEUSER COMPANY", ""))[0].owncd == 41


def test_default_keyword_json_seed_loads() -> None:
    resources = ClassificationKeywordResources.from_default_json()

    assert "Weyerhaeuser" in resources.keyword_definitions
    assert resources.keyword_definitions["Weyerhaeuser"].owncd == 41
    assert resources.keyword_definitions["Weyerhaeuser"].unique_owner
    assert resources.keyword_definitions["Forest Service"].owncd == 25
    assert resources.keyword_definitions["Forest Service"].unique_owner
    assert resources.keyword_definitions["Bureau OF Indian Affairs"].unique_owner
    assert not resources.keyword_definitions["Realty"].unique_owner
    assert "LLC" not in resources.keyword_definitions
    assert "L L C" not in resources.keyword_definitions
    assert "LP" not in resources.keyword_definitions
    assert "L P" not in resources.keyword_definitions
    assert "LTD" not in resources.keyword_definitions
    assert "Mainten" not in resources.keyword_definitions
    assert "Maintenanc" not in resources.keyword_definitions
    assert "NATL PARK" not in resources.keyword_definitions
    assert "US DEPT INTR NATL PARK Service" not in resources.keyword_definitions
    assert "US DEPT OF Transportation" not in resources.keyword_definitions
    assert "DEPT OF Interior" not in resources.keyword_definitions
    assert "US DEPT" not in resources.keyword_definitions
    assert "INTR" not in resources.keyword_definitions
    assert "Associ" not in resources.keyword_definitions
    assert "Associates" not in resources.keyword_definitions
    assert "Associations" not in resources.keyword_definitions
    assert "Enterprises" not in resources.keyword_definitions
    assert "Investments" not in resources.keyword_definitions
    assert "Mosques" not in resources.keyword_definitions
    assert "Revoc" not in resources.keyword_definitions
    assert "INC" not in resources.keyword_definitions
    assert "CORP" not in resources.keyword_definitions
    assert "DEPT" not in resources.keyword_definitions
    assert "DOT" not in resources.keyword_definitions
    assert "GOVT" not in resources.keyword_definitions
    assert "JR" not in resources.keyword_definitions
    assert "Limited Liability Company" not in resources.keyword_definitions
    assert "Limited Partnership" not in resources.keyword_definitions
    assert resources.keyword_definitions["FARM"].keyword_group == "agriculture"
    assert tuple(k.value for k in resources.keyword_definitions["FARM"].search_terms) == (
        "FARM",
        "FARMS",
    )
    assert resources.keyword_definitions["Ranch"].keyword_group == "agriculture"
    assert tuple(k.value for k in resources.keyword_definitions["Ranch"].search_terms) == (
        "RANCH",
        "RANCHES",
    )
    assert resources.keyword_definitions["Orchard"].keyword_group == "agriculture"
    assert tuple(k.value for k in resources.keyword_definitions["Orchard"].search_terms) == (
        "ORCHARD",
        "ORCHARDS",
    )
    assert resources.keyword_definitions["Vineyard"].keyword_group == "agriculture"
    assert tuple(k.value for k in resources.keyword_definitions["Vineyard"].search_terms) == (
        "VINEYARD",
        "VINEYARDS",
    )
    assert resources.keyword_definitions["Cattle"].keyword_group == "agriculture"
    assert tuple(k.value for k in resources.keyword_definitions["Cattle"].search_terms) == (
        "CATTLE",
    )
    assert tuple(k.value for k in resources.keyword_definitions["Maintenance"].search_terms) == (
        "MAINTEN",
        "MAINTENANC",
        "MAINTENANCE",
    )
    assert tuple(k.value for k in resources.keyword_definitions["Association"].search_terms) == (
        "ASSOCI",
        "ASSOCIATES",
        "ASSOCIATION",
        "ASSOCIATIONS",
    )
    assert tuple(k.value for k in resources.keyword_definitions["Enterprise"].search_terms) == (
        "ENTERPRISE",
        "ENTERPRISES",
    )
    assert tuple(k.value for k in resources.keyword_definitions["Investment"].search_terms) == (
        "INVESTMENT",
        "INVESTMENTS",
    )
    assert tuple(k.value for k in resources.keyword_definitions["Mosque"].search_terms) == (
        "MOSQUE",
        "MOSQUES",
    )
    assert tuple(k.value for k in resources.keyword_definitions["Revocable"].search_terms) == (
        "REVOC",
        "REVOCABLE",
    )
    assert tuple(k.value for k in resources.keyword_definitions["National Park"].search_terms) == (
        "NATIONAL PARK",
        "NATL PARK",
    )
    assert tuple(k.value for k in resources.keyword_definitions["National Park Service"].search_terms) == (
        "NATIONAL PARK SERVICE",
        "PARK SERVICE",
        "US DEPT INTR NATL PARK SERVICE",
        "US DEPT OF INTERIOR NATL PARK SERVICE",
        "US DEPARTMENT OF INTERIOR NATL PARK SERVICE",
        "US DEPT OF INTERIOR NATIONAL PARK SERVICE",
        "US DEPARTMENT OF INTERIOR NATIONAL PARK SERVICE",
        "NPS",
    )
    assert "Incorporated" not in resources.keyword_definitions
    assert any(
        k.value == "CORP" and k.acronym
        for k in resources.keyword_definitions["Corporation"].search_terms
    )
    assert any(
        k.value == "DEPT" and k.acronym
        for k in resources.keyword_definitions["Department"].search_terms
    )
    assert any(
        k.value == "DOT" and k.acronym
        for k in resources.keyword_definitions["Department OF Transportation"].search_terms
    )
    assert "US DEPT OF TRANSPORTATION" in tuple(
        k.value for k in resources.keyword_definitions["US Department OF Transportation"].search_terms
    )
    assert "U.S. DEPARTMENT OF TRANSPORTATION" in tuple(
        k.value for k in resources.keyword_definitions["US Department OF Transportation"].search_terms
    )
    assert "DEPT OF INTERIOR" in tuple(
        k.value for k in resources.keyword_definitions["Department OF Interior"].search_terms
    )
    assert "INTR" in tuple(
        k.value for k in resources.keyword_definitions["Department OF Interior"].search_terms
    )
    assert tuple(k.value for k in resources.keyword_definitions["United States Department"].search_terms) == (
        "UNITED STATES DEPARTMENT",
        "US DEPT",
        "US DEPARTMENT",
        "U.S. DEPT",
        "U.S. DEPARTMENT",
    )
    assert tuple(k.value for k in resources.keyword_definitions["Corps OF Engineers"].search_terms) == (
        "CORPS OF ENGINEERS",
        "CORPS ENGINEERS",
        "ARMY CORPS OF ENGINEERS",
        "ARMY CORPS ENGINEERS",
        "US ARMY CORPS OF ENGINEERS",
        "US ARMY CORP OF ENGINEERS",
        "US ARMY CORP ENGINEERS",
        "US CORP OF ENGINEERS",
        "US CORP ENGINEERS",
        "USACE",
    )
    assert resources.keyword_definitions["U.S. Fish and Wildlife Service"].unique_owner
    assert tuple(k.value for k in resources.keyword_definitions["U.S. Fish and Wildlife Service"].search_terms) == (
        "U.S. FISH AND WILDLIFE SERVICE",
        "US FISH AND WILDLIFE SERVICE",
        "USFWS",
    )
    assert tuple(k.value for k in resources.keyword_definitions["United States Postal Service"].search_terms) == (
        "UNITED STATES POSTAL SERVICE",
        "US POSTAL SERVICE",
        "U.S. POSTAL SERVICE",
        "POSTAL SERVICE",
        "POSTAL",
        "USPS",
    )
    assert tuple(k.value for k in resources.keyword_definitions["Board OF Education"].search_terms) == (
        "BOARD OF EDUCATION",
        "BOARD EDUCATION",
        "BOARD EDUC",
    )
    assert resources.keyword_definitions["Board OF Regents"].keyword_group == "state_government"
    assert tuple(k.value for k in resources.keyword_definitions["Board OF Regents"].search_terms) == (
        "BOARD OF REGENTS",
        "BOARD REGENTS",
        "REGENTS",
    )
    assert resources.keyword_definitions["Board OF Trustees"].keyword_group == "state_government"
    assert tuple(k.value for k in resources.keyword_definitions["Board OF Trustees"].search_terms) == (
        "BOARD OF TRUSTEES",
        "BOARD TRUSTEES",
    )
    assert resources.keyword_definitions["Department OF Natural Resources"].keyword_group == "state_government"
    assert tuple(k.value for k in resources.keyword_definitions["Department OF Natural Resources"].search_terms) == (
        "DEPARTMENT OF NATURAL RESOURCES",
        "DEPT OF NATURAL RESOURCES",
        "DNR",
    )
    assert resources.keyword_definitions["Family"].keyword_group == "family"
    assert resources.keyword_definitions["Public Library"].keyword_group == "local_government"
    assert tuple(k.value for k in resources.keyword_definitions["Public Library"].search_terms) == (
        "PUBLIC LIBRARY",
    )
    assert resources.keyword_definitions["Library"].keyword_group == "local_government"
    assert tuple(k.value for k in resources.keyword_definitions["Library"].search_terms) == (
        "LIBRARY",
    )
    assert resources.keyword_definitions["Municipality"].keyword_group == "local_government"
    assert tuple(k.value for k in resources.keyword_definitions["Municipality"].search_terms) == (
        "MUNICIPALITY",
    )
    assert resources.keyword_definitions["Municipal Works"].keyword_group == "local_government"
    assert tuple(k.value for k in resources.keyword_definitions["Municipal Works"].search_terms) == (
        "MUNICIPAL WORKS",
        "MUN WORKS",
    )
    assert resources.keyword_definitions["Management"].keyword_group == "corporate"
    assert tuple(k.value for k in resources.keyword_definitions["Management"].search_terms) == (
        "MANAGEMENT",
        "MGMT",
    )
    assert resources.keyword_definitions["Economic Development District"].keyword_group == "local_government"
    assert tuple(k.value for k in resources.keyword_definitions["Economic Development District"].search_terms) == (
        "ECONOMIC DEVELOPMENT DISTRICT",
        "ECONOMIC DEVELOPMENT DIST",
        "ECONOMIC DEV DISTRICT",
        "ECONOMIC DEV DIST",
    )
    assert tuple(k.value for k in resources.keyword_definitions["BOYS Scouts"].search_terms) == (
        "BOY SCOUTS",
        "BOYS SCOUTS",
        "BOY SCOUTS OF AMERICA",
        "BOYS SCOUTS OF AMERICA",
    )
    assert tuple(k.value for k in resources.keyword_definitions["Girls Scouts"].search_terms) == (
        "GIRL SCOUTS",
        "GIRLS SCOUTS",
        "GIRL SCOUTS OF AMERICA",
        "GIRLS SCOUTS OF AMERICA",
    )
    assert tuple(k.value for k in resources.keyword_definitions["School District"].search_terms) == (
        "SCHOOL DISTRICT",
        "SCHOOL DIST",
    )
    assert resources.keyword_definitions["Volunteer Department"].keyword_group == "local_government"
    assert tuple(k.value for k in resources.keyword_definitions["Volunteer Department"].search_terms) == (
        "VOLUNTEER DEPARTMENT",
        "VOLUNTEER DEPT",
    )
    assert resources.keyword_definitions["Volunteer Fire"].keyword_group == "local_government"
    assert tuple(k.value for k in resources.keyword_definitions["Volunteer Fire"].search_terms) == (
        "VOLUNTEER FIRE",
    )
    assert resources.keyword_definitions["Volunteer Fire Department"].keyword_group == "local_government"
    assert tuple(k.value for k in resources.keyword_definitions["Volunteer Fire Department"].search_terms) == (
        "VOLUNTEER FIRE DEPARTMENT",
        "VOLUNTEER FIRE DEPT",
        "VOLUNTARY FIRE DEPARTMENT",
        "VOLUNTARY FIRE DEPT",
    )
    assert resources.keyword_definitions["Housing Authority"].keyword_group == "association_43"
    assert resources.keyword_definitions["Housing Authority"].owncd == 43
    assert any(
        k.value == "HOUSING AUTHORITY" and not k.hard_match
        for k in resources.keyword_definitions["Housing Authority"].search_terms
    )
    assert resources.keyword_definitions["Community Assoc"].keyword_group == "housing_association_43"
    assert tuple(k.value for k in resources.keyword_definitions["Community Assoc"].search_terms) == (
        "COMMUNITY ASSOC",
        "COMMUNITY ASSOCIATION",
        "COMMUNITY ASSN",
    )
    assert resources.keyword_definitions["Condo Assoc"].keyword_group == "condominium_43"
    assert "CONDOMINIUM" in tuple(k.value for k in resources.keyword_definitions["Condo Assoc"].search_terms)
    assert resources.keyword_definitions["Homeowners"].keyword_group == "housing_association_43"
    assert any(k.value == "HOA" and k.acronym for k in resources.keyword_definitions["Homeowners"].search_terms)
    assert resources.keyword_definitions["Owners Association"].keyword_group == "owners_association_43"
    assert tuple(k.value for k in resources.keyword_definitions["Owners Association"].search_terms) == (
        "COUNCIL OF UNIT OWNERS",
        "COUNCIL UNIT OWNERS",
        "OWNERS ASSOCIATION",
        "OWNERS ASSOC",
        "OWNERS ASSN",
        "PROPERTY OWNERS",
        "PROP OWNERS",
        "LOT OWNERS",
        "UNIT OWNERS",
    )
    assert resources.keyword_definitions["Townhouse Association"].keyword_group == "housing_association_43"
    assert "TOWNHOUSE" in tuple(k.value for k in resources.keyword_definitions["Townhouse Association"].search_terms)
    assert resources.keyword_definitions["Maintenance Association"].keyword_group == "housing_association_43"
    assert tuple(k.value for k in resources.keyword_definitions["Maintenance Association"].search_terms) == (
        "MAINT ASSOC",
        "MAINTENANCE ASSOC",
        "MAINTENANCE ASSOCIATION",
    )
    assert resources.keyword_definitions["Master Association"].keyword_group == "housing_association_43"
    assert tuple(k.value for k in resources.keyword_definitions["Master Association"].search_terms) == (
        "MASTER ASSOCIATION",
        "MASTER ASSOC",
        "MASTER ASSN",
    )
    assert tuple(k.value for k in resources.keyword_definitions["Revoc Trust"].search_terms) == (
        "REVOC TRUST",
        "REVOC TRUS",
        "REVOCABLE TRUST",
        "REVOCABLE TRUS",
        "REV TR OF",
        "REV TR",
    )
    assert resources.keyword_definitions["Public Service"].keyword_group == "state_government"
    assert resources.keyword_definitions["Public Service"].owncd == 31
    assert tuple(k.value for k in resources.keyword_definitions["Public Service"].search_terms) == (
        "PUBLIC SERVICE",
        "PUBLIC SERVICE CO",
        "PUBLIC SERVICE COMPANY",
        "PUBLIC SERVICE COMMISSION",
    )
    assert resources.keyword_definitions["Public Service District"].keyword_group == "local_government"
    assert resources.keyword_definitions["Public Service District"].owncd == 32
    assert tuple(k.value for k in resources.keyword_definitions["Public Service District"].search_terms) == (
        "PUBLIC SERVICE DISTRICT",
        "PUBLIC SERVICE DIST",
    )
    assert resources.keyword_definitions["Public University"].keyword_group == "state_government"
    assert resources.keyword_definitions["Public University"].owncd == 31
    assert resources.keyword_definitions["University"].keyword_group == "state_government"
    assert resources.keyword_definitions["University"].owncd == 31
    assert resources.keyword_definitions["University OF"].keyword_group == "state_government"
    assert resources.keyword_definitions["University OF"].owncd == 31
    assert not any(
        k.hard_match
        for k in resources.keyword_definitions["United States Department"].search_terms
    )
    assert not any(
        k.hard_match
        for k in resources.keyword_definitions["National Park"].search_terms
    )
    assert any(
        k.value == "GOVT" and k.acronym
        for k in resources.keyword_definitions["Government"].search_terms
    )
    assert any(
        k.value == "JR" and k.acronym
        for k in resources.keyword_definitions["Junior"].search_terms
    )
    assert "NOAA" not in resources.keyword_definitions
    assert resources.keyword_definitions["National Oceanic AND Atmospheric"].search_terms[-1].value == "NOAA"
    assert "DOD" not in resources.keyword_definitions
    assert "DOE" not in resources.keyword_definitions
    assert "FBI" not in resources.keyword_definitions
    assert "USA" not in resources.keyword_definitions
    assert any(k.value == "DOD" and k.acronym for k in resources.keyword_definitions["Department OF Defense"].search_terms)
    assert any(k.value == "DOE" and k.acronym for k in resources.keyword_definitions["Department OF Energy"].search_terms)
    assert any(k.value == "FBI" and k.acronym for k in resources.keyword_definitions["Federal Bureau OF Investigation"].search_terms)
    assert any(k.value == "USA" and k.acronym for k in resources.keyword_definitions["United States OF America"].search_terms)
    assert any(k.value == "USPS" and k.acronym for k in resources.keyword_definitions["United States Postal Service"].search_terms)
    assert any(
        k.value == "UNITED STATES OF AMERICA" and k.hard_match
        for k in resources.keyword_definitions["United States OF America"].search_terms
    )
    assert any(
        k.value == "POSTAL SERVICE" and k.hard_match
        for k in resources.keyword_definitions["United States Postal Service"].search_terms
    )
    assert any(
        k.value == "POSTAL" and not k.hard_match
        for k in resources.keyword_definitions["United States Postal Service"].search_terms
    )
    assert any(
        k.value == "USA" and not k.hard_match
        for k in resources.keyword_definitions["United States OF America"].search_terms
    )
    assert resources.hard_match_names(("USPS", "")) == ("United States Postal Service",)
    assert resources.hard_match_names(("ARMY CORPS ENGINEERS", "")) == ("Corps OF Engineers",)
    assert resources.hard_match_names(("FORCE AIR ACADEMY", "")) == ("United States Air Force Academy",)
    assert resources.hard_match_names(("N A S, A", "")) == ("National Aeronautics AND Space Administration",)
    assert resources.hard_match_names(("BOY SCOUTS OF AMERICA COUNCIL 61", "")) == ("BOYS Scouts",)
    assert resources.hard_match_names(("GIRL SCOUTS OF AMERICA", "")) == ("Girls Scouts",)
    assert resources.keyword_definitions["Authority"].keyword_group == "local_government"
    assert resources.keyword_definitions["Credit"].keyword_group == "corporate"
    assert resources.keyword_definitions["Trust"].keyword_group == "trust"
    assert tuple(k.value for k in resources.keyword_definitions["Trust"].search_terms) == (
        "TRUST",
        "LIFE ESTATE",
        "LIFE ESTATES",
    )
    assert resources.keyword_definitions["CITY OF"].keyword_group == "local_government"
    assert resources.keyword_definitions["GOLF"].keyword_group == "association_43"
    assert resources.keyword_definitions["Agency"].keyword_group == "general_government"
    assert resources.keyword_definitions["Department OF Transportation"].keyword_group == "general_government"
    assert tuple(k.value for k in resources.keyword_definitions["YMCA"].search_terms) == (
        "YMCA",
        "YOUNG MENS CHRISTIAN ASSN",
        "YOUNG MENS CHRISTIAN ASSOCIATION",
        "YWCA",
    )
    assert "corporate_known" in resources.groups
    assert "biz_word_drop" not in resources.groups
    assert "name_cleaner" not in resources.groups


def test_keyword_group_can_be_extended() -> None:
    resources = ClassificationKeywordResources(
        groups={"government": KeywordGroup(name="government", keywords=(Keyword(value="STATE"),))}
    )
    extended = resources.extend_group("government", (Keyword(value="DEPARTMENT"),))
    assert tuple(keyword.value for keyword in extended.keywords) == ("STATE", "DEPARTMENT")
