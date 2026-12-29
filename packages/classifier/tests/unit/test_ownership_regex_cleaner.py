from classifier.src.helpers.text_cleaning.name_cleaning_resources import NameCleaningResources
from classifier.src.helpers.text_cleaning.ownership_cleaning import default_ownership_regex_cleaner


def test_regex_cleaner_cleans_combined_owner_name() -> None:
    cleaner = default_ownership_regex_cleaner()

    cleaned_owner = cleaner.clean_ownership_name("  Acme   LLC  ", "John Jr.")

    assert cleaned_owner == "ACME JOHN JR"


def test_regex_cleaner_collapses_spaced_acronyms_before_single_letter_removal() -> None:
    cleaner = default_ownership_regex_cleaner()

    cleaned_owner = cleaner.clean_ownership_name("Y M C,  A")

    assert cleaned_owner == "YMCA"


def test_regex_cleaner_normalizes_original_owner_text_without_dropping_short_tokens() -> None:
    cleaner = default_ownership_regex_cleaner()

    raw_keyword_text = cleaner.normalize_original_owner_text("FISH, US", "WILDLIFE, SERV-REG")

    assert raw_keyword_text == "FISH US WILDLIFE SERV REG"


def test_name_cleaning_resources_load_from_default_json() -> None:
    resources = NameCleaningResources.from_default_json()

    assert "name_cleaner" in resources.groups
    assert "biz_word_drop" in resources.groups
    assert any(keyword.value == "DR." for keyword in resources.group("name_cleaner").keywords)
    assert any(keyword.value == "LLC" for keyword in resources.group("biz_word_drop").keywords)
