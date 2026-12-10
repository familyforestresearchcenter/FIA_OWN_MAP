from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from ...encoding_resources import landcover_classes


STATE_COLUMNS = ("STATE_FIPS", "STATE")

# Census state-level FIPS -> USPS postal code (50 states, DC, and territories).
STATE_FIPS_TO_USPS = {
    "01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA", "08": "CO", "09": "CT",
    "10": "DE", "11": "DC", "12": "FL", "13": "GA", "15": "HI", "16": "ID", "17": "IL",
    "18": "IN", "19": "IA", "20": "KS", "21": "KY", "22": "LA", "23": "ME", "24": "MD",
    "25": "MA", "26": "MI", "27": "MN", "28": "MS", "29": "MO", "30": "MT", "31": "NE",
    "32": "NV", "33": "NH", "34": "NJ", "35": "NM", "36": "NY", "37": "NC", "38": "ND",
    "39": "OH", "40": "OK", "41": "OR", "42": "PA", "44": "RI", "45": "SC", "46": "SD",
    "47": "TN", "48": "TX", "49": "UT", "50": "VT", "51": "VA", "53": "WA", "54": "WV",
    "55": "WI", "56": "WY",
    "60": "AS", "66": "GU", "69": "MP", "72": "PR", "78": "VI",
}


@dataclass(frozen=True, slots=True)
class FinalOutputSchema:
    columns: tuple[str, ...]
    required_columns: tuple[str, ...]
    landcover_proportion_columns: tuple[str, ...]
    forest_proportion_columns: tuple[str, ...]
    derived_columns: tuple[str, ...]
    rename_map: dict[str, str]


@lru_cache(maxsize=1)
def default_final_output_schema() -> FinalOutputSchema:
    landcover_columns = tuple(f'LC_{int(entry["code"])}_PROP' for entry in landcover_classes())
    forest_columns = tuple(
        f'LC_{int(entry["code"])}_PROP' for entry in landcover_classes() if entry["is_forested"]
    )
    derived_columns = (
        "Total_Parcels_Owned",
        "Forest_Total",
        "Forest_Area",
        "Total_Forest_Acres_Owned",
        "Forest_Parcel",
        "Total_Forest_Parcels_Owned",
    )
    # Columns that must already exist on the dataset (after renames); landcover and derived
    # columns are excluded because the builder fills or computes them.
    source_columns = (
        "PRCLDMPID",
        "FIPS",
        "PARCELAPN",
        "CENTROID_LONG_EPSG4269",
        "CENTROID_LAT_EPSG4269",
        "PARCEL_AREA",
        "COUNTY_FIPS",
        "COUNTY_NAME",
        "IL_Flag",
        "GOV_Flag",
        "OWN1",
        "OWN2",
        "MCAREOFNAM",
        "MHSNUMB",
        "MPREDIR",
        "MSTNAME",
        "MMODE",
        "MUNITPRFX",
        "MUNITNUM",
        "MCITY",
        "MSTATE",
        "MZIP",
        "MZIP4",
        "OWNERSHIP_ID",
        "OWNCD",
        "household_id",
        "is_junior",
        "classification_source",
        "classification_reason",
        "JOIN_INDEX",
    )
    columns = (
        *source_columns[:2],
        *STATE_COLUMNS,
        *source_columns[2:23],
        *landcover_columns,
        *source_columns[23:29],
        *derived_columns,
        "JOIN_INDEX",
    )
    return FinalOutputSchema(
        columns=columns,
        required_columns=source_columns,
        landcover_proportion_columns=landcover_columns,
        forest_proportion_columns=forest_columns,
        derived_columns=derived_columns,
        rename_map=_build_landcover_rename_map(),
    )


@lru_cache(maxsize=1)
def _build_landcover_rename_map() -> dict[str, str]:
    rename_map = {entry["name"]: f'LC_{int(entry["code"])}_PROP' for entry in landcover_classes()}
    rename_map.update(
        {
            "Herbaceuous": "LC_71_PROP",
            "Hay/Pasture": "LC_81_PROP",
            "Emergent Herbaceuous Wetlands": "LC_95_PROP",
        }
    )
    return rename_map
