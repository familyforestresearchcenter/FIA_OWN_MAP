# PAD-US field reference for PAD selection

Source: `INPUTS/PADUS4_0Geodatabase/PADUS4_0_Geodatabase.gdb`, layer `PADUS4_0Combined_Proclamation_Marine_Fee_Designation_Easement` (PAD-US 4.0), 651,088 rows.
The pipeline builds its overlay from PAD-US 4.1 (`data/reference_layers/2025/pad/PADUS4_1Geodatabase.zip`); 4.1 values may differ slightly. Counts are feature counts. Fields with more than 250 unique values show a summary only. Full names come from the geodatabase domain tables (`Agency_Type`, `Agency_Name`, `Designation_Type`, `GAP_Status`, `IUCN_Category`, `Public_Access`, `State_Name`).

## Current selection rule (`packages/configure_input_reference_data/src/configure_input_reference_data/transform/pad.py`)

- 2 Federal: `Own_Type` is FED or contains FEDERAL, or `Mang_Name` is USFS or contains FOREST SERVICE (any `Own_Type`; tested first). `Mang_Type` is not used.
- 3 State: `Own_Type` is STAT. 4 Local: `Own_Type` is LOC. The codes are written to the overlay's `GOV_Flag` column.

## Owner and manager lookups (`Own_Name`/`Mang_Name` and `Own_Type`/`Mang_Type`)

### Agency types (`Own_Type`, `Mang_Type`)

| Code | Full name |
|---|---|
| FED | Federal |
| TRIB | American Indian Lands |
| STAT | State |
| DIST | Regional Agency Special District |
| LOC | Local Government |
| NGO | Non-Governmental Organization |
| PVT | Private |
| JNT | Joint |
| UNK | Unknown |
| TERR | Territorial |
| DESG | Designation |

### Agency names (`Own_Name`, `Mang_Name`)

| Code | Full name |
|---|---|
| TVA | Tennessee Valley Authority |
| BLM | Bureau of Land Management |
| BOEM | Bureau of Ocean Energy Management |
| USBR | Bureau of Reclamation |
| FWS | U.S. Fish and Wildlife Service |
| USFS | Forest Service |
| DOD | Department of Defense |
| USACE | Army Corps of Engineers |
| DOE | Department of Energy |
| NPS | National Park Service |
| NRCS | Natural Resources Conservation Service |
| ARS | Agricultural Research Service |
| BIA | Bureau of Indian Affairs |
| NOAA | National Oceanic and Atmospheric Administration |
| BPA | Bonneville Power Administration |
| OTHF | Other or Unknown Federal Land |
| TRIB | American Indian Lands |
| SPR | State Park and Recreation |
| SDC | State Department of Conservation |
| SLB | State Land Board |
| SFW | State Fish and Wildlife |
| SDNR | State Department of Natural Resources |
| SDOL | State Department of Land |
| OTHS | Other or Unknown State Land |
| REG | Regional Agency Land |
| RWD | Regional Water Districts |
| CITY | City Land |
| CNTY | County Land |
| UNKL | Other or Unknown Local Government |
| NGO | Non-Governmental Organization |
| PVT | Private |
| JNT | Joint |
| OTHR | Other |
| UNK | Unknown |
| VI | U.S. Virgin Islands Government |
| AS | American Samoa Government |
| GU | Guam Government |
| MP | Mariana Islands Government |
| PR | Puerto Rico Government |
| FM | Federated States of Micronesia Government |
| MH | Marshall Islands Government |
| PW | Palau Government |
| UM | U.S. Minor Outlying Islands Government |
| DESG | Designation |

## Fields at a glance

| Field | Unique values | Null/blank | Full-name lookup | Listed below |
|---|---|---|---|---|
| `FeatClass` | 5 | 0 |  | all values |
| `Category` | 7 | 0 | Category | all values |
| `Own_Type` | 11 | 0 | Agency_Type | all values |
| `Own_Name` | 34 | 0 | Agency_Name | all values |
| `Loc_Own` | 39,110 | 38,451 |  | summary only |
| `Mang_Type` | 10 | 0 | Agency_Type | all values |
| `Mang_Name` | 34 | 0 | Agency_Name | all values |
| `Loc_Mang` | 33,322 | 93,169 |  | summary only |
| `Des_Tp` | 62 | 0 | Designation_Type | all values |
| `Loc_Ds` | 2,214 | 26,556 |  | summary only |
| `Unit_Nm` | 298,309 | 26 |  | summary only |
| `Loc_Nm` | 274,574 | 19,932 |  | summary only |
| `State_Nm` | 58 | 0 | State_Name | all values |
| `Agg_Src` | 147 | 0 |  | all values |
| `GIS_Src` | 6,575 | 1,112 |  | summary only |
| `Src_Date` | 4,281 | 0 |  | summary only |
| `GIS_Acres` | 14,492 | 0 |  | summary only |
| `Source_PAID` | 358,724 | 231,379 |  | summary only |
| `WDPA_Cd` | 14,320 | 0 |  | summary only |
| `Pub_Access` | 4 | 0 | Public_Access | all values |
| `Access_Src` | 202 | 0 |  | all values |
| `Access_Dt` | 17 | 6 |  | all values |
| `GAP_Sts` | 4 | 0 | GAP_Status | all values |
| `GAPCdSrc` | 61 | 0 |  | all values |
| `GAPCdDt` | 22 | 15 |  | all values |
| `IUCN_Cat` | 9 | 0 | IUCN_Category | all values |
| `IUCNCtSrc` | 9 | 0 |  | all values |
| `IUCNCtDt` | 8 | 0 |  | all values |
| `Date_Est` | 205 | 322,099 |  | all values |
| `Comments` | 41,306 | 396,762 |  | summary only |
| `EsmtHldr` | 6,081 | 312,824 |  | summary only |
| `EHoldTyp` | 11 | 312,832 |  | all values |
| `SHAPE_Length` | 645,514 | 0 |  | summary only |
| `SHAPE_Area` | 645,482 | 0 |  | summary only |
| `INC_Field` | 2 | 376,013 |  | all values |

## `FeatClass`

| Value | Features |
|---|---|
| Easement | 341,826 |
| Fee | 290,929 |
| Designation | 13,158 |
| Proclamation | 3,436 |
| Marine | 1,739 |

## `Category`

| Value | Full name | Features |
|---|---|---|
| Easement | Easement | 341,826 |
| Fee | Fee | 285,499 |
| Designation | Designation | 12,874 |
| Other | Other | 5,663 |
| Proclamation | Approved, Proclamation or Extent Boundary | 3,436 |
| Marine | Marine Area | 1,739 |
| Unknown | Unknown | 51 |

## `Own_Type`

| Value | Full name | Features |
|---|---|---|
| PVT | Private | 261,868 |
| LOC | Local Government | 183,565 |
| STAT | State | 71,410 |
| UNK | Unknown | 55,031 |
| NGO | Non-Governmental Organization | 40,111 |
| DESG | Designation | 14,029 |
| DIST | Regional Agency Special District | 13,741 |
| FED | Federal | 7,048 |
| JNT | Joint | 4,158 |
| TRIB | American Indian Lands | 74 |
| TERR | Territorial | 53 |

## `Own_Name`

| Value | Full name | Features |
|---|---|---|
| PVT | Private | 261,886 |
| CITY | City Land | 139,704 |
| UNK | Unknown | 55,031 |
| NGO | Non-Governmental Organization | 40,094 |
| CNTY | County Land | 25,654 |
| SLB | State Land Board | 23,796 |
| UNKL | Other or Unknown Local Government | 18,364 |
| DESG | Designation | 14,024 |
| OTHS | Other or Unknown State Land | 12,636 |
| REG | Regional Agency Land | 11,925 |
| SDNR | State Department of Natural Resources | 10,593 |
| SDC | State Department of Conservation | 8,413 |
| SFW | State Fish and Wildlife | 7,385 |
| SPR | State Park and Recreation | 7,085 |
| JNT | Joint | 4,156 |
| FWS | U.S. Fish and Wildlife Service | 1,993 |
| OTHF | Other or Unknown Federal Land | 1,671 |
| RWD | Regional Water Districts | 1,658 |
| SDOL | State Department of Land | 1,502 |
| USFS | Forest Service | 940 |
| BOEM | Bureau of Ocean Energy Management | 711 |
| BLM | Bureau of Land Management | 534 |
| NPS | National Park Service | 508 |
| USACE | Army Corps of Engineers | 333 |
| USBR | Bureau of Reclamation | 267 |
| TRIB | American Indian Lands | 75 |
| DOD | Department of Defense | 60 |
| VI | U.S. Virgin Islands Government | 43 |
| TVA | Tennessee Valley Authority | 26 |
| GU | Guam Government | 6 |
| OTHR | Other | 6 |
| PW | Palau Government | 4 |
| DOE | Department of Energy | 3 |
| NRCS | Natural Resources Conservation Service | 2 |

## `Loc_Own`

39,110 unique values; not listed. Top 10 by count:

| Value | Features |
|---|---|
| PVT | 107,647 |
| Private Land Owner | 53,923 |
| UNK | 47,528 |
|  | 36,995 |
| Private | 21,681 |
| State of Wyoming | 18,923 |
| E | 17,999 |
| LOC | 15,014 |
| Unknown | 10,695 |
| NGO | 10,402 |

## `Mang_Type`

| Value | Full name | Features |
|---|---|---|
| LOC | Local Government | 252,523 |
| STAT | State | 135,379 |
| NGO | Non-Governmental Organization | 98,720 |
| FED | Federal | 65,041 |
| UNK | Unknown | 60,400 |
| DIST | Regional Agency Special District | 15,914 |
| PVT | Private | 13,531 |
| JNT | Joint | 8,598 |
| TRIB | American Indian Lands | 910 |
| TERR | Territorial | 72 |

## `Mang_Name`

| Value | Full name | Features |
|---|---|---|
| CITY | City Land | 131,337 |
| NGO | Non-Governmental Organization | 98,704 |
| CNTY | County Land | 95,129 |
| UNK | Unknown | 60,394 |
| OTHS | Other or Unknown State Land | 39,824 |
| SDNR | State Department of Natural Resources | 27,932 |
| UNKL | Other or Unknown Local Government | 26,177 |
| SLB | State Land Board | 23,489 |
| NRCS | Natural Resources Conservation Service | 23,486 |
| FWS | U.S. Fish and Wildlife Service | 21,639 |
| SFW | State Fish and Wildlife | 14,838 |
| SDC | State Department of Conservation | 13,850 |
| PVT | Private | 13,547 |
| REG | Regional Agency Land | 13,021 |
| JNT | Joint | 8,606 |
| SDOL | State Department of Land | 8,063 |
| SPR | State Park and Recreation | 7,470 |
| USFS | Forest Service | 7,446 |
| OTHF | Other or Unknown Federal Land | 3,931 |
| BLM | Bureau of Land Management | 3,238 |
| RWD | Regional Water Districts | 2,749 |
| NPS | National Park Service | 1,838 |
| USACE | Army Corps of Engineers | 1,702 |
| TRIB | American Indian Lands | 911 |
| DOD | Department of Defense | 771 |
| BOEM | Bureau of Ocean Energy Management | 711 |
| USBR | Bureau of Reclamation | 167 |
| TVA | Tennessee Valley Authority | 56 |
| NOAA | National Oceanic and Atmospheric Administration | 27 |
| DOE | Department of Energy | 13 |
| ARS | Agricultural Research Service | 8 |
| GU | Guam Government | 6 |
| OTHR | Other | 4 |
| PW | Palau Government | 4 |

## `Loc_Mang`

33,322 unique values; not listed. Top 10 by count:

| Value | Features |
|---|---|
|   | 51,451 |
|  | 41,718 |
| Unknown | 36,865 |
| County | 29,469 |
| E | 16,377 |
| Unknown Local Government | 15,992 |
| Wisconsin Department of Natural Resources | 12,671 |
| The Nature Conservancy | 12,049 |
| Vermont Land Trust | 10,738 |
| Idaho Department of Lands | 7,326 |

## `Des_Tp`

| Value | Full name | Features |
|---|---|---|
| CONE | Conservation Easement | 182,880 |
| LP | Local Park | 117,939 |
| AGRE | Agricultural Easement | 68,956 |
| UNKE | Unknown Easement | 49,245 |
| SRMA | State Resource Management Area | 28,145 |
| LOTH | Local Other or Unknown | 26,743 |
| PCON | Private Conservation | 25,506 |
| FORE | Forest Stewardship Easement | 20,315 |
| SCA | State Conservation Area | 20,294 |
| LREC | Local Recreation Area | 20,000 |
| OTHE | Other Easement | 11,869 |
| LCA | Local Conservation Area | 11,397 |
| RECE | Recreation or Education Easement | 6,914 |
| SP | State Park | 6,581 |
| SOTH | State Other or Unknown | 5,259 |
| SREC | State Recreation Area | 4,827 |
| POTH | Private Other or Unknown | 4,546 |
| WPA | Watershed Protection Area | 3,312 |
| IRA | Inventoried Roadless Area | 3,096 |
| PREC | Private Recreation or Education | 3,075 |
| PPRK | Private Park | 2,630 |
| LRMA | Local Resource Management Area | 2,006 |
| HCAE | Historic or Cultural Easement | 1,929 |
| REA | Research or Educational Area | 1,717 |
| LHCA | Local Historic or Cultural Area | 1,709 |
| PROC | Approved or Proclamation Boundary | 1,665 |
| UNK | Unknown | 1,475 |
| NWR | National Wildlife Refuge | 1,312 |
| ACEC | Area of Critical Environmental Concern | 1,153 |
| MPA | Marine Protected Area | 1,028 |
| PHCA | Private Historic or Cultural   | 1,006 |
| WA | Wilderness Area | 996 |
| REC | Recreation Management Area | 930 |
| TRIBL | Native American Land Area | 924 |
| WSR | Wild and Scenic River | 912 |
| MIL | Military Land | 847 |
| RANE | Ranch Easement | 772 |
| WSA | Wilderness Study Area | 723 |
| OCS | Outer Continental Shelf Area | 711 |
| SHCA | State Historic or Cultural Area | 706 |
| FOTH | Federal Other or Unknown | 655 |
| RNA | Research Natural Area | 652 |
| RMA | Resource Management Area | 555 |
| NF | National Forest | 449 |
| PUB | National Public Lands | 445 |
| HCA | Historic or Cultural Area | 423 |
| NCA | Conservation Area | 376 |
| NM | National Monument | 215 |
| PAGR | Private Agricultural | 213 |
| NT | National Scenic or Historic Trail | 195 |
| SDA | Special Designation Area | 157 |
| ACC | Access Area | 125 |
| NSBV | National Scenic, Botanical or Volcanic Area | 107 |
| PFOR | Private Forest Stewardship | 88 |
| NP | National Park | 83 |
| SW | State Wilderness | 74 |
| ND | Not Designated | 71 |
| NRA | National Recreation Area | 60 |
| MIT | Mitigation Land or Bank | 35 |
| NG | National Grassland | 35 |
| NLS | National Lakeshore or Seashore | 17 |
| PRAN | Private Ranch | 8 |

## `Loc_Ds`

2,214 unique values; not listed. Top 10 by count:

| Value | Features |
|---|---|
| CE | 68,952 |
| ENV | 67,692 |
| LP | 66,590 |
| UNK | 49,602 |
| FARM | 36,443 |
|  | 23,606 |
| AGE | 20,525 |
| State Lands | 19,041 |
| FOR | 18,818 |
| WPA | 15,884 |

## `Unit_Nm`

298,309 unique values; not listed. Top 10 by count:

| Value | Features |
|---|---|
| Forest Conservation Act Easement | 24,863 |
| Vermont Land Trust Easement | 14,069 |
| Unknown | 10,939 |
| Unknown Idaho Department of Lands | 7,296 |
| Forest Legacy Program | 6,070 |
| Preserved Farmland | 5,887 |
| Unknown or Unnamed | 5,541 |
| Virginia Outdoors Foundation Easement | 3,597 |
| Conservation Reserve Enhancement Program | 2,569 |
| MALPF Easement | 2,446 |

## `Loc_Nm`

274,574 unique values; not listed. Top 10 by count:

| Value | Features |
|---|---|
| Forest Conservation Act Easement | 24,863 |
| State Lands | 18,880 |
|   | 12,984 |
| Vermont Land Trust Easement | 12,306 |
| Unknown | 10,930 |
|  | 6,948 |
| Forest Legacy Program | 6,070 |
| Preserved Farmland | 5,887 |
| Unknown or Unnamed | 5,541 |
| Virginia Outdoors Foundation Easement | 3,597 |

## `State_Nm`

| Value | Full name | Features |
|---|---|---|
| MD | Maryland | 60,839 |
| PA | Pennsylvania | 59,791 |
| MA | Massachusetts | 45,456 |
| CA | California | 33,927 |
| NJ | New Jersey | 31,021 |
| TX | Texas | 24,923 |
| WI | Wisconsin | 21,636 |
| VA | Virginia | 21,257 |
| WY | Wyoming | 20,992 |
| NY | New York | 20,295 |
| VT | Vermont | 19,910 |
| CT | Connecticut | 18,819 |
| CO | Colorado | 18,247 |
| MN | Minnesota | 17,176 |
| NH | New Hampshire | 16,894 |
| NC | North Carolina | 14,654 |
| IL | Illinois | 14,604 |
| MI | Michigan | 13,854 |
| ME | Maine | 12,937 |
| WA | Washington | 11,703 |
| ID | Idaho | 10,951 |
| FL | Florida | 10,569 |
| OH | Ohio | 10,148 |
| SD | South Dakota | 9,479 |
| OR | Oregon | 8,626 |
| ND | North Dakota | 8,391 |
| UT | Utah | 7,611 |
| GA | Georgia | 7,475 |
| IA | Iowa | 6,879 |
| DE | Delaware | 6,685 |
| MO | Missouri | 5,803 |
| MT | Montana | 5,528 |
| RI | Rhode Island | 5,335 |
| IN | Indiana | 4,736 |
| SC | South Carolina | 4,124 |
| KY | Kentucky | 3,725 |
| TN | Tennessee | 3,655 |
| LA | Louisiana | 2,955 |
| AZ | Arizona | 2,928 |
| NE | Nebraska | 2,912 |
| NV | Nevada | 2,769 |
| WV | West Virginia | 2,654 |
| AL | Alabama | 2,553 |
| NM | New Mexico | 2,386 |
| KS | Kansas | 2,161 |
| AR | Arkansas | 2,115 |
| AK | Alaska | 2,059 |
| OK | Oklahoma | 2,038 |
| MS | Mississippi | 1,984 |
| HI | Hawaii | 1,144 |
| PR | Puerto Rico | 665 |
| UNKF | Unknown Federal | 581 |
| DC | District of Columbia | 355 |
| VI | United States Virgin Islands | 87 |
| AS | American Samoa | 26 |
| GU | Guam | 26 |
| MP | Mariana Islands | 22 |
| UM | U.S. Minor Outlying Islands | 13 |

## `Agg_Src`

| Value | Features |
|---|---|
| NCED_PADUS4_0Easement_NCED_for_PADUS_07282023 | 189,552 |
| NE_Secured_Areas_2022_TNC_CRCStoPADUS.gdb | 147,258 |
| TPL_PADUS4_0Fee_ParkServe_DataShare_05152023 | 79,210 |
| USGS_PADUS4_0Easement_NRCS_EasementsForPADUS_14Jan2022 | 22,992 |
| WyGISC_PADUS1_4_WY | 19,521 |
| PASDA_PADUS4_0Easement_pasda_WeConservePA_PA | 19,511 |
| PADUS4_0Easements_FWS_FWSInterest_Simplified | 17,999 |
| GIN_PADUS4_0Fee_Cpad_2022b_CA | 16,328 |
| NJDEP_PADUS4_0Fee_Land_owner_openspace_NJ | 12,486 |
| CNHP_PADUS4_0Easement_COMaP_Public_v20230223_CO | 8,066 |
| DU_PADUS2_0_CARL_2016_gdb | 7,773 |
| TPWD_PADUS1_4_TX | 5,523 |
| NYNHP_PADUS4_0Fee_ NYPAD_2_Fee_NY | 5,001 |
| AGRC_PADUS1_4_SGID10_Archive_CADASTRE.PADUS_Submission2012.sde_UT | 4,870 |
| TNC_PADUS2_0_SA2015_Public_gdb | 4,588 |
| MDACF_PADUS4_0_ME2022_Maine_Conserved_Lands_ME | 4,503 |
| ORBIC_PADUS1_3_ORPAD2011_gdb_OR | 4,485 |
| TNC_PADUS4_0Fee_TNC_Lands_PADUS_Layer | 3,890 |
| GIN_PADUS2_0_Feb2017_IA | 3,842 |
| NCNHP_PADUS4_0Fee_NC_PADUS_202201_NC | 3,566 |
| USFS_ALP_PADUS4_0Designation_S_USA.PADUS_Designation2023_LESSAREA_2_ID_CO | 3,096 |
| SCDNR_PADUS1_4_PADUS2014_gdb/SouthCarolinaProtectedAreas_SC | 2,669 |
| TNC_PADUS4_0Easement_TNC_Lands_PADUS_Layer | 2,647 |
| MNDNR_PADUS2_0_MN2015_PADUS_MN_1_gdb_MN | 2,372 |
| UGA_NARSAL_PADUS1_4_GAConservationLands2012_gdb_GA | 2,332 |
| DU_CARL_PADUS2_1_PADUS_DUCKS_gdb | 2,255 |
| NYNHP_PADUS2_0_NYPAD_2015_shp_NY | 2,138 |
| DU_PADUS4_0Fee_PADUS_DU_NCED_2022 | 2,105 |
| NYNHP_PADUS4_0Easement_ NYPAD_2_Fee_NY | 2,083 |
| VADCR_PADUS2_0_conslands_2017_VA | 2,038 |
| FNAI_PADUS1_4_FL | 1,774 |
| TPWD_PADUS4_0Fee_PADUS_TX_2_1_1_TX | 1,725 |
| USFS_ALP_PADUS4_0Designation_S_USA.PADUS_Designation2023_SpecialInterestManagementArea | 1,570 |
| OKNP_PADUS4_0Easement_KY_2023_02_27 | 1,481 |
| TPL_PADUS1_3_Conservation_Almanac_Database_US_Nov2011_gdb | 1,450 |
| MoRAP_PADUS1_3_MO | 1,371 |
| TPL_PADUS2_0_Almanac_PADUS_Submission_New_09142017_shp | 1,345 |
| TPL_PADUS2_1_PADUS_DataDelivery_gdb | 1,308 |
| TNC_PADUS1_0 | 1,265 |
| INDNR_PADUS1_4_Indiana_DNRGIS_ManagedLandsAll_live_2012.sde_IN | 1,197 |
| WVDNR_PADUS4_0Fee_PublicLands_PAD-US_WV | 1,152 |
| TPL_PADUS1_4 | 1,148 |
| USGS_PADUS4_0Designation_BLM_National_ACEC.gdb | 1,141 |
| NOAA_PADUS3_0Marine_NOAA_MPAI_v2021_PADUS | 1,028 |
| FWS_PADUS4_0Fee_FWS_FWSInterest_Simplified | 960 |
| FWS_PADUS3_0Fee_FWSInterest_Simplified | 935 |
| USGS_PADUS2_0_GAP_2017_ID | 892 |
| FWS_PADUS4_0Designation_Proclamation_FWSApproved | 869 |
| USGS_PADUS4_0Proclamation_Census_tl_2022_us_aiannh | 854 |
| GADNR_PADUS4_0Fee_Georgia_Conservation_Lands_2020_GA | 841 |
| USGS_PADUS1_0_SD | 805 |
| USGS_PADUS4_0Proclamation_FY21_MIRTA_V2 | 761 |
| TNC_PADUS2_0_TNC_Lands 2017-05-14 | 734 |
| NHNM_PADUS1_3_2011Apr_gdb_NM | 731 |
| USGS_PADUS2_0Marine_BOEM_Block_Dissolve | 711 |
| USFS_ALP_PADUS4_0Easement_S_USA.PADUS_Easement2023 | 690 |
| USGS_PADUS2_0Designation_BLM_NLCS_WSR | 601 |
| USGS_PADUS4_0Designation_BLM_National_NLCS_WildernessStudyAreas | 572 |
| WVGTC_PADUS3_0_PAD_WestVirginia_20200924_Submission_WV | 524 |
| MSL_PADUS4_0Fee_MontanaManagedAreas_MT | 508 |
| NPS_PADUS4_0Proclamation_NPS_Boundary | 500 |
| NVNHP_PADUS1_4_NV | 500 |
| ALNHP_PADUS1_4_PADUS_AL2013_gdb_AL | 477 |
| USFS_ALP_PADUS4_0Designation_S_USA.PADUS_Designation2023_Wilderness | 476 |
| USGS_PADUS1_0_AZ | 475 |
| TWRA_PADUS2_0_TN | 474 |
| NPS_PADUS4_0Fee_NPS_Tracts | 472 |
| USGS_PADUS1_0_NV | 465 |
| ORBIC_PADUS1_4_FWS_PROJ_13_gdb_OR | 456 |
| USFS_ALP_PADUS4_0Fee_S_USA.PADUS_Fee2023 | 450 |
| TNC_NE_PADUS1_1 | 427 |
| CALMIT_PADUS1_4_NE | 424 |
| UTC_PADUS4_0Fee_LandTrustForTN_PADUS3_1Fee_2022 | 419 |
| USGS_PADUS1_4Designation_USACE_reservoirs_20131210_shp | 398 |
| VADCR_PADUS3_0_conslands_2021_VA | 386 |
| USFS_ALP_PADUS4_0Designation_S_USA.PADUS_Designation2023_OtherNationalDesignatedArea | 381 |
| USGS_PADUS4_0Fee_BLM_SMA_ADMU_Union | 381 |
| USGS_PADUS1_0_UT | 324 |
| NGPC_PADUS4_0Fee_2022 | 315 |
| WDFW_PADUS1_4_WA | 315 |
| GIN_PADUS3_0Fee_2020_CA | 308 |
| TPL_PADUS4_0Easement_ParkServe_DataShare_05152023 | 308 |
| USGS_PADUS1_0_LA | 293 |
| UTC_PADUS4_0Fee_ProtectedLandsChattanoogaRegion | 293 |
| USGS_PADUS4_0Designation_BLM_National_NLCS_Wilderness_Areas | 290 |
| USFS_ALP_PADUS4_0Proclamation_S_USA.PADUS_Proc2023 | 282 |
| NJOGIS_PADUS2_0_OSPRI_August2017_NJ | 273 |
| USFS_ALP_PADUS4_0Designation_S_USA.PADUS_Designation2023_WildScenicRiver | 269 |
| USGS_PADUS3_0Designation_FWSWilderness_WSA | 254 |
| USGS_PADUS1_2_HI | 239 |
| NPS_PADUS4_0Easement_NPS_Tracts | 225 |
| ADCNR_PADUS1_4_AL | 219 |
| AZGFD_PADUS1_4_AZ_PADUS_2013_gdb_AZ | 215 |
| USGS_PADUS1_0_ND | 211 |
| USGS_PADUS1_4Fee_USACE_174_fee | 202 |
| USGS_PADUS1_0_AK | 170 |
| USGS_PADUS1_4Fee_USBR_PADUS1_3 | 170 |
| USGS_PADUS4_0Easement_PACAT2018_areas_protegidasPR_TERRESTRES_07052019_PR | 164 |
| USGS_PADUS1_0_AR | 157 |
| USGS_PADUS4_0_PROC_National Cemetery Administration | 156 |
| FWS_PADUS4_0Designation_FWSSpecialDesignation | 152 |
| CNHP_PADUS1_3_COMaP_v9_public_mmf_gdb_CO | 139 |
| USGS_PADUS1_0_NM | 138 |
| USGS_PADUS1_0_KS | 130 |
| AKNHP_PADUS1_4_PADUS_1_5_gdb_AK | 116 |
| MARIS_PADUS1_4_MS | 103 |
| GIN_PADUS2_0_GIN_Research_2016_GA | 99 |
| FWS_PADUS3_0Designation_FWSSpecialDesignation | 98 |
| VADCR_PADUS4_0_conslands_03_2023_VA | 89 |
| NCNHP_PADUS1_4_MAREA_August2012_shp_NC | 74 |
| USGS_PADUS1_4Fee_DOE_ARS_TVA_PADUS1_3 | 72 |
| KSNPC_PADUS1_4_KY | 71 |
| ORBIC_PADUS2_0_January2017Update_OR | 69 |
| USGS_PADUS4_0Designation_BLM_National_NLCS_NatlMonuments_NatlConservationAreas_poly | 67 |
| USFS_ALP_PADUS4_0Designation_S_USA.PADUS_Designation2023_Withdrawal | 65 |
| USGS_Wilderness_net_PADUS3_0Designation_NPSWilderness | 64 |
| USGS_PADUS1_0_OK | 63 |
| KARS_PADUS1_4_Protectedareas_sources_merge_2014_shp_KS | 62 |
| USGS_PADUS1_1_WA | 54 |
| USGS_PADUS1_3_VI | 53 |
| MTNHP_PADUS1_3_LandManagement2011_geodatabase_MT | 50 |
| VADCR_PADUS1_3_Conslands_2011_VA | 46 |
| USGS_PADUS1_0_TX | 43 |
| USGS_PADUS1_0_MS | 39 |
| USFS_ALP_PADUS3_0Fee_S_USA.PADUS_Fee2021 | 31 |
| USGS_PADUS1_4_NE | 23 |
| ONHI_PADUS1_4_OK | 22 |
| USGS_PADUS1_4Designation_NPS_Wilderness_gdb/OtherCategoriesOfWilderness | 20 |
| VADCR_PADUS2_1_conslands_2022_VA | 19 |
| LandTrustForTN_PADUS4_0Fee_2022 | 17 |
| USFS_ALP_PADUS4_0Designation_S_USA.PADUS_Designation2023_NFSLandUnit | 17 |
| USGS_PADUS1_1_ID | 17 |
| USGS_PADUS1_4Designation_USBR_PADUS1_3 | 16 |
| USFS_ALP_PADUS3_0Designation_S_USA.PADUS_Designation2021_SpecialInterestManagementArea | 15 |
| NGP_PADUS4_0Proclamation | 14 |
| USGS_PADUS1_0_NE | 14 |
| USGS_PADUS3_0Designation_BLM_National_ACEC.gdb | 12 |
| USGS_PADUS1_2_PR | 7 |
| USGS_PADUS1_3_Pacific_Protected_Areas_Database | 7 |
| NPS_PADUS4_0Designation_NPS_Tracts | 5 |
| FWS_PADUS2_0Designation_FWSSpecialDesignation | 4 |
| TNC_PADUS1_4_TNC_Lands2013_mnsde.tnc/TNC_Lands | 4 |
| TNC_PADUS2_0_TNC_Lands2013_mnsde.tnc/TNC_Lands | 4 |
| USGS_Pacific_Protected_Areas_Database | 4 |
| TNC_PADUS1_1 | 3 |
| TNC_Lands 2017-05-14 | 1 |
| USGS_PADUS2_0_MSDIS_MO_2016_Katy_Trail_shp_zip_MO | 1 |

## `GIS_Src`

6,575 unique values; not listed. Top 10 by count:

| Value | Features |
|---|---|
| MD_Secured_Areas_2022 | 34,504 |
| SecuredAreas_Massachusetts_2022_09_09 | 32,195 |
| ParkServe_DataShare_05152023 | 24,887 |
| EasementsForPADUS_14Jan2022.gdb/Ease_a_Public | 22,992 |
| FWSInterest_Simplified.shp | 19,892 |
| Office_of_State_Lands_and_Investments_2012.mdb | 18,878 |
| SECURED_AREAS_EXTERNAL_EASTERN_DIVISION_2014.gdb | 17,391 |
| CPAD_2022b_Holdings.shp | 16,328 |
| CT_Secured_Areas_2022 | 14,397 |
| PA_SA_2022_V4prjMC1031_TG1101_AO1103 | 14,228 |

## `Src_Date`

4,281 unique values; not listed. Top 10 by count:

| Value | Features |
|---|---|
| 2023/05/15 | 65,703 |
| 2022/05/23 | 34,371 |
| 2022/01/14 | 22,992 |
| 2021/12/08 | 19,829 |
| 2023/06/00 | 19,511 |
| 2012/11/20 | 18,938 |
| 2016/06/29 | 17,183 |
| 2022/12/20 | 16,330 |
| 2022/10/19 | 14,228 |
| 2022/07/14 | 12,535 |

## `GIS_Acres`

14,492 unique values; not listed. Top 10 by count:

| Value | Features |
|---|---|
| 0 | 62,799 |
| 1 | 57,581 |
| 2 | 35,121 |
| 3 | 25,631 |
| 4 | 20,461 |
| 5 | 18,510 |
| 6 | 14,277 |
| 7 | 11,947 |
| 8 | 10,758 |
| 40 | 10,479 |

## `Source_PAID`

358,724 unique values; not listed. Top 10 by count:

| Value | Features |
|---|---|
|  | 230,200 |
| 0 | 2,134 |
|   | 1,179 |
| 561 | 408 |
| 602 | 361 |
| 585 | 357 |
| 553 | 338 |
| 611 | 334 |
| 540 | 331 |
| 559 | 316 |

## `WDPA_Cd`

14,320 unique values; not listed. Top 10 by count:

| Value | Features |
|---|---|
| 0 | 616,385 |
| 555608079 | 1,817 |
| 555608501 | 386 |
| 366044 | 261 |
| 555614137 | 187 |
| 555614087 | 183 |
| 969 | 157 |
| 555612721 | 153 |
| 555613941 | 141 |
| 555604580 | 119 |

## `Pub_Access`

| Value | Full name | Features |
|---|---|---|
| OA | Open Access | 259,731 |
| XA | Closed | 232,108 |
| UK | Unknown | 114,817 |
| RA | Restricted Access | 44,432 |

## `Access_Src`

| Value | Features |
|---|---|
| NCED | 190,022 |
| TNC | 153,795 |
| GAP - Default | 116,893 |
| TPL_ParkServe | 79,518 |
| PASDA | 19,511 |
| GreenInfo Network | 16,368 |
| NJDEP | 12,486 |
| CARL Default | 9,774 |
| ORBIC | 4,381 |
| MDACF | 4,053 |
| CNHP COMaP | 3,967 |
| Iowa_DNR_2016 | 3,533 |
| GAP/GreenInfo - Default | 3,278 |
| UGA NARSAL 2012 | 2,936 |
| NYNHP | 2,770 |
| NCNHP | 2,614 |
| VADCR | 2,550 |
| DU | 2,291 |
| COMaP | 2,086 |
| Ducks Unlimited - Default | 1,937 |
| TPL | 1,680 |
| FWS - GAP | 1,285 |
| NYSDEC | 1,133 |
| FWS | 1,112 |
| NOAA | 1,028 |
| Local Source | 1,026 |
| OKNP | 951 |
| UTC | 712 |
| GAP | 666 |
| The Trust for Public Land | 551 |
| Nevada Natural Heritage Program | 500 |
| The Nature Conservancy | 467 |
| Alabama Natural Heritage Program | 458 |
| Pennsylvania Department of Conservation and Natural Resources | 360 |
| GreenInfo Network Research 2014 | 307 |
| NGPC | 306 |
| State Source | 272 |
| Wisconsin Department of Natural Resources | 271 |
| Alabama Department of Conservation and Natural Resources (ADCNR) | 219 |
| Metro Regional Government | 197 |
| NJDEP Green Acres | 189 |
| WDNR | 184 |
| USACE | 178 |
| Florida Natural Areas Inventory | 173 |
| BLM | 164 |
| GAP - WVDNR | 154 |
| Scenic Hudson Land Trust | 130 |
| NYPAD | 120 |
| Pima County GIS Department | 97 |
| Ohio Public Works Commission | 90 |
| Saratoga PLAN | 85 |
| Dane County | 75 |
| Travis County | 74 |
| Arizona Game and Fish Department | 68 |
| NYCDPR | 68 |
| ALT | 59 |
| TPWD | 53 |
| Region 6 USFS | 47 |
| Medina County, OH | 46 |
| McHenry County Conservation District | 44 |
| GAP/GIN - Default | 36 |
| Arizona Land Resource Information System | 29 |
| Lake County Forest Preserve District | 29 |
| Little Traverse Conservancy | 29 |
| Illinois Department of Natural Resources | 27 |
| Lower Colorado River Authority | 24 |
| City of Austin | 21 |
| Cleveland MetroParks | 20 |
| IDL | 20 |
| Monroe County, PA | 16 |
| OPRD | 16 |
| DuPage County Forest Preserve District | 15 |
| NWT | 15 |
| North Dakota Game and Fish | 15 |
| ONHI | 15 |
| The Land Trust for Tennessee | 15 |
| OPRD website | 14 |
| Forest Preserve District of Will County | 13 |
| Lake Metro Parks | 13 |
| TPWD 2021 | 13 |
| City of Arlington | 12 |
| The Nebraska Environmental Trust | 12 |
| City of Dallas | 11 |
| KNLT | 11 |
| City of San Antonio | 10 |
| wissahickontrails.org | 10 |
| City of Allen | 9 |
| GAP - NPS | 8 |
| Kendall County Forest Preserve District | 8 |
| Ohio Department of Natural Resources | 8 |
| City of San Marcos | 7 |
| Colorado River Municipal Water District | 7 |
| Harris County | 7 |
| Franklin County Water District | 6 |
| Lake County | 6 |
| Medina County Park District | 6 |
| NHNM | 6 |
| City of Carrollton | 5 |
| City of Fort Worth | 5 |
| IL DNR | 5 |
| NYSOPRHP | 5 |
| New Hampshire Land and Community Heritage Investment Program | 5 |
| ATC | 4 |
| City of Boerne | 4 |
| City of Bryan | 4 |
| City of Cedar Park | 4 |
| Dallas County | 4 |
| Forest Preserve District of Kane County | 4 |
| South Dakota Game Fish and Parks - Wildlife Division | 4 |
| City of Garland | 3 |
| City of Gilmer | 3 |
| City of Lakeway | 3 |
| City of New Braunfels | 3 |
| City of Plano | 3 |
| Guadalupe-Blanco River Authority | 3 |
| Kendall County | 3 |
| CARL | 2 |
| City of Addison | 2 |
| City of Cedar Hill | 2 |
| City of College Station | 2 |
| City of Denison | 2 |
| City of El Paso | 2 |
| City of Gainesville | 2 |
| City of Georgetown | 2 |
| City of Lubbock | 2 |
| City of McAllen | 2 |
| City of Paris | 2 |
| City of Plainview | 2 |
| City of Richardson | 2 |
| City of Sachse | 2 |
| City of Sunset Valley | 2 |
| City of Waco | 2 |
| City of Wylie | 2 |
| GAP-  Default | 2 |
| Geauga Park District | 2 |
| Nebraska Game and Parks Commission | 2 |
| ODFW | 2 |
| Palo Duro River Authority | 2 |
| SFCT | 2 |
| San Antonio River Authority | 2 |
| South Carolina Department of Natural Resources | 2 |
| USFS | 2 |
| Williamson County | 2 |
| Adams County Agricultural Land Preservation Program | 1 |
| ArcofAppalachia website | 1 |
| Arkansas Fish and Game Commission | 1 |
| Arkansas State Parks | 1 |
| Armand Bayou Nature Center | 1 |
| Bexar County | 1 |
| Brewester County | 1 |
| CALMIT | 1 |
| Chester County | 1 |
| City of Alice | 1 |
| City of Ana | 1 |
| City of Andrews | 1 |
| City of Big Spring | 1 |
| City of Brownsville | 1 |
| City of Burnet | 1 |
| City of Colleyville | 1 |
| City of DeSoto | 1 |
| City of Ennis | 1 |
| City of Flower Mound | 1 |
| City of Grand Prairie | 1 |
| City of Harlingen | 1 |
| City of Houston | 1 |
| City of Irving | 1 |
| City of Kerrville | 1 |
| City of Lancaster | 1 |
| City of Lufkin | 1 |
| City of Midlothian | 1 |
| City of Mineola | 1 |
| City of Pflugerville | 1 |
| City of Seabrook | 1 |
| City of Tomball | 1 |
| City of Wimberley | 1 |
| Collin County | 1 |
| Commissioners of the Land Office | 1 |
| DavidHolman_2016 | 1 |
| Default | 1 |
| Dekalb County Forest Preserve District | 1 |
| Edinburg WBC | 1 |
| GreenInfo Network Research 2016 | 1 |
| Hays County | 1 |
| Jackson County | 1 |
| Matagorda County | 1 |
| Metro Regional Government (OR) | 1 |
| NCED_2011.gdb, Conservation Biology Institute | 1 |
| NCED_2011.gdb, Ducks Unlimited | 1 |
| NGO website | 1 |
| Northampton County, PA | 1 |
| Nueces County | 1 |
| OPRD Website | 1 |
| Orange County | 1 |
| SCDNR | 1 |
| Sabine River Authority | 1 |
| San Antonio Water System | 1 |
| South Texas Botanical Gardens & Nature Center INC | 1 |
| TNC website | 1 |
| Tarrant Regional Water District | 1 |
| Texas Municipal Power Agency | 1 |
| Trinity River Authority of Texas | 1 |
| UTEP | 1 |

## `Access_Dt`

| Value | Features |
|---|---|
| 2023 | 458,955 |
| 2024 | 116,184 |
| 2016 | 18,550 |
| 2020 | 16,337 |
| 2017 | 15,297 |
| 2021 | 10,201 |
| 2022 | 8,194 |
| 2019 | 3,782 |
| 2018 | 3,425 |
| 0420 | 51 |
| 0520 | 39 |
| 2014 | 36 |
| 2011 | 17 |
| 2015 | 8 |
| '' | 6 |
| 2010 | 4 |
| 2013 | 2 |

## `GAP_Sts`

| Value | Full name | Features |
|---|---|---|
| 4 | 4 - no known mandate for biodiversity protection | 371,802 |
| 3 | 3 - managed for multiple uses - subject to extractive (e.g. mining or logging) or OHV use | 157,172 |
| 2 | 2 - managed for biodiversity - disturbance events suppressed | 107,563 |
| 1 | 1 - managed for biodiversity - disturbance events proceed or are mimicked | 14,551 |

## `GAPCdSrc`

| Value | Features |
|---|---|
| GAP - Default | 205,296 |
| NCED | 189,552 |
| TNC | 181,283 |
| GAP | 29,332 |
| GreenInfo Network | 14,336 |
| NYNHP | 6,119 |
| ORBIC | 4,741 |
| GAP - USFS | 3,426 |
| VA DCR-DNH | 2,471 |
| NCNHP | 1,889 |
| Florida Natural Areas Inventory | 1,650 |
| Interagency Wilderness Steering Committee | 1,620 |
| NOAA | 1,028 |
| WDNR | 997 |
| OKNP | 841 |
| MDACF | 750 |
| UTC | 646 |
| GAP-NCNHP | 601 |
| West Virginia GIS Technical Center | 572 |
| DCNR-GAP | 470 |
| KSNPC | 376 |
| NYNHP using GAP default | 356 |
| Revised Default per 11/10/2010 email between Lisa Duarte and Michelle Fink | 349 |
| GAP - AKNHP | 312 |
| NYSOPRHP | 276 |
| GAP - NV State Lands | 269 |
| GAP - NPS | 245 |
| Scenic Hudson Land Trust | 244 |
| WDFW-SPRC | 209 |
| NGPC | 145 |
| VADCR | 101 |
| Pima County GIS Department | 96 |
| WADFW_WADNR | 87 |
| DU | 74 |
| GAP/NPS | 61 |
| CARL/PAD-US crosswalk | 55 |
| Saratoga PLAN | 33 |
| Portland P&R | 20 |
| WDFW | 19 |
| Ducks Unlimited - Default | 18 |
| GAP - FWS | 15 |
| TPWD | 15 |
| ORBIC - Default | 14 |
| WV Division of Natural Resources | 14 |
| CNHP - following GAP dichotomous key | 13 |
| ONHI | 13 |
| The Nature Conservancy - Eastern Resource Office | 10 |
| ALDCNR | 6 |
| GAP - COMaP | 4 |
| ONKP | 3 |
| ADCNR | 2 |
| GAP - TNC | 2 |
| IDFG | 2 |
| Scenic Hudson | 2 |
| Virginia Heritage Program | 2 |
| DCBR-GAP | 1 |
| FL DEP, Div. of Recreation and Parks | 1 |
| FWS - GAP | 1 |
| GAP - NHNM | 1 |
| Nevada Natural Heritage Program | 1 |
| ORBIC - Default' | 1 |

## `GAPCdDt`

| Value | Features |
|---|---|
| 2023 | 366,211 |
| 2024 | 204,585 |
| 2009 | 21,530 |
| 2020 | 14,761 |
| 2021 | 12,318 |
| 2017 | 6,103 |
| 2011 | 3,928 |
| 2022 | 3,837 |
| 2008 | 3,742 |
| 2013 | 3,083 |
| 2010 | 2,444 |
| 2012 | 2,071 |
| 2014 | 1,977 |
| 2005 | 1,897 |
| 2007 | 1,846 |
| 2006 | 274 |
| 2019 | 247 |
| 2015 | 135 |
| 2016 | 72 |
| '' | 15 |
| 2018 | 11 |
| 1999 | 1 |

## `IUCN_Cat`

| Value | Full name | Features |
|---|---|---|
| Unassigned | Unassigned | 376,940 |
| Other Conservation Area | Other Conservation Area | 157,173 |
| V | V: Protected landscape / seascape | 109,425 |
| IV | IV: Habitat / species management | 1,821 |
| III | III: Natural monument or feature | 1,811 |
| Ib | Ib: Wilderness areas | 1,782 |
| VI | VI: Protected area with sustainable use of natural resources | 1,165 |
| Ia | Ia: Strict nature reserves | 895 |
| II | II: National park | 76 |

## `IUCNCtSrc`

| Value | Features |
|---|---|
| GAP - Default | 649,807 |
| NOAA | 1,028 |
| VADCR | 107 |
| DU | 63 |
| CARL | 55 |
| Ducks Unlimited - Default | 18 |
| GAP - NPS | 8 |
| GAP | 1 |
| TNC | 1 |

## `IUCNCtDt`

| Value | Features |
|---|---|
| 2024 | 649,096 |
| 2021 | 1,739 |
| 2023 | 151 |
| 2017 | 63 |
| 2022 | 19 |
| 2019 | 18 |
| 2008 | 1 |
| 2018 | 1 |

## `Date_Est`

| Value | Features |
|---|---|
| '' | 317,055 |
| 2011 | 17,035 |
| 2002 | 13,619 |
| 2007 | 13,544 |
| 2006 | 13,311 |
| 2010 | 11,822 |
| 2008 | 11,718 |
| 2003 | 11,599 |
| 2001 | 11,361 |
| 2009 | 11,218 |
| 2000 | 11,029 |
| 2005 | 10,979 |
| 2012 | 10,758 |
| 2004 | 10,733 |
| 2014 | 9,747 |
| 1999 | 9,105 |
| 2013 | 8,887 |
| 2015 | 8,040 |
| 1998 | 7,549 |
| 2016 | 7,038 |
| 1997 | 6,938 |
| 2017 | 6,904 |
| 2018 | 6,471 |
| 1996 | 6,280 |
| 1995 | 5,582 |
| ' ' | 5,044 |
| 1994 | 4,824 |
| 2019 | 4,793 |
| 1993 | 4,587 |
| 1990 | 4,018 |
| 1992 | 3,738 |
| 1991 | 3,680 |
| 2020 | 3,458 |
| 1989 | 3,375 |
| 1988 | 3,126 |
| 1986 | 3,038 |
| 2021 | 2,483 |
| 1984 | 2,279 |
| 1987 | 2,265 |
| 1979 | 2,226 |
| 1980 | 2,066 |
| 1983 | 1,918 |
| 1985 | 1,895 |
| 1976 | 1,690 |
| 1978 | 1,653 |
| 1975 | 1,458 |
| 1981 | 1,430 |
| 1973 | 1,417 |
| 1970 | 1,367 |
| 1977 | 1,331 |
| 1982 | 1,320 |
| 1974 | 1,299 |
| 1972 | 1,290 |
| 2022 | 1,284 |
| 1969 | 990 |
| 1968 | 943 |
| 1967 | 892 |
| 1971 | 892 |
| 1965 | 857 |
| 1966 | 768 |
| 1963 | 745 |
| 1962 | 693 |
| 1964 | 652 |
| 1961 | 555 |
| 1958 | 469 |
| 1960 | 437 |
| 1959 | 398 |
| 1957 | 365 |
| 1956 | 333 |
| 1954 | 302 |
| 1955 | 301 |
| 1950 | 269 |
| 1936 | 267 |
| 1951 | 236 |
| 1900 | 227 |
| 1953 | 227 |
| 1949 | 224 |
| 1935 | 217 |
| 1931 | 213 |
| 1940 | 213 |
| 1952 | 209 |
| 1937 | 201 |
| 1930 | 200 |
| 2023 | 197 |
| 1947 | 186 |
| 1939 | 183 |
| 1941 | 183 |
| 1946 | 178 |
| 1938 | 162 |
| 1948 | 158 |
| 1942 | 154 |
| 1934 | 148 |
| 1932 | 147 |
| 1933 | 146 |
| 1944 | 144 |
| 1945 | 142 |
| 1943 | 136 |
| 1923 | 129 |
| 1928 | 128 |
| 1921 | 125 |
| 1925 | 125 |
| 1927 | 118 |
| 1929 | 118 |
| 1905 | 114 |
| 1926 | 110 |
| 1899 | 104 |
| 1908 | 104 |
| 1911 | 104 |
| 1801 | 102 |
| 1924 | 99 |
| 1922 | 94 |
| 1920 | 83 |
| 1917 | 82 |
| 1907 | 77 |
| 1918 | 68 |
| 1912 | 67 |
| 1909 | 65 |
| 1916 | 63 |
| 1919 | 61 |
| 1910 | 52 |
| 1901 | 51 |
| 1906 | 47 |
| 1913 | 40 |
| 1895 | 39 |
| 1915 | 39 |
| 1903 | 33 |
| 1914 | 28 |
| 1902 | 26 |
| 1904 | 21 |
| 1898 | 20 |
| 1890 | 19 |
| 1897 | 18 |
| 1894 | 16 |
| 1800 | 14 |
| 1875 | 14 |
| 1892 | 13 |
| 1872 | 12 |
| 1891 | 12 |
| 1880 | 11 |
| 1876 | 10 |
| 1883 | 10 |
| 1893 | 10 |
| 1896 | 10 |
| 1889 | 9 |
| 1870 | 7 |
| 1866 | 6 |
| 1867 | 6 |
| 1882 | 6 |
| 1888 | 6 |
| 1868 | 5 |
| 1881 | 5 |
| 1887 | 5 |
| 1733 | 4 |
| 1753 | 4 |
| 1848 | 4 |
| 1869 | 4 |
| 1884 | 4 |
| 1885 | 4 |
| 1812 | 3 |
| 1842 | 3 |
| 1849 | 3 |
| 1850 | 3 |
| 1859 | 3 |
| 1871 | 3 |
| 1873 | 3 |
| 1886 | 3 |
| 1821 | 2 |
| 1844 | 2 |
| 1855 | 2 |
| 1857 | 2 |
| 1858 | 2 |
| 1864 | 2 |
| 1877 | 2 |
| 1878 | 2 |
| 0312 | 1 |
| 0403 | 1 |
| 0503 | 1 |
| 0803 | 1 |
| 1717 | 1 |
| 1750 | 1 |
| 1754 | 1 |
| 1766 | 1 |
| 1773 | 1 |
| 1795 | 1 |
| 1796 | 1 |
| 1797 | 1 |
| 1816 | 1 |
| 1829 | 1 |
| 1830 | 1 |
| 1834 | 1 |
| 1840 | 1 |
| 1841 | 1 |
| 1843 | 1 |
| 1851 | 1 |
| 1852 | 1 |
| 1854 | 1 |
| 1856 | 1 |
| 1861 | 1 |
| 1865 | 1 |
| 1874 | 1 |
| 1879 | 1 |
| 2-25 | 1 |
| 2/25 | 1 |
| 2024 | 1 |
| 2108 | 1 |

## `Comments`

41,306 unique values; not listed. Top 10 by count:

| Value | Features |
|---|---|
|  | 216,973 |
|   | 179,789 |
|  . | 58,960 |
| Assumed private land owner with county-held easement | 24,846 |
| GENERAL PLANNING ONLY-not a legal representation of the easement boundary. | 22,993 |
| CS | 14,074 |
| Boundary heads-up digitized by referencing a map outside of GIS. | 3,174 |
| Michigan Department of Environmental Quality easements - MDEQ has now merged with MDNR to form MDNRE.  Easements a mix of wetland mitigation and natural areas protection. | 2,958 |
| Assume No Access because Private Land Owner | 2,839 |
| assumed no access to privately owned lands | 2,441 |

## `EsmtHldr`

6,081 unique values; not listed. Top 10 by count:

| Value | Features |
|---|---|
|  | 312,824 |
| County | 29,412 |
| FWS | 17,999 |
| Unknown Local Government | 15,992 |
| Wisconsin Department of Natural Resources | 11,385 |
| Vermont Land Trust | 10,732 |
| Idaho Department of Lands | 7,299 |
| Minnesota Board of Water and Soil Resources | 4,868 |
| Michigan Department of Environmental Quality | 3,995 |
| Virginia Outdoors Foundation | 3,885 |

## `EHoldTyp`

| Value | Features |
|---|---|
| '' | 312,832 |
| LOC | 111,926 |
| STAT | 81,825 |
| NGO | 80,244 |
| FED | 46,641 |
| JNT | 8,226 |
| DIST | 4,116 |
| UNK | 2,947 |
| PVT | 2,296 |
| REG | 29 |
| TRIB | 6 |

## `SHAPE_Length`

645,514 unique values; not listed. Top 10 by count:

| Value | Features |
|---|---|
| 1062.8688911342504 | 6 |
| 162.77170634576692 | 5 |
| 1349.7654821569379 | 5 |
| 560.2785795092958 | 5 |
| 3723.6334609318014 | 4 |
| 616.4443450066232 | 4 |
| 446.0302935076219 | 4 |
| 560.3969294514291 | 4 |
| 17290.172202504487 | 4 |
| 446.4545029923554 | 4 |

## `SHAPE_Area`

645,482 unique values; not listed. Top 10 by count:

| Value | Features |
|---|---|
| 24291.811714220803 | 6 |
| 22622.83841229809 | 5 |
| 5233.725669263214 | 5 |
| 1680.8604164144092 | 4 |
| 23300.060910376236 | 4 |
| 21529.014494808744 | 4 |
| 10410.552687265532 | 4 |
| 18022.239382060252 | 4 |
| 103083.95995139617 | 4 |
| 12141.595863831695 | 4 |

## `INC_Field`

| Value | Features |
|---|---|
| (null) | 376,013 |
| 1.0 | 275,075 |
