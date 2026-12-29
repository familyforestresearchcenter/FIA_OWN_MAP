GOV_FLAG_COL = "GOV_Flag"
FEDERAL_FLAG = 2
STATE_FLAG = 3
LOCAL_FLAG = 4

# Ordered by overlap precedence: when a parcel falls in several PAD features, the first flag wins.
GOV_FLAGS = (FEDERAL_FLAG, STATE_FLAG, LOCAL_FLAG)
GOV_FLAG_RANK = {flag: rank for rank, flag in enumerate(GOV_FLAGS)}
