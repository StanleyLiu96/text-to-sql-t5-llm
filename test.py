# test.py
import pickle
from pprint import pprint

pth = "/users/PAS2301/liu215229932/CSE5525-Spch_Lang_Proc/Assignment_3/records/t5_scr_t5_scratch_baseline_test.pkl"

with open(pth, "rb") as f:
    obj = pickle.load(f)

# Just print whatever is inside (could be big)
pprint(obj)

# If you want a bit more structure (common format in this HW is (records, error_msgs)):
if isinstance(obj, tuple) and len(obj) == 2:
    records, error_msgs = obj
    print("\n--- Summary ---")
    print(f"#queries: {len(records)}")
    # Uncomment to dump all per-line details:
    for i, (rec, err) in enumerate(zip(records, error_msgs)):
        print(f"\n[i={i}] error={err!r}")
        pprint(rec)
