import csv
rows = list(csv.DictReader(open("objects.csv")))
truth = lambda t: 12 if t < 10 else 6 if t < 16 else 0 if t < 20 else 12
for k in ("speed_cm_s", "belt_speed_cm_s"):
    e = [abs(float(r[k]) - truth(float(r["time_s"]))) for r in rows
         if r[k] and min(abs(float(r["time_s"]) - c) for c in (10, 16, 20)) > 0.7]
    print(f"{k}: mean abs error {sum(e)/len(e):.2f}, max {max(e):.2f} cm/s over {len(e)} objects")
