import duckdb
con = duckdb.connect()
con.execute("INSTALL httpfs; LOAD httpfs;")
url = "https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/food.parquet"
cols = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{url}')").fetchall()
print("TOTAL_COLS:", len(cols))
want = ["code", "product_name", "brands", "categories", "packaging", "storage", "conserv", "nutriscore", "ecoscore", "additives", "countries", "created", "last_modified"]
for name, dtype, *_ in cols:
    if any(w in name.lower() for w in want):
        print(f"  {name}: {dtype}")
print("--- ALL OTHER COL NAMES ---")
print([c[0] for c in cols])
