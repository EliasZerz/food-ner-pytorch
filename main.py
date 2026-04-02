from datasets import load_dataset

ds = load_dataset("dmargutierrez/TASTESet")
print(ds)

# Choose the best available split to inspect.
split_name = "train"
if split_name not in ds:
    split_name = "validation" if "validation" in ds else list(ds.keys())[0]

print(ds[split_name].features)
print(ds[split_name][0])

