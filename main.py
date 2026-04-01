import pandas as pd
from datasets import load_dataset

dataset = load_dataset("kanak8278/food_recipe_ner_v1")


# print(dataset)
print('-----------------------------')

# print(dataset["train"][0])

print('-----------------------------')
print(dataset["train"].features["ner_tags"])