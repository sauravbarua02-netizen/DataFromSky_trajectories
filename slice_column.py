import pandas as pd

input_file = "traj_test - try1.xlsx"
output_file = "traj_test_filtered.xlsx"

# Read Excel with original headers
df = pd.read_excel(input_file)

total_cols = df.shape[1]

keep_cols = []

# Keep first 4 columns
keep_cols.extend(range(4))

set_size = 5
start = 4
set_index = 0

while start < total_cols:

    # Keep first set and every 30th set
    if set_index == 0 or set_index % 30 == 0:
        keep_cols.extend(range(start, min(start + set_size, total_cols)))

    start += set_size
    set_index += 1

# Keep selected columns without changing headers
df_filtered = df.iloc[:, keep_cols]

# Save
df_filtered.to_excel(output_file, index=False)

print("File created:", output_file)