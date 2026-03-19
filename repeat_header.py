import pandas as pd

# Total columns needed
total_columns = 16380

# First fixed headers
base_headers = [
    "Track ID",
    "Type",
    "Traveled Dist. [px]",
    "Avg. Speed [kpx/h]"
]

# Repeating headers
repeat_headers = [
    "Trajectory(x [px]",
    "y [px]",
    "Speed [kpx/h]",
    "Total Acc. [pxs-2]",
    "Time [s]"
]

# Remaining columns after first 4
remaining_cols = total_columns - len(base_headers)

# Number of repetitions needed
repeat_count = remaining_cols // len(repeat_headers)

# Create full header list
headers = base_headers + repeat_headers * repeat_count

# If any columns remain, add partial headers
extra = remaining_cols % len(repeat_headers)
headers += repeat_headers[:extra]

# Create empty dataframe with headers
df = pd.DataFrame(columns=headers)

# Save Excel file
output_file = "trajectory_template.xlsx"
df.to_excel(output_file, index=False)

print("Excel file created with", len(headers), "columns.")