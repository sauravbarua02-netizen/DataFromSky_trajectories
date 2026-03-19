import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Read the Excel file
try:
    df = pd.read_excel('traj_test_filtered.xlsx')
    print("Dataset shape:", df.shape)
except FileNotFoundError:
    print("Error: File 'traj_test_filtered.xlsx' not found!")
    exit()
except Exception as e:
    print(f"Error reading file: {e}")
    exit()

# Parse trajectory data for each vehicle
def parse_vehicle_trajectory(row):
    """
    Parse trajectory data for a single vehicle row
    Only extracts time, x, and y coordinates
    """
    track_id = row['Track ID']
    vehicle_type = row['Type']
    
    times = []
    x_coords = []
    y_coords = []
    
    # Get all values from columns after index 4
    all_values = []
    for col in df.columns[4:]:
        val = row[col]
        if pd.notna(val):
            all_values.append(str(val))
    
    # Combine and split
    combined = ' '.join(all_values)
    tokens = combined.split()
    
    # Each point has 5 values: x, y, speed, acc, time
    for i in range(0, len(tokens), 5):
        if i + 4 < len(tokens):
            try:
                x = float(tokens[i])
                y = float(tokens[i+1])
                time_val = float(tokens[i+4])
                
                x_coords.append(x)
                y_coords.append(y)
                times.append(time_val)
            except (ValueError, IndexError):
                continue
    
    if times:
        # Sort by time
        sorted_indices = np.argsort(times)
        times = np.array(times)[sorted_indices]
        x_coords = np.array(x_coords)[sorted_indices]
        y_coords = np.array(y_coords)[sorted_indices]
    
    return {
        'track_id': track_id,
        'vehicle_type': vehicle_type,
        'times': times,
        'x': x_coords,
        'y': y_coords
    }

# Parse all vehicles
vehicles = []
for idx, row in df.iterrows():
    vehicle_data = parse_vehicle_trajectory(row)
    if len(vehicle_data['times']) > 0:
        vehicles.append(vehicle_data)
        print(f"Parsed Vehicle {vehicle_data['track_id']} with {len(vehicle_data['times'])} points")

print(f"\nSuccessfully parsed {len(vehicles)} vehicles")

if len(vehicles) == 0:
    print("No vehicles with valid trajectory data found!")
    exit()

# Calculate Euclidean distances and cumulative distances
def calculate_distances(vehicle):
    """
    Calculate Euclidean distances and cumulative distances
    Starting from zero at first time step
    """
    x = vehicle['x']
    y = vehicle['y']
    
    n_points = len(x)
    
    euclidean_distances = []
    cumulative_distances = [0]  # Start at zero
    
    for i in range(1, n_points):
        # Euclidean distance between consecutive points
        dist = np.sqrt((x[i] - x[i-1])**2 + (y[i] - y[i-1])**2)
        euclidean_distances.append(dist)
        cumulative_distances.append(cumulative_distances[-1] + dist)
    
    if n_points == 1:
        euclidean_distances = [0]
    
    return {
        'times': vehicle['times'],
        'x': x,
        'y': y,
        'euclidean_distances': np.array(euclidean_distances),
        'cumulative_distances': np.array(cumulative_distances),
        'total_distance': cumulative_distances[-1]
    }

# Calculate distances for each vehicle
for vehicle in vehicles:
    dist_data = calculate_distances(vehicle)
    vehicle['euclidean_distances'] = dist_data['euclidean_distances']
    vehicle['cumulative_distances'] = dist_data['cumulative_distances']
    vehicle['total_distance'] = dist_data['total_distance']

# Create detailed dataframe
def create_detailed_dataframe(vehicles):
    """
    Create a detailed dataframe with all time steps for all vehicles
    """
    all_rows = []
    
    for vehicle in vehicles:
        for i in range(len(vehicle['times'])):
            euclidean_dist = 0 if i == 0 else vehicle['euclidean_distances'][i-1]
            
            row = {
                'Track_ID': vehicle['track_id'],
                'Vehicle_Type': vehicle['vehicle_type'],
                'Time_Step': i + 1,
                'Time_s': vehicle['times'][i],
                'X_px': vehicle['x'][i],
                'Y_px': vehicle['y'][i],
                'Euclidean_Distance_px': euclidean_dist,
                'Cumulative_Distance_px': vehicle['cumulative_distances'][i]
            }
            all_rows.append(row)
    
    df_detailed = pd.DataFrame(all_rows)
    return df_detailed.sort_values(['Track_ID', 'Time_s'])

# Create summary dataframe
def create_summary_dataframe(vehicles):
    """
    Create a summary dataframe with one row per vehicle
    """
    summary_rows = []
    
    for vehicle in vehicles:
        time_diff = vehicle['times'][-1] - vehicle['times'][0] if len(vehicle['times']) > 1 else 0
        
        row = {
            'Track_ID': vehicle['track_id'],
            'Vehicle_Type': vehicle['vehicle_type'],
            'Number_of_Points': len(vehicle['times']),
            'Start_Time_s': vehicle['times'][0],
            'End_Time_s': vehicle['times'][-1],
            'Duration_s': time_diff,
            'Total_Distance_px': vehicle['total_distance'],
            'Start_X_px': vehicle['x'][0],
            'Start_Y_px': vehicle['y'][0],
            'End_X_px': vehicle['x'][-1],
            'End_Y_px': vehicle['y'][-1]
        }
        summary_rows.append(row)
    
    return pd.DataFrame(summary_rows)

# Create dataframes
df_detailed = create_detailed_dataframe(vehicles)
df_summary = create_summary_dataframe(vehicles)

# Save to Excel
with pd.ExcelWriter('vehicle_distances.xlsx', engine='openpyxl') as writer:
    df_detailed.to_excel(writer, sheet_name='Detailed_Time_Steps', index=False)
    df_summary.to_excel(writer, sheet_name='Vehicle_Summary', index=False)

print(f"\nData saved to: vehicle_distances.xlsx")
print(f"• Detailed sheet: {len(df_detailed)} rows")
print(f"• Summary sheet: {len(df_summary)} rows")

# Create a single clean plot of cumulative distance vs time
def create_cumulative_distance_plot(vehicles):
    """
    Create a clean plot of cumulative distance vs time for all vehicles
    No legend, no data point values, just lines
    """
    plt.figure(figsize=(12, 8))
    
    # Plot all vehicles as simple lines
    for vehicle in vehicles:
        plt.plot(vehicle['times'], vehicle['cumulative_distances'], 
                linewidth=1.5, alpha=0.7)
    
    plt.xlabel('Time (s)', fontsize=12)
    plt.ylabel('Cumulative Euclidean Distance (px)', fontsize=12)
    plt.title('Cumulative Distance vs Time for All Vehicles', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, linestyle='--')
    
    # Add minimal text with basic statistics (optional - remove if not wanted)
    stats_text = f"Total Vehicles: {len(vehicles)}"
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('cumulative_distance.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Plot saved to: cumulative_distance.png")

# Print vehicle details
print("\n" + "="*80)
print("VEHICLE DISTANCE DETAILS")
print("="*80)

for vehicle in vehicles:
    print(f"\nVehicle ID: {vehicle['track_id']} - Type: {vehicle['vehicle_type']}")
    print(f"  Total distance: {vehicle['total_distance']:.2f} px")
    print(f"  Time range: {vehicle['times'][0]:.2f}s to {vehicle['times'][-1]:.2f}s")
    print(f"  Number of points: {len(vehicle['times'])}")
    
    print("  Time step details:")
    print("  " + "-"*60)
    print(f"  {'Step':<6} {'Time(s)':<10} {'X(px)':<10} {'Y(px)':<10} "
          f"{'Euclidean(px)':<15} {'Cumulative(px)':<15}")
    print("  " + "-"*60)
    
    for i in range(len(vehicle['times'])):
        euclidean = 0 if i == 0 else vehicle['euclidean_distances'][i-1]
        print(f"  {i+1:<6} {vehicle['times'][i]:<10.2f} {vehicle['x'][i]:<10.2f} "
              f"{vehicle['y'][i]:<10.2f} {euclidean:<15.2f} "
              f"{vehicle['cumulative_distances'][i]:<15.2f}")

# Create the plot
print("\n" + "="*80)
print("GENERATING PLOT")
print("="*80)

create_cumulative_distance_plot(vehicles)

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print("\nFiles created:")
print("1. vehicle_distances.xlsx - Contains detailed time step data")
print("2. cumulative_distance.png - Cumulative distance vs time plot")