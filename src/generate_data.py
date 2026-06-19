import pandas as pd
import numpy as np
import os

def generate_data():
    print("Starting data generation...")

    np.random.seed(42)

    num_samples = 10000

    print("Generating specific features...")

    # 1. Temporal features
    hours = np.random.randint(0, 24, size=num_samples)
    day = np.random.randint(0, 7, size=num_samples)

    # 2. Environmental Features
    weather_opt = ['Clear', 'Rainy', 'Stormy']
    weather = np.random.choice(weather_opt, size=num_samples, p=[0.7, 0.2, 0.1])
    
    # 3. Market demand density (Number of passengers looking for rides: 5 to 100)
    # stimulating peak traffic time during typical rush hours (8-10 AM, 5-9 PM)
    base_demand = np.random.randint(5, 100, size=num_samples)
    rush_hour_modified = np.where(
        ((hours >= 8) & (hours <= 10)) | ((hours >= 17) & (hours <= 21)),
        np.random.randint(50, 100, size=num_samples),
        0
    )
    demand_density = base_demand + rush_hour_modified

    # 4. Market driver supply density (Number of active drivers available: 5 to 80)
    base_supply = np.random.randint(15, 80, size=num_samples)
    weather_modifier = np.where(
        weather == 'Stormy', -np.random.randint(10, 15, size=num_samples), 
        np.where(weather == 'Rainy', -np.random.randint(5, 10, size=num_samples), 0)
    )
    supply_density = np.clip(base_supply + weather_modifier, 2, 100)

    # 5. Supply to Demand ratio
    s_d_ratio = supply_density / demand_density

    print("Calculating surge multipliers...")
    surge_multiplier = []

    for idx in range(num_samples):
        ratio = s_d_ratio[idx]
        w = weather[idx]

        multiplier = 1.0

        if ratio<0.2:
            multiplier += 1.5
        elif ratio<0.5:
            multiplier += 0.8
        elif ratio<0.8:
            multiplier += 0.3

        if w == 'Stormy':
            multiplier += 0.2
        elif w == 'Rainy':
            multiplier += 0.5

        multiplier = np.clip(multiplier, 1, 3.5)

        # Adding slight noise so that it acts like real world messy data
        noise = np.random.normal(0, 0.05)
        multiplier = np.clip(multiplier + noise, 1.0, 3.5)
        
        surge_multiplier.append(round(multiplier, 2))

    # Structuring the data in tabular form
    df = pd.DataFrame({
        'hours': hours,
        'day_of_week': day,
        'weather': weather,
        'demand_density': demand_density,
        'supply_density': supply_density,
        'supply_demand_ratio': s_d_ratio,
        'surge_multiplier': surge_multiplier
    })

    os.makedirs('data', exist_ok=True)
    output_path = 'data/surge_pricing_dataset.csv'
    df.to_csv(output_path, index=False)

    print(df.head())


if __name__=='__main__':
    generate_data()
