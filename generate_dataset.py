import numpy as np
import pandas as pd


orig_df = pd.read_csv('student_habits_performance.csv')
print(f"Original dataset shape: {orig_df.shape}")
np.random.seed(42)

target_n = 8000
student_ids = [f"S{10000 + i}" for i in range(target_n)]
ages = np.clip(np.random.normal(loc=20.5, scale=2.2, size=target_n).round().astype(int), 17, 26)

genders = np.random.choice(['Female', 'Male'], size=target_n, p=[0.51, 0.49])


study_hours = np.clip(np.random.gamma(shape=4.0, scale=0.95, size=target_n), 0.0, 12.0).round(1)

attendance = np.clip(np.random.normal(loc=82.5, scale=11.5, size=target_n), 45.0, 100.0).round(1)

mental_health = np.clip(np.random.normal(loc=5.5, scale=2.5, size=target_n).round().astype(int), 1, 10)


sleep_hours = np.clip(np.random.normal(loc=6.8, scale=1.35, size=target_n), 3.5, 11.0).round(1)

part_time_job = np.random.choice(['No', 'Yes'], size=target_n, p=[0.76, 0.24])
 
social_media = np.clip(np.random.exponential(scale=2.2, size=target_n), 0.2, 8.0).round(1)

netflix = np.clip(np.random.exponential(scale=1.4, size=target_n), 0.0, 6.0).round(1)

diet = np.random.choice(['Good', 'Fair', 'Poor'], size=target_n, p=[0.38, 0.44, 0.18])

# Exercise frequency: 0 to 7 days
exercise = np.clip(np.random.poisson(lam=2.5, size=target_n), 0, 7)

parental_edu = np.random.choice(['Bachelor', 'Master', 'High School'], size=target_n, p=[0.48, 0.35, 0.17])

internet = np.random.choice(['Good', 'Average', 'Poor'], size=target_n, p=[0.52, 0.36, 0.12])

extracurricular = np.random.choice(['Yes', 'No'], size=target_n, p=[0.42, 0.58])

job_penalty = np.where(part_time_job == 'Yes', -2.8, 0.0)
sleep_factor = -1.2 * ((sleep_hours - 7.5) ** 2)  # optimal around 7.5 hours

# Base formula calibrated to yield mean ~70, std ~16, min ~20, max 100
base_score = (
    22.0
    + (study_hours * 6.8)             # ~0 to 80 points
    + (attendance * 0.22)             # ~10 to 22 points
    + (mental_health * 1.5)           # ~1.5 to 15 points
    + sleep_factor                    # slight penalty for sleep deprivation or oversleeping
    + job_penalty
    + np.random.normal(loc=0, scale=4.5, size=target_n) # realistic student variance
)

exam_score = np.clip(base_score, 18.0, 100.0).round(1)

# Construct DataFrame
df_8000 = pd.DataFrame({
    'student_id': student_ids,
    'age': ages,
    'gender': genders,
    'study_hours_per_day': study_hours,
    'social_media_hours': social_media,
    'netflix_hours': netflix,
    'part_time_job': part_time_job,
    'attendance_percentage': attendance,
    'sleep_hours': sleep_hours,
    'diet_quality': diet,
    'exercise_frequency': exercise,
    'parental_education_level': parental_edu,
    'internet_quality': internet,
    'mental_health_rating': mental_health,
    'extracurricular_participation': extracurricular,
    'exam_score': exam_score
})

# Save to destination
out_path = 'student-performance-prediction/data/student_performance.csv'
df_8000.to_csv(out_path, index=False)
print(f"Generated {len(df_8000)} records saved to {out_path}")
print(df_8000.describe())
print(df_8000[['study_hours_per_day', 'attendance_percentage', 'mental_health_rating', 'sleep_hours', 'exam_score']].corr())
